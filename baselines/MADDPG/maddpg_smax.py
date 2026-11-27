"""MADDPG (Multi-Agent Deep Deterministic Policy Gradient) in 100% JAX/Flax for SMAX.

Based on:
- 'Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments'
  (Lowe et al., NeurIPS 2017)
- Reference: temp/maddpg/maddpg/trainer/maddpg.py (adapted for discrete SMAX
  with masked Gumbel-Softmax and centralized critic)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import chex
import distrax
import flashbax as fbx
import flax.linen as nn
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState
from omegaconf import OmegaConf

import wandb
from baselines.metrics import (
    greedy_eval_rollout_multiseed,
    log_metrics,
)
from jaxmarl.environments.smax import HeuristicEnemySMAX, map_name_to_scenario
from jaxmarl.wrappers.baselines import SMAXLogWrapper


# =============================================================================
# Helpers
# =============================================================================

def dict_to_agent_array(d: dict, agent_list: list[str]) -> jax.Array:
    return jnp.stack([d[agent] for agent in agent_list], axis=1)


def gumbel_softmax_masked(
    logits: jax.Array, avail_actions: jax.Array, rng: jax.Array, temp: float = 1.0
) -> jax.Array:
    """Differentiable masked Gumbel-Softmax sample for discrete MADDPG."""
    u = jax.random.uniform(rng, logits.shape, minval=1e-6, maxval=1.0 - 1e-6)
    gumbel = -jnp.log(-jnp.log(u))
    y = (logits + gumbel) / temp
    y_masked = jnp.where(avail_actions > 0.5, y, -1e9)
    return jax.nn.softmax(y_masked, axis=-1)


# =============================================================================
# MADDPG Networks (Flax Linen)
# =============================================================================

class MADDPGActor(nn.Module):
    action_dim: int
    n_agents: int
    hidden_dim: int = 128
    add_agent_id: bool = True

    @nn.compact
    def __call__(self, obs: jax.Array) -> jax.Array:
        if self.add_agent_id:
            ids = jnp.broadcast_to(
                jnp.eye(self.n_agents, dtype=obs.dtype)[None, :, :],
                obs.shape[:-1] + (self.n_agents,),
            )
            x = jnp.concatenate([obs, ids], axis=-1)
        else:
            x = obs

        x = nn.Dense(self.hidden_dim, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        x = nn.relu(x)
        x = nn.Dense(self.hidden_dim, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        x = nn.relu(x)
        return nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(x)


class MADDPGCritic(nn.Module):
    """Centralized critic Q_i(s, a_1, ..., a_N) for each agent i."""

    n_agents: int
    hidden_dim: int = 128

    @nn.compact
    def __call__(self, state: jax.Array, actions_onehot: jax.Array) -> jax.Array:
        # state: (batch, state_dim), actions_onehot: (batch, n_agents, action_dim)
        batch_size = state.shape[0]
        act_flat = actions_onehot.reshape(batch_size, -1)
        sa = jnp.concatenate([state, act_flat], axis=-1)

        # Broadcast [state, joint_actions] with one-hot agent ID so each agent gets Q_i
        sa_broad = jnp.broadcast_to(sa[:, None, :], (batch_size, self.n_agents, sa.shape[-1]))
        ids = jnp.broadcast_to(
            jnp.eye(self.n_agents, dtype=state.dtype)[None, :, :],
            (batch_size, self.n_agents, self.n_agents),
        )
        x = jnp.concatenate([sa_broad, ids], axis=-1)

        x = nn.Dense(self.hidden_dim, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        x = nn.relu(x)
        x = nn.Dense(self.hidden_dim, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        x = nn.relu(x)
        return nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(x).squeeze(-1)


# =============================================================================
# Training State & Transition
# =============================================================================

class CustomTrainState(TrainState):
    target_params: Any
    n_updates: int = 0


@chex.dataclass(frozen=True)
class Transition:
    obs: jax.Array            # (n_agents, obs_dim)
    state: jax.Array          # (state_dim,)
    actions: jax.Array        # (n_agents,)
    avail_actions: jax.Array  # (n_agents, action_dim)
    rewards: jax.Array        # (n_agents,)
    done: jax.Array           # ()
    next_obs: jax.Array       # (n_agents, obs_dim)
    next_state: jax.Array     # (state_dim,)
    next_avail: jax.Array     # (n_agents, action_dim)


# =============================================================================
# Training Loop
# =============================================================================

def make_train(config: dict):
    scenario = map_name_to_scenario(config["MAP_NAME"])
    env = HeuristicEnemySMAX(scenario=scenario, **config["ENV_KWARGS"])
    env = SMAXLogWrapper(env)

    num_agents = env.num_agents
    action_dim = env.action_space(env.agents[0]).n
    obs_dim = env.observation_space(env.agents[0]).shape[0]
    state_dim = env.state_size

    config["NUM_UPDATES"] = int(
        (config["TOTAL_TIMESTEPS"] + config["NUM_STEPS"] * config["NUM_ENVS"] - 1)
        // (config["NUM_STEPS"] * config["NUM_ENVS"])
    )

    eps_scheduler = optax.linear_schedule(
        init_value=config["EPS_START"],
        end_value=config["EPS_FINISH"],
        transition_steps=max(1, int(config["EPS_DECAY"] * config["NUM_UPDATES"])),
    )

    def train(rng: jax.Array):
        actor = MADDPGActor(
            action_dim=action_dim,
            n_agents=num_agents,
            hidden_dim=config["HIDDEN_DIM"],
            add_agent_id=config.get("ADD_AGENT_ID", True),
        )
        critic = MADDPGCritic(
            n_agents=num_agents,
            hidden_dim=config["HIDDEN_DIM"],
        )

        rng, rng_a, rng_c = jax.random.split(rng, 3)
        dummy_obs = jnp.zeros((1, num_agents, obs_dim))
        dummy_state = jnp.zeros((1, state_dim))
        dummy_act_oh = jnp.zeros((1, num_agents, action_dim))

        actor_params = actor.init(rng_a, dummy_obs)
        critic_params = critic.init(rng_c, dummy_state, dummy_act_oh)

        actor_tx = optax.chain(
            optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
            optax.adam(learning_rate=config["LR_ACTOR"], eps=1e-5),
        )
        critic_tx = optax.chain(
            optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
            optax.adam(learning_rate=config["LR_CRITIC"], eps=1e-5),
        )

        actor_state = CustomTrainState.create(
            apply_fn=actor.apply, params=actor_params, target_params=actor_params, tx=actor_tx
        )
        critic_state = CustomTrainState.create(
            apply_fn=critic.apply, params=critic_params, target_params=critic_params, tx=critic_tx
        )

        # Replay buffer (Flashbax flat buffer)
        dummy_trans = Transition(
            obs=jnp.zeros((num_agents, obs_dim)),
            state=jnp.zeros((state_dim,)),
            actions=jnp.zeros((num_agents,), dtype=jnp.int32),
            avail_actions=jnp.ones((num_agents, action_dim)),
            rewards=jnp.zeros((num_agents,), dtype=jnp.float32),
            done=jnp.zeros((), dtype=jnp.bool_),
            next_obs=jnp.zeros((num_agents, obs_dim)),
            next_state=jnp.zeros((state_dim,)),
            next_avail=jnp.ones((num_agents, action_dim)),
        )
        buffer = fbx.make_flat_buffer(
            max_length=int(config["BUFFER_SIZE"]),
            min_length=int(config["BUFFER_BATCH_SIZE"]),
            sample_batch_size=int(config["BUFFER_BATCH_SIZE"]),
            add_sequences=False,
            add_batch_size=int(config["NUM_ENVS"] * config["NUM_STEPS"]),
        )
        buffer_state = buffer.init(dummy_trans)

        rng, rng_reset = jax.random.split(rng)
        reset_rngs = jax.random.split(rng_reset, config["NUM_ENVS"])
        obs_dict, env_state = jax.vmap(env.reset)(reset_rngs)
        last_obs = dict_to_agent_array(obs_dict, env.agents)
        last_state = obs_dict["world_state"]
        last_done = jnp.zeros(config["NUM_ENVS"], dtype=jnp.bool_)

        def _log_update(metrics, update_index):
            log_metrics(
                {key: float(value) for key, value in metrics.items()},
                step=int(update_index)
                * int(config["NUM_STEPS"])
                * int(config["NUM_ENVS"]),
            )

        def _greedy(params, obs, avail):
            logits = actor.apply(params, obs)
            masked_logits = jnp.where(avail > 0.5, logits, -1e10)
            return jnp.argmax(masked_logits, axis=-1)

        def _update_step(runner_state, update_idx):
            actor_state, critic_state, buffer_state, env_state, last_obs, last_state, last_done, rng, test_state = runner_state
            eps = eps_scheduler(actor_state.n_updates)

            # --- COLLECT ROLLOUT ---
            def _env_step(carry, _):
                env_state, last_obs, last_state, last_done, rng = carry
                rng, rng_eps, rng_act, rng_rand, rng_step = jax.random.split(rng, 5)

                avail_dict = jax.vmap(env.get_avail_actions)(env_state.env_state)
                avail_actions = dict_to_agent_array(avail_dict, env.agents).astype(jnp.float32)

                logits = actor.apply(actor_state.params, last_obs)
                masked_logits = jnp.where(avail_actions > 0.5, logits, -1e10)
                policy_act = distrax.Categorical(logits=masked_logits).sample(seed=rng_act)

                rand_logits = jnp.where(avail_actions > 0, 0.0, -1e10)
                rand_act = distrax.Categorical(logits=rand_logits).sample(seed=rng_rand)
                choose_rand = jax.random.uniform(rng_eps, policy_act.shape) < eps
                actions = jnp.where(choose_rand, rand_act, policy_act)

                env_act = {agent: actions[:, i] for i, agent in enumerate(env.agents)}
                step_rngs = jax.random.split(rng_step, config["NUM_ENVS"])
                next_obs_dict, env_state, rewards_dict, dones_dict, infos = jax.vmap(env.step)(
                    step_rngs, env_state, env_act
                )

                next_obs = dict_to_agent_array(next_obs_dict, env.agents)
                next_state = next_obs_dict["world_state"]
                rewards = dict_to_agent_array(rewards_dict, env.agents)
                global_done = dones_dict["__all__"]

                next_avail_dict = jax.vmap(env.get_avail_actions)(env_state.env_state)
                next_avail = dict_to_agent_array(next_avail_dict, env.agents).astype(jnp.float32)

                trans = Transition(
                    obs=last_obs,
                    state=last_state,
                    actions=actions,
                    avail_actions=avail_actions,
                    rewards=rewards,
                    done=global_done,
                    next_obs=next_obs,
                    next_state=next_state,
                    next_avail=next_avail,
                )
                return (env_state, next_obs, next_state, global_done, rng), (trans, infos)

            carry = (env_state, last_obs, last_state, last_done, rng)
            carry, (traj_trans, infos) = jax.lax.scan(_env_step, carry, None, config["NUM_STEPS"])
            env_state, last_obs, last_state, last_done, rng = carry

            flat_trans = jax.tree.map(
                lambda x: x.reshape((config["NUM_STEPS"] * config["NUM_ENVS"],) + x.shape[2:]),
                traj_trans,
            )
            buffer_state = buffer.add(buffer_state, flat_trans)

            # --- MADDPG LEARNING STEP ---
            def _learn(actor_state, critic_state, rng_learn):
                rng_sample, rng_gumbel = jax.random.split(rng_learn)
                batch = buffer.sample(buffer_state, rng_sample).experience.first

                # 1. Critic Update
                next_logits = actor.apply(actor_state.target_params, batch.next_obs)
                next_masked_logits = jnp.where(batch.next_avail > 0.5, next_logits, -1e10)
                next_actions_oh = jax.nn.one_hot(jnp.argmax(next_masked_logits, axis=-1), action_dim)
                target_q = critic.apply(critic_state.target_params, batch.next_state, next_actions_oh)
                y_target = jax.lax.stop_gradient(
                    batch.rewards + config["GAMMA"] * (1.0 - batch.done[:, None].astype(jnp.float32)) * target_q
                )

                actions_oh = jax.nn.one_hot(batch.actions, action_dim)

                def _critic_loss_fn(c_params):
                    q_pred = critic.apply(c_params, batch.state, actions_oh)
                    return jnp.mean(jnp.square(q_pred - y_target))

                critic_loss, c_grads = jax.value_and_grad(_critic_loss_fn)(critic_state.params)
                critic_state = critic_state.apply_gradients(grads=c_grads)
                critic_state = critic_state.replace(n_updates=critic_state.n_updates + 1)

                # 2. Actor Update (each agent substitutes its differentiable Gumbel-Softmax sample)
                def _actor_loss_fn(a_params):
                    logits = actor.apply(a_params, batch.obs)
                    soft_actions = gumbel_softmax_masked(
                        logits, batch.avail_actions, rng_gumbel, temp=config["GUMBEL_TEMP"]
                    )
                    p_reg = jnp.mean(jnp.square(logits * batch.avail_actions))

                    def _agent_q(agent_idx):
                        # Replace agent_idx's action with soft_actions[:, agent_idx, :]
                        joint_act = actions_oh.at[:, agent_idx, :].set(soft_actions[:, agent_idx, :])
                        q_all = critic.apply(critic_state.params, batch.state, joint_act)
                        return jnp.mean(q_all[:, agent_idx])

                    agent_qs = jax.vmap(_agent_q)(jnp.arange(num_agents))
                    pg_loss = -jnp.mean(agent_qs)
                    return pg_loss + config["P_REG_COEF"] * p_reg

                actor_loss, a_grads = jax.value_and_grad(_actor_loss_fn)(actor_state.params)
                actor_state = actor_state.apply_gradients(grads=a_grads)
                actor_state = actor_state.replace(n_updates=actor_state.n_updates + 1)

                # 3. Soft Polyak Target Updates
                tau = config["TAU"]
                new_actor_targ = jax.tree.map(
                    lambda p, tp: tau * p + (1.0 - tau) * tp,
                    actor_state.params,
                    actor_state.target_params,
                )
                new_critic_targ = jax.tree.map(
                    lambda p, tp: tau * p + (1.0 - tau) * tp,
                    critic_state.params,
                    critic_state.target_params,
                )
                actor_state = actor_state.replace(target_params=new_actor_targ)
                critic_state = critic_state.replace(target_params=new_critic_targ)

                return actor_state, critic_state, actor_loss, critic_loss

            rng, rng_learn = jax.random.split(rng)
            actor_state, critic_state, actor_loss, critic_loss = jax.lax.cond(
                buffer.can_sample(buffer_state),
                lambda: _learn(actor_state, critic_state, rng_learn),
                lambda: (actor_state, critic_state, jnp.zeros(()), jnp.zeros(())),
            )

            # --- METRICS ---
            done_ep = infos["returned_episode"].astype(jnp.float32)
            n_done = jnp.maximum(done_ep.sum(), 1.0)
            metrics = {
                "loss": actor_loss + critic_loss,
                "actor_loss": actor_loss,
                "critic_loss": critic_loss,
                "epsilon": eps,
                "returned_won_episode": (infos["returned_won_episode"] * done_ep).sum() / n_done,
                "returned_episode_returns": (infos["returned_episode_returns"] * done_ep).sum() / n_done,
                "returned_episode_lengths": (infos["returned_episode_lengths"] * done_ep).sum() / n_done,
                "returned_episode": done_ep.sum() / num_agents,
            }

            # Periodic greedy evaluation (epsilon = 0) during training
            eval_interval = max(
                1, int(config.get("TEST_INTERVAL", 0.05) * config["NUM_UPDATES"])
            )

            def _run_eval(rng_eval):
                def greedy_fn(obs, avail):
                    return _greedy(actor_state.params, obs, avail)

                return greedy_eval_rollout_multiseed(
                    env=env,
                    agents=env.agents,
                    num_agents=num_agents,
                    rng=rng_eval,
                    n_test_seeds=int(config.get("TEST_NUM_SEEDS", 5)),
                    n_env=int(config.get("TEST_NUM_ENVS", 128)),
                    n_steps=int(config.get("TEST_NUM_STEPS", 128)),
                    greedy_fn=greedy_fn,
                    dict_to_agent_array=dict_to_agent_array,
                )

            rng, rng_eval = jax.random.split(rng)
            new_test_state = jax.lax.cond(
                (update_idx + 1) % eval_interval == 0,
                lambda: _run_eval(rng_eval),
                lambda: test_state,
            )
            for k in test_template:
                arr = new_test_state[k]
                metrics[f"test_{k}/mean"] = jnp.mean(arr)
                metrics[f"test_{k}/std"] = jnp.std(arr)

            if config.get("LOG_IN_LOOP", True):
                jax.debug.callback(_log_update, metrics, update_idx + 1)

            runner_state = (
                actor_state,
                critic_state,
                buffer_state,
                env_state,
                last_obs,
                last_state,
                last_done,
                rng,
                new_test_state,
            )
            return runner_state, metrics

        n_test_seeds = int(config.get("TEST_NUM_SEEDS", 5))
        test_template = {
            "returned_won_episode": jnp.zeros((n_test_seeds,)),
            "returned_episode_returns": jnp.zeros((n_test_seeds,)),
            "returned_episode_lengths": jnp.zeros((n_test_seeds,)),
            "returned_episode": jnp.zeros((n_test_seeds,)),
        }
        runner_state = (
            actor_state,
            critic_state,
            buffer_state,
            env_state,
            last_obs,
            last_state,
            last_done,
            rng,
            test_template,
        )
        runner_state, metrics = jax.lax.scan(
            _update_step, runner_state, jnp.arange(config["NUM_UPDATES"])
        )
        return {"metrics": metrics, "params": runner_state[0].params}

    return train


@hydra.main(version_base=None, config_path="config", config_name="maddpg_smax")
def main(config):
    config = OmegaConf.to_container(config)

    wandb.init(
        entity=config.get("ENTITY", None),
        project=config["WANDB_PROJECT"],
        tags=["MADDPG", "SMAX", config["MAP_NAME"]],
        config=config,
        mode=config["WANDB_MODE"],
    )

    rng = jax.random.PRNGKey(config.get("SEED", 42))
    out = jax.jit(make_train(config))(rng)
    final = out["metrics"]
    print(
        f"MADDPG on {config['MAP_NAME']} | "
        f"test win rate: {float(final['test_returned_won_episode/mean'][-1]):.3f} ± "
        f"{float(final['test_returned_won_episode/std'][-1]):.3f} | "
        f"test return: {float(final['test_returned_episode_returns/mean'][-1]):.3f} ± "
        f"{float(final['test_returned_episode_returns/std'][-1]):.3f}"
    )
    wandb.finish()


if __name__ == "__main__":
    main()
