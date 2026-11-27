"""QTRAN (Learning to Factorize with Transformation) in 100% JAX/Flax for SMAX.

Based on:
- 'QTRAN: Learning to Factorize with Transformation for Cooperative Multi-Agent
  Reinforcement Learning' (Son et al., ICML 2019)
- Reference: temp/QPLEX/pymarl-master/src/modules/mixers/qtran.py & qtran_learner.py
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


# =============================================================================
# QTRAN Networks (Flax Linen)
# =============================================================================

class AgentQNet(nn.Module):
    """Per-agent Q-network returning both Q-values and hidden state encoding."""

    action_dim: int
    n_agents: int
    hidden_dim: int = 128
    add_agent_id: bool = True

    @nn.compact
    def __call__(self, obs: jax.Array) -> tuple[jax.Array, jax.Array]:
        # obs: (batch, n_agents, obs_dim)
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
        h = nn.Dense(self.hidden_dim, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        h = nn.relu(h)
        q_vals = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(h)
        return q_vals, h


class QTranMixer(nn.Module):
    """QTRAN-Base Mixer (qtran_paper architecture).

    Computes:
      - Q_jt(s, h, u): joint action-value estimate using summed per-agent (h_i, u_i) encodings
      - V_jt(s): state-value transformation baseline
    """

    n_agents: int
    action_dim: int
    embed_dim: int = 64
    hidden_dim: int = 128

    @nn.compact
    def __call__(
        self,
        state: jax.Array,
        hidden_states: jax.Array,
        actions_onehot: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Forward pass.

        Args:
            state: (batch, state_dim)
            hidden_states: (batch, n_agents, hidden_dim)
            actions_onehot: (batch, n_agents, action_dim)
        Returns:
            q_jt: (batch,)
            v_jt: (batch,)
        """
        ae_dim = self.hidden_dim + self.action_dim
        agent_sa = jnp.concatenate([hidden_states, actions_onehot], axis=-1)
        ae = nn.Dense(ae_dim, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(agent_sa)
        ae = nn.relu(ae)
        ae = nn.Dense(ae_dim, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(ae)
        ae_sum = jnp.sum(ae, axis=1)  # (batch, ae_dim)

        q_in = jnp.concatenate([state, ae_sum], axis=-1)
        q = nn.Dense(self.embed_dim, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(q_in)
        q = nn.relu(q)
        q = nn.Dense(self.embed_dim, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(q)
        q = nn.relu(q)
        q_jt = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(q).squeeze(-1)

        v = nn.Dense(self.embed_dim, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(state)
        v = nn.relu(v)
        v = nn.Dense(self.embed_dim, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(v)
        v = nn.relu(v)
        v_jt = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(v).squeeze(-1)

        return q_jt, v_jt


class QTRANModel(nn.Module):
    action_dim: int
    n_agents: int
    hidden_dim: int = 128
    embed_dim: int = 64
    add_agent_id: bool = True

    def setup(self):
        self.agent_net = AgentQNet(
            action_dim=self.action_dim,
            n_agents=self.n_agents,
            hidden_dim=self.hidden_dim,
            add_agent_id=self.add_agent_id,
        )
        self.mixer = QTranMixer(
            n_agents=self.n_agents,
            action_dim=self.action_dim,
            embed_dim=self.embed_dim,
            hidden_dim=self.hidden_dim,
        )

    def encode_q(self, obs: jax.Array) -> tuple[jax.Array, jax.Array]:
        return self.agent_net(obs)

    def mix(
        self, state: jax.Array, hidden_states: jax.Array, actions_onehot: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return self.mixer(state, hidden_states, actions_onehot)

    def __call__(
        self,
        obs: jax.Array,
        state: jax.Array,
        actions_onehot: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        q_vals, h = self.agent_net(obs)
        q_jt, v_jt = self.mixer(state, h, actions_onehot)
        return q_vals, h, q_jt, v_jt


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
    reward: jax.Array         # ()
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
        model = QTRANModel(
            action_dim=action_dim,
            n_agents=num_agents,
            hidden_dim=config["HIDDEN_DIM"],
            embed_dim=config["MIXING_EMBED_DIM"],
            add_agent_id=config.get("ADD_AGENT_ID", True),
        )

        rng, rng_init = jax.random.split(rng)
        dummy_obs = jnp.zeros((1, num_agents, obs_dim))
        dummy_state = jnp.zeros((1, state_dim))
        dummy_act_oh = jnp.zeros((1, num_agents, action_dim))
        params = model.init(rng_init, dummy_obs, dummy_state, dummy_act_oh)

        tx = optax.chain(
            optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
            optax.adam(learning_rate=config["LR"], eps=1e-5),
        )
        train_state = CustomTrainState.create(
            apply_fn=model.apply, params=params, target_params=params, tx=tx
        )

        # Replay buffer (Flashbax flat buffer)
        dummy_trans = Transition(
            obs=jnp.zeros((num_agents, obs_dim)),
            state=jnp.zeros((state_dim,)),
            actions=jnp.zeros((num_agents,), dtype=jnp.int32),
            avail_actions=jnp.ones((num_agents, action_dim)),
            reward=jnp.zeros((), dtype=jnp.float32),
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
            q_vals, _ = model.apply(params, obs, method=model.encode_q)
            masked_q = jnp.where(avail > 0.5, q_vals, -1e10)
            return jnp.argmax(masked_q, axis=-1)

        def _update_step(runner_state, update_idx):
            train_state, buffer_state, env_state, last_obs, last_state, last_done, rng, test_state = runner_state
            eps = eps_scheduler(train_state.n_updates)

            # --- COLLECT ROLLOUT (epsilon-greedy) ---
            def _env_step(carry, _):
                env_state, last_obs, last_state, last_done, rng = carry
                rng, rng_eps, rng_rand, rng_step = jax.random.split(rng, 4)

                avail_dict = jax.vmap(env.get_avail_actions)(env_state.env_state)
                avail_actions = dict_to_agent_array(avail_dict, env.agents).astype(jnp.float32)

                greedy_act = _greedy(train_state.params, last_obs, avail_actions)

                rand_logits = jnp.where(avail_actions > 0, 0.0, -1e10)
                rand_act = distrax.Categorical(logits=rand_logits).sample(seed=rng_rand)
                choose_rand = jax.random.uniform(rng_eps, greedy_act.shape) < eps
                actions = jnp.where(choose_rand, rand_act, greedy_act)

                env_act = {agent: actions[:, i] for i, agent in enumerate(env.agents)}
                step_rngs = jax.random.split(rng_step, config["NUM_ENVS"])
                next_obs_dict, env_state, rewards_dict, dones_dict, infos = jax.vmap(env.step)(
                    step_rngs, env_state, env_act
                )

                next_obs = dict_to_agent_array(next_obs_dict, env.agents)
                next_state = next_obs_dict["world_state"]
                team_reward = rewards_dict[env.agents[0]]
                global_done = dones_dict["__all__"]

                next_avail_dict = jax.vmap(env.get_avail_actions)(env_state.env_state)
                next_avail = dict_to_agent_array(next_avail_dict, env.agents).astype(jnp.float32)

                trans = Transition(
                    obs=last_obs,
                    state=last_state,
                    actions=actions,
                    avail_actions=avail_actions,
                    reward=team_reward,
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

            # --- QTRAN LEARNING STEP ---
            def _learn(train_state, rng):
                rng, rng_sample = jax.random.split(rng)
                batch = buffer.sample(buffer_state, rng_sample).experience.first

                # Compute Double-Q targets outside autodiff
                if config.get("DOUBLE_Q", True):
                    next_q_live, _ = model.apply(train_state.params, batch.next_obs, method=model.encode_q)
                    next_q_live = jnp.where(batch.next_avail > 0.5, next_q_live, -1e10)
                    next_actions = jnp.argmax(next_q_live, axis=-1)
                else:
                    next_q_targ, _ = model.apply(train_state.target_params, batch.next_obs, method=model.encode_q)
                    next_q_targ = jnp.where(batch.next_avail > 0.5, next_q_targ, -1e10)
                    next_actions = jnp.argmax(next_q_targ, axis=-1)

                _, next_h_targ = model.apply(train_state.target_params, batch.next_obs, method=model.encode_q)
                next_actions_oh = jax.nn.one_hot(next_actions, action_dim)
                target_joint_qs, _ = model.apply(
                    train_state.target_params,
                    batch.next_state,
                    next_h_targ,
                    next_actions_oh,
                    method=model.mix,
                )
                td_targets = jax.lax.stop_gradient(
                    batch.reward + config["GAMMA"] * (1.0 - batch.done.astype(jnp.float32)) * target_joint_qs
                )

                chosen_actions_oh = jax.nn.one_hot(batch.actions, action_dim)

                def _loss_fn(params):
                    q_vals, h_cur = model.apply(params, batch.obs, method=model.encode_q)
                    chosen_q_i = jnp.take_along_axis(q_vals, batch.actions[..., None], axis=-1).squeeze(-1)

                    masked_q_cur = jnp.where(batch.avail_actions > 0.5, q_vals, -1e10)
                    max_q_i = jnp.max(masked_q_cur, axis=-1)
                    max_actions = jnp.argmax(masked_q_cur, axis=-1)
                    max_actions_oh = jax.nn.one_hot(max_actions, action_dim)

                    # 1. TD Loss
                    joint_qs, vs = model.apply(
                        params, batch.state, h_cur, chosen_actions_oh, method=model.mix
                    )
                    td_loss = jnp.mean(jnp.square(joint_qs - td_targets))

                    # 2. Opt Loss: Q'_sum(s, u_bar) - stop_grad(Q_jt(s, u_bar)) + V_jt(s) = 0
                    max_joint_qs, _ = model.apply(
                        params, batch.state, h_cur, max_actions_oh, method=model.mix
                    )
                    opt_err = jnp.sum(max_q_i, axis=-1) - jax.lax.stop_gradient(max_joint_qs) + vs
                    opt_loss = jnp.mean(jnp.square(opt_err))

                    # 3. Nopt Loss: min(Q'_sum(s, u) - stop_grad(Q_jt(s, u)) + V_jt(s), 0)^2
                    nopt_val = jnp.sum(chosen_q_i, axis=-1) - jax.lax.stop_gradient(joint_qs) + vs
                    nopt_err = jnp.minimum(nopt_val, 0.0)
                    nopt_loss = jnp.mean(jnp.square(nopt_err))

                    total_loss = (
                        td_loss
                        + config["OPT_LOSS"] * opt_loss
                        + config["NOPT_MIN_LOSS"] * nopt_loss
                    )
                    return total_loss, (td_loss, opt_loss, nopt_loss)

                (loss, (td_l, opt_l, nopt_l)), grads = jax.value_and_grad(_loss_fn, has_aux=True)(
                    train_state.params
                )
                train_state = train_state.apply_gradients(grads=grads)
                train_state = train_state.replace(n_updates=train_state.n_updates + 1)

                tau = config["TAU"]
                new_target = jax.tree.map(
                    lambda p, tp: tau * p + (1.0 - tau) * tp,
                    train_state.params,
                    train_state.target_params,
                )
                train_state = train_state.replace(target_params=new_target)
                return train_state, (loss, td_l, opt_l, nopt_l)

            train_state, (loss, td_l, opt_l, nopt_l) = jax.lax.cond(
                buffer.can_sample(buffer_state),
                lambda: _learn(train_state, rng),
                lambda: (train_state, (jnp.zeros(()), jnp.zeros(()), jnp.zeros(()), jnp.zeros(()))),
            )

            # --- METRICS ---
            done_ep = infos["returned_episode"].astype(jnp.float32)
            n_done = jnp.maximum(done_ep.sum(), 1.0)
            metrics = {
                "loss": loss,
                "td_loss": td_l,
                "opt_loss": opt_l,
                "nopt_loss": nopt_l,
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
                    return _greedy(train_state.params, obs, avail)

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
                train_state,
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
            train_state,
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


@hydra.main(version_base=None, config_path="config", config_name="qtran_smax")
def main(config):
    config = OmegaConf.to_container(config)

    wandb.init(
        entity=config.get("ENTITY", None),
        project=config["WANDB_PROJECT"],
        tags=["QTRAN", "SMAX", config["MAP_NAME"]],
        config=config,
        mode=config["WANDB_MODE"],
    )

    rng = jax.random.PRNGKey(config.get("SEED", 42))
    out = jax.jit(make_train(config))(rng)
    final = out["metrics"]
    print(
        f"QTRAN on {config['MAP_NAME']} | "
        f"test win rate: {float(final['test_returned_won_episode/mean'][-1]):.3f} ± "
        f"{float(final['test_returned_won_episode/std'][-1]):.3f} | "
        f"test return: {float(final['test_returned_episode_returns/mean'][-1]):.3f} ± "
        f"{float(final['test_returned_episode_returns/std'][-1]):.3f}"
    )
    wandb.finish()


if __name__ == "__main__":
    main()
