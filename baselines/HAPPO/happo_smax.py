"""HAPPO (Heterogeneous-Agent Proximal Policy Optimization) in 100% JAX/Flax for SMAX.

Based on:
- 'Trust Region Policy Optimisation in Multi-Agent Reinforcement Learning'
  (Kuba et al., ICLR 2022)
- Reference: temp/HAPPO-HATRPO/algorithms/happo_trainer.py &
  runners/separated/base_runner.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import NamedTuple

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import distrax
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
# Helpers & Networks (Flax Linen)
# =============================================================================

def dict_to_agent_array(d: dict, agent_list: list[str]) -> jax.Array:
    return jnp.stack([d[agent] for agent in agent_list], axis=1)


class SingleAgentActor(nn.Module):
    """Unshared per-agent policy network."""

    action_dim: int
    hidden_dim: int = 64

    @nn.compact
    def __call__(self, obs: jax.Array, avail_actions: jax.Array) -> jax.Array:
        h = nn.Dense(self.hidden_dim, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(obs)
        h = nn.tanh(h)
        h = nn.Dense(self.hidden_dim, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(h)
        h = nn.tanh(h)
        logits = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(h)
        return jnp.where(avail_actions > 0.5, logits, -1e10)


class CentralizedCritic(nn.Module):
    """Centralized V(s) critic taking SMAX global state."""

    hidden_dim: int = 64

    @nn.compact
    def __call__(self, state: jax.Array) -> jax.Array:
        h = nn.Dense(self.hidden_dim, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(state)
        h = nn.tanh(h)
        h = nn.Dense(self.hidden_dim, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(h)
        h = nn.tanh(h)
        return nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(h).squeeze(-1)


# =============================================================================
# Rollout Transition
# =============================================================================

class Transition(NamedTuple):
    done: jnp.ndarray          # (n_envs,)
    action: jnp.ndarray        # (n_envs, n_agents)
    value: jnp.ndarray         # (n_envs,)
    reward: jnp.ndarray        # (n_envs,)
    log_prob: jnp.ndarray      # (n_envs, n_agents)
    obs: jnp.ndarray           # (n_envs, n_agents, obs_dim)
    state: jnp.ndarray         # (n_envs, state_dim)
    info: dict
    avail_actions: jnp.ndarray # (n_envs, n_agents, act_dim)


# =============================================================================
# Training Pipeline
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

    def _linear_schedule(base_lr):
        def schedule(count):
            frac = 1.0 - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"])) / max(1, config["NUM_UPDATES"])
            return base_lr * jnp.maximum(frac, 0.0)
        return schedule

    def train(rng: jax.Array):
        actor = SingleAgentActor(action_dim=action_dim, hidden_dim=config["HIDDEN_DIM"])
        critic = CentralizedCritic(hidden_dim=config["HIDDEN_DIM"])

        # Initialize unshared per-agent actor parameters: leading axis = num_agents
        rng, rng_a, rng_c = jax.random.split(rng, 3)
        dummy_single_obs = jnp.zeros((1, obs_dim))
        dummy_single_avail = jnp.ones((1, action_dim))
        actor_keys = jax.random.split(rng_a, num_agents)
        actor_params = jax.vmap(
            lambda k: actor.init(k, dummy_single_obs, dummy_single_avail)
        )(actor_keys)

        dummy_state = jnp.zeros((1, state_dim))
        critic_params = critic.init(rng_c, dummy_state)

        actor_lr = _linear_schedule(config["LR_ACTOR"]) if config["ANNEAL_LR"] else config["LR_ACTOR"]
        critic_lr = _linear_schedule(config["LR_CRITIC"]) if config["ANNEAL_LR"] else config["LR_CRITIC"]

        actor_tx = optax.chain(
            optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
            optax.adam(learning_rate=actor_lr, eps=1e-5),
        )
        critic_tx = optax.chain(
            optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
            optax.adam(learning_rate=critic_lr, eps=1e-5),
        )

        # Per-agent optimizer state: leading axis = num_agents
        actor_opt_state = jax.vmap(actor_tx.init)(actor_params)
        critic_state = TrainState.create(
            apply_fn=critic.apply, params=critic_params, tx=critic_tx
        )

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

        def _all_agent_logits(a_params, obs, avail):
            return jax.vmap(actor.apply, in_axes=(0, 1, 1), out_axes=1)(
                a_params, obs, avail
            )

        def _greedy(a_params, obs, avail):
            logits = _all_agent_logits(a_params, obs, avail)
            return jnp.argmax(logits, axis=-1)

        def _update_step(runner_state, update_index):
            actor_params, actor_opt_state, critic_state, env_state, last_obs, last_state, last_done, rng, test_state = runner_state

            # --- ROLLOUT ---
            def _env_step(carry, _):
                env_state, last_obs, last_state, last_done, rng = carry
                rng, rng_act, rng_step = jax.random.split(rng, 3)

                avail_dict = jax.vmap(env.get_avail_actions)(env_state.env_state)
                avail_actions = dict_to_agent_array(avail_dict, env.agents).astype(jnp.float32)

                logits = _all_agent_logits(actor_params, last_obs, avail_actions)
                pi = distrax.Categorical(logits=logits)
                action = pi.sample(seed=rng_act)
                log_prob = pi.log_prob(action)
                value = critic.apply(critic_state.params, last_state)

                actions_dict = {agent: action[:, i] for i, agent in enumerate(env.agents)}
                step_rngs = jax.random.split(rng_step, config["NUM_ENVS"])
                obs_dict, env_state, rewards_dict, dones_dict, infos = jax.vmap(env.step)(
                    step_rngs, env_state, actions_dict
                )

                obs = dict_to_agent_array(obs_dict, env.agents)
                state = obs_dict["world_state"]
                reward = rewards_dict[env.agents[0]]
                done = dones_dict["__all__"]

                transition = Transition(
                    done=last_done,
                    action=action,
                    value=value,
                    reward=reward,
                    log_prob=log_prob,
                    obs=last_obs,
                    state=last_state,
                    info=infos,
                    avail_actions=avail_actions,
                )
                return (env_state, obs, state, done, rng), transition

            carry = (env_state, last_obs, last_state, last_done, rng)
            carry, traj_batch = jax.lax.scan(_env_step, carry, None, length=config["NUM_STEPS"])
            env_state, last_obs, last_state, last_done, rng = carry

            # --- GAE CALCULATION ---
            last_val = critic.apply(critic_state.params, last_state)

            def _calculate_gae(traj_batch, last_val, last_done):
                def _get_advantages(carry, transition_and_done):
                    gae, next_val, next_done = carry
                    transition, done = transition_and_done
                    delta = (
                        transition.reward
                        + config["GAMMA"] * next_val * (1.0 - next_done.astype(jnp.float32))
                        - transition.value
                    )
                    gae = (
                        delta
                        + config["GAMMA"]
                        * config["GAE_LAMBDA"]
                        * (1.0 - next_done.astype(jnp.float32))
                        * gae
                    )
                    return (gae, transition.value, done), gae

                _, advantages = jax.lax.scan(
                    _get_advantages,
                    (jnp.zeros_like(last_val), last_val, last_done),
                    (traj_batch, traj_batch.done),
                    reverse=True,
                )
                returns = advantages + traj_batch.value
                return advantages, returns

            advantages, targets = _calculate_gae(traj_batch, last_val, last_done)
            norm_adv = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            batch_size = config["NUM_STEPS"] * config["NUM_ENVS"]

            # --- SEQUENTIAL HAPPO ACTOR UPDATE (permuted agent order) ---
            rng, rng_perm, rng_actor, rng_critic = jax.random.split(rng, 4)
            agent_perm = jax.random.permutation(rng_perm, num_agents)
            init_factor = jnp.ones((config["NUM_STEPS"], config["NUM_ENVS"]), dtype=jnp.float32)

            def _update_single_agent(carry, agent_idx):
                a_params, a_opt_state, factor, rng_loop = carry
                single_p = jax.tree.map(lambda p: p[agent_idx], a_params)
                single_opt = jax.tree.map(lambda o: o[agent_idx], a_opt_state)

                obs_i = traj_batch.obs[:, :, agent_idx, :]
                act_i = traj_batch.action[:, :, agent_idx]
                avail_i = traj_batch.avail_actions[:, :, agent_idx, :]
                old_lp_i = traj_batch.log_prob[:, :, agent_idx]

                def _agent_epoch(epoch_carry, _):
                    sp, so, rng_e = epoch_carry
                    rng_e, rng_p = jax.random.split(rng_e)
                    perm = jax.random.permutation(rng_p, batch_size)

                    flat = (obs_i, act_i, avail_i, old_lp_i, norm_adv, factor)
                    flat = jax.tree.map(lambda x: x.reshape((batch_size,) + x.shape[2:]), flat)
                    shuffled = jax.tree.map(lambda x: jnp.take(x, perm, axis=0), flat)
                    mbs = jax.tree.map(
                        lambda x: jnp.reshape(x, (config["NUM_MINIBATCHES"], -1) + x.shape[1:]),
                        shuffled,
                    )

                    def _mb_step(mb_carry, mb):
                        sp_mb, so_mb = mb_carry
                        obs_mb, act_mb, avail_mb, old_lp_mb, adv_mb, fac_mb = mb

                        def _a_loss(p):
                            logits = actor.apply(p, obs_mb, avail_mb)
                            pi = distrax.Categorical(logits=logits)
                            lp = pi.log_prob(act_mb)
                            ratio = jnp.exp(lp - old_lp_mb)
                            surr1 = ratio * adv_mb
                            surr2 = jnp.clip(
                                ratio, 1.0 - config["CLIP_EPS"], 1.0 + config["CLIP_EPS"]
                            ) * adv_mb
                            pg_loss = -jnp.mean(fac_mb * jnp.minimum(surr1, surr2))
                            ent = jnp.mean(pi.entropy())
                            return pg_loss - config["ENT_COEF"] * ent, (pg_loss, ent)

                        (loss_val, (pg_l, ent_l)), grads = jax.value_and_grad(_a_loss, has_aux=True)(sp_mb)
                        updates, so_mb = actor_tx.update(grads, so_mb, sp_mb)
                        sp_mb = optax.apply_updates(sp_mb, updates)
                        return (sp_mb, so_mb), (pg_l, ent_l)

                    (sp, so), (pg_ls, ent_ls) = jax.lax.scan(_mb_step, (sp, so), mbs)
                    return (sp, so, rng_e), (pg_ls.mean(), ent_ls.mean())

                (single_p, single_opt, rng_loop), (a_loss_mean, ent_mean) = jax.lax.scan(
                    _agent_epoch, (single_p, single_opt, rng_loop), None, length=config["UPDATE_EPOCHS"]
                )

                # Update compound importance factor: M <- M * (pi_new / pi_old)
                new_logits = actor.apply(single_p, obs_i, avail_i)
                new_lp_i = distrax.Categorical(logits=new_logits).log_prob(act_i)
                imp_ratio = jnp.clip(
                    jnp.exp(new_lp_i - old_lp_i),
                    1.0 - config["CLIP_EPS"],
                    1.0 + config["CLIP_EPS"],
                )
                new_factor = factor * imp_ratio

                a_params = jax.tree.map(lambda p, sp_new: p.at[agent_idx].set(sp_new), a_params, single_p)
                a_opt_state = jax.tree.map(lambda o, so_new: o.at[agent_idx].set(so_new), a_opt_state, single_opt)
                return (a_params, a_opt_state, new_factor, rng_loop), (a_loss_mean.mean(), ent_mean.mean())

            (actor_params, actor_opt_state, _, _), (a_losses, ents) = jax.lax.scan(
                _update_single_agent,
                (actor_params, actor_opt_state, init_factor, rng_actor),
                agent_perm,
            )

            # --- CENTRALIZED CRITIC UPDATE ---
            def _critic_epoch(c_carry, _):
                c_state, rng_c_ep = c_carry
                rng_c_ep, rng_p = jax.random.split(rng_c_ep)
                perm = jax.random.permutation(rng_p, batch_size)

                flat = (traj_batch.state, traj_batch.value, targets)
                flat = jax.tree.map(lambda x: x.reshape((batch_size,) + x.shape[2:]), flat)
                shuffled = jax.tree.map(lambda x: jnp.take(x, perm, axis=0), flat)
                mbs = jax.tree.map(
                    lambda x: jnp.reshape(x, (config["NUM_MINIBATCHES"], -1) + x.shape[1:]),
                    shuffled,
                )

                def _c_mb_step(cs, mb):
                    s_mb, v_old_mb, ret_mb = mb

                    def _c_loss(cp):
                        v_pred = critic.apply(cp, s_mb)
                        v_clipped = v_old_mb + jnp.clip(
                            v_pred - v_old_mb, -config["CLIP_EPS"], config["CLIP_EPS"]
                        )
                        v_loss1 = jnp.square(v_pred - ret_mb)
                        v_loss2 = jnp.square(v_clipped - ret_mb)
                        return 0.5 * config["VF_COEF"] * jnp.maximum(v_loss1, v_loss2).mean()

                    c_loss, c_grads = jax.value_and_grad(_c_loss)(cs.params)
                    cs = cs.apply_gradients(grads=c_grads)
                    return cs, c_loss

                c_state, c_losses = jax.lax.scan(_c_mb_step, c_state, mbs)
                return (c_state, rng_c_ep), c_losses.mean()

            (critic_state, _), c_losses = jax.lax.scan(
                _critic_epoch, (critic_state, rng_critic), None, length=config["UPDATE_EPOCHS"]
            )

            # --- METRICS & PERIODIC TEST EVAL ---
            actor_loss_m = a_losses.mean()
            critic_loss_m = c_losses.mean()
            entropy_m = ents.mean()

            done_ep = traj_batch.info["returned_episode"].astype(jnp.float32)
            n_done = jnp.maximum(done_ep.sum(), 1.0)
            metrics = {
                "loss": actor_loss_m + critic_loss_m,
                "actor_loss": actor_loss_m,
                "critic_loss": critic_loss_m,
                "entropy": entropy_m,
                "returned_won_episode": (traj_batch.info["returned_won_episode"] * done_ep).sum() / n_done,
                "returned_episode_returns": (traj_batch.info["returned_episode_returns"] * done_ep).sum() / n_done,
                "returned_episode_lengths": (traj_batch.info["returned_episode_lengths"] * done_ep).sum() / n_done,
                "returned_episode": done_ep.sum() / num_agents,
            }

            eval_interval = max(
                1, int(config.get("TEST_INTERVAL", 0.05) * config["NUM_UPDATES"])
            )

            def _run_eval(rng_eval):
                def greedy_fn(obs, avail):
                    return _greedy(actor_params, obs, avail)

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
                (update_index + 1) % eval_interval == 0,
                lambda: _run_eval(rng_eval),
                lambda: test_state,
            )
            for k in test_template:
                arr = new_test_state[k]
                metrics[f"test_{k}/mean"] = jnp.mean(arr)
                metrics[f"test_{k}/std"] = jnp.std(arr)

            if config.get("LOG_IN_LOOP", True):
                jax.debug.callback(_log_update, metrics, update_index + 1)

            runner_state = (
                actor_params,
                actor_opt_state,
                critic_state,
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
            actor_params,
            actor_opt_state,
            critic_state,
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
        return {"metrics": metrics, "params": runner_state[0]}

    return train


@hydra.main(version_base=None, config_path="config", config_name="happo_smax")
def main(config):
    config = OmegaConf.to_container(config)

    wandb.init(
        entity=config.get("ENTITY", None),
        project=config["WANDB_PROJECT"],
        tags=["HAPPO", "SMAX", config["MAP_NAME"]],
        config=config,
        mode=config["WANDB_MODE"],
    )

    rng = jax.random.PRNGKey(config.get("SEED", 42))
    out = jax.jit(make_train(config))(rng)
    final = out["metrics"]
    print(
        f"HAPPO on {config['MAP_NAME']} | "
        f"test win rate: {float(final['test_returned_won_episode/mean'][-1]):.3f} ± "
        f"{float(final['test_returned_won_episode/std'][-1]):.3f} | "
        f"test return: {float(final['test_returned_episode_returns/mean'][-1]):.3f} ± "
        f"{float(final['test_returned_episode_returns/std'][-1]):.3f}"
    )
    wandb.finish()


if __name__ == "__main__":
    main()
