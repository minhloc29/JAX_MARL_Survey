"""QPLEX (Duplex Dueling Multi-Agent Q-Learning) in 100% JAX/Flax for SMAX.

Based on:
- 'QPLEX: Duplex Dueling Multi-Agent Q-Learning' (Wang et al., ICLR 2021)
- Reference: temp/QPLEX/pymarl-master/src/modules/mixers/dmaq_qatten.py &
  learners/dmaq_qatten_learner.py
"""

from __future__ import annotations

import sys
from functools import partial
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
    greedy_eval_rollout_stateful,
    log_metrics,
)
from jaxmarl.environments.smax import HeuristicEnemySMAX, map_name_to_scenario
from jaxmarl.wrappers.baselines import SMAXLogWrapper


# =============================================================================
# Helpers
# =============================================================================

def dict_to_agent_array(d: dict, agent_list: list[str]) -> jax.Array:
    return jnp.stack([d[agent] for agent in agent_list], axis=1)


def add_agent_id(obs: jax.Array, n_agents: int) -> jax.Array:
    """Append a per-position one-hot agent id along the last (agent) axis.

    ``obs`` has shape (..., n_agents, obs_dim); the result is (..., n_agents,
    obs_dim + n_agents). This is applied *before* the shared-weights recurrent
    agent network so each agent remains distinguishable.
    """
    ids = jnp.broadcast_to(
        jnp.eye(n_agents, dtype=obs.dtype)[None, ...],
        obs.shape[:-1] + (n_agents,),
    )
    return jnp.concatenate([obs, ids], axis=-1)


def agent_major_obs(obs: jax.Array, n_agents: int) -> jax.Array:
    """Augment obs with agent id and reorder to agent-major for the shared net.

    ``obs``: (time, batch, n_agents, obs_dim) -> (n_agents, time, batch,
    obs_dim + n_agents).
    """
    obs_aug = add_agent_id(obs, n_agents)
    return jnp.moveaxis(obs_aug, 2, 0)


# =============================================================================
# QPLEX Networks (Flax Linen)
# =============================================================================

class ScannedRNN(nn.Module):
    """Scan-compatible GRU cell so a recurrent agent compiles under ``lax.scan``.

    Mirrors the framework's own DRQN baselines (``qmix_rnn`` / ``vdn_rnn``): the
    cell is stateless across ``lax.scan`` iterations and resets its hidden state
    whenever the episode ends, avoiding spurious memory bleed between episodes.
    """

    @partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry, x):
        ins, resets = x
        rnn_state = carry
        hidden_size = ins.shape[-1]
        rnn_state = jnp.where(
            resets[:, np.newaxis],
            self.initialize_carry(hidden_size, *ins.shape[:-1]),
            rnn_state,
        )
        new_rnn_state, y = nn.GRUCell(hidden_size)(rnn_state, ins)
        return new_rnn_state, y

    @staticmethod
    def initialize_carry(hidden_size, *batch_size):
        # Use a dummy key since the default state init fn is just zeros.
        return nn.GRUCell(hidden_size, parent=None).initialize_carry(
            jax.random.PRNGKey(0), (*batch_size, hidden_size)
        )


class AgentQNet(nn.Module):
    """Recurrent per-agent Q-network returning Q_i(o_i, a_i).

    SMAX is partially observable (agents only see units within sight range), so
    a stateless MLP has no memory of which enemy it has been trading with and
    collapses to ~0 win rate on ``3s5z``. This DRQN wraps the MLP in a ``GRUCell``
    (``ScannedRNN``). Mirroring ``qmix_rnn`` / ``vdn_rnn``: parameters are shared
    across agents (``vmap`` over the agent axis) and the agent one-hot id is
    injected into the observation before the network (see
    :func:`add_agent_id`). Control-scope: ``HeuristicEnemy`` wraps the env so the
    network acts for the allies only (enemies are heuristic).
    """

    action_dim: int
    hidden_dim: int = 128
    init_scale: float = 1.0

    @nn.compact
    def __call__(self, hidden: jax.Array, obs: jax.Array, dones: jax.Array) -> tuple[jax.Array, jax.Array]:
        # obs: (time, batch, obs_dim+a n), hidden: (batch, hidden_dim), dones: (time, batch)
        embedding = nn.Dense(
            self.hidden_dim,
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
        )(obs)
        embedding = nn.relu(embedding)

        rnn_in = (embedding, dones)
        hidden, rnn_out = ScannedRNN()(hidden, rnn_in)

        q_vals = nn.Dense(
            self.action_dim,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
        )(rnn_out)
        return hidden, q_vals


class QattenWeight(nn.Module):
    """Multi-head attention transformation weights + state value bias V(s)."""

    n_agents: int
    embed_dim: int = 32
    hypernet_embed: int = 64
    n_head: int = 4
    attend_reg_coef: float = 0.001
    weighted_head: bool = True
    normalize_head_weights: bool = False
    state_bias: bool = True
    nonlinear: bool = False

    @nn.compact
    def __call__(
        self, agent_qs: jax.Array, state: jax.Array, obs: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        # agent_qs: (batch, n_agents), state: (batch, state_dim), obs: (batch, n_agents, obs_dim)
        if self.nonlinear:
            unit_feats = jnp.concatenate([obs, agent_qs[..., None]], axis=-1)
        else:
            unit_feats = obs

        head_weights = []
        attend_mag_regs = 0.0
        for _ in range(self.n_head):
            # Query from global state: (batch, embed_dim)
            q = nn.Dense(self.hypernet_embed, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(state)
            q = nn.relu(q)
            q = nn.Dense(self.embed_dim, use_bias=False, kernel_init=orthogonal(np.sqrt(2)))(q)

            # Key from per-agent features: (batch, n_agents, embed_dim)
            k = nn.Dense(self.embed_dim, use_bias=False, kernel_init=orthogonal(np.sqrt(2)))(unit_feats)

            # Attention logits: (batch, n_agents)
            logits = jnp.einsum("be,bne->bn", q, k) / np.sqrt(self.embed_dim)
            weights = jax.nn.softmax(logits, axis=-1)
            head_weights.append(weights)
            attend_mag_regs = attend_mag_regs + self.attend_reg_coef * jnp.mean(jnp.square(logits))

        head_attend = jnp.stack(head_weights, axis=1)  # (batch, n_head, n_agents)

        if self.weighted_head:
            w_head = nn.Dense(self.hypernet_embed, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(state)
            w_head = nn.relu(w_head)
            w_head = jnp.abs(nn.Dense(self.n_head, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(w_head))
            # FIX (runaway Q_tot): the raw |Dense| head weights are unbounded, so
            # w_final = sum_heads(head_attend * w_head) can grow without limit and the
            # bootstrap feeds ever-larger targets back into itself (td_loss diverges).
            # When normalize_head_weights is on, softmax the abs weights across the
            # head axis so each attention head contributes a magnitude in [0,1].
            if self.normalize_head_weights:
                w_head = jax.nn.softmax(w_head, axis=-1)
            head_attend = head_attend * w_head[:, :, None]

        w_final = jnp.sum(head_attend, axis=1) + 1e-10  # (batch, n_agents)

        v = nn.Dense(self.embed_dim, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(state)
        v = nn.relu(v)
        v = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(v).squeeze(-1)
        if not self.state_bias:
            v = jnp.zeros_like(v)

        return w_final, v, attend_mag_regs


class DMAQSIWeight(nn.Module):
    """State- and joint-action-dependent advantage weights lambda_i(s, u)."""

    n_agents: int
    adv_hypernet_embed: int = 64
    num_kernel: int = 4

    @nn.compact
    def __call__(self, state: jax.Array, actions_onehot_flat: jax.Array) -> jax.Array:
        sa = jnp.concatenate([state, actions_onehot_flat], axis=-1)
        weights_list = []
        for _ in range(self.num_kernel):
            key = nn.Dense(self.adv_hypernet_embed, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(state)
            key = nn.relu(key)
            key = jnp.abs(nn.Dense(1, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(key)) + 1e-10

            ag = nn.Dense(self.adv_hypernet_embed, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(state)
            ag = nn.relu(ag)
            ag = jax.nn.sigmoid(nn.Dense(self.n_agents, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(ag))

            act = nn.Dense(self.adv_hypernet_embed, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(sa)
            act = nn.relu(act)
            act = jax.nn.sigmoid(nn.Dense(self.n_agents, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(act))

            weights_list.append(key * ag * act)

        return jnp.sum(jnp.stack(weights_list, axis=1), axis=1)  # (batch, n_agents)


class DMAQQattenMixer(nn.Module):
    """QPLEX Duplex Dueling Mixing Network."""

    n_agents: int
    action_dim: int
    embed_dim: int = 32
    hypernet_embed: int = 64
    adv_hypernet_embed: int = 64
    n_head: int = 4
    num_kernel: int = 4
    attend_reg_coef: float = 0.001
    weighted_head: bool = True
    normalize_head_weights: bool = False
    state_bias: bool = True
    nonlinear: bool = False
    is_minus_one: bool = True
    q_tot_clip: float | None = None

    @nn.compact
    def __call__(
        self,
        agent_qs: jax.Array,
        max_q_i: jax.Array,
        state: jax.Array,
        obs: jax.Array,
        actions_onehot: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        w_final, v, attend_mag_regs = QattenWeight(
            n_agents=self.n_agents,
            embed_dim=self.embed_dim,
            hypernet_embed=self.hypernet_embed,
            n_head=self.n_head,
            attend_reg_coef=self.attend_reg_coef,
            weighted_head=self.weighted_head,
            normalize_head_weights=self.normalize_head_weights,
            state_bias=self.state_bias,
            nonlinear=self.nonlinear,
        )(agent_qs, state, obs)

        v_per_agent = v[:, None] / self.n_agents
        trans_qs = w_final * agent_qs + v_per_agent
        trans_max_qs = w_final * max_q_i + v_per_agent

        v_tot = jnp.sum(trans_qs, axis=-1)

        adv_q = jax.lax.stop_gradient(trans_qs - trans_max_qs)
        actions_flat = actions_onehot.reshape(actions_onehot.shape[0], -1)
        adv_w = DMAQSIWeight(
            n_agents=self.n_agents,
            adv_hypernet_embed=self.adv_hypernet_embed,
            num_kernel=self.num_kernel,
        )(state, actions_flat)

        if self.is_minus_one:
            adv_tot = jnp.sum(adv_q * (adv_w - 1.0), axis=-1)
        else:
            adv_tot = jnp.sum(adv_q * adv_w, axis=-1)

        q_tot = v_tot + adv_tot
        # FIX (runaway Q_tot): when enabled, clamp the joint value before it feeds
        # the next bootstrap target, so Q_tot can't diverge unboundedly and push
        # td_loss into the hundreds (observed). Clipping the *estimate* (not just
        # the grad norm, which is already clipped) bounds the self-amplifying loop.
        if self.q_tot_clip is not None:
            q_tot = jnp.clip(q_tot, -self.q_tot_clip, self.q_tot_clip)
        return q_tot, attend_mag_regs


class QPLEXModel(nn.Module):
    action_dim: int
    n_agents: int
    config: dict

    def setup(self):
        self.agent_net = AgentQNet(
            action_dim=self.action_dim,
            hidden_dim=self.config["HIDDEN_DIM"],
        )
        self.mixer = DMAQQattenMixer(
            n_agents=self.n_agents,
            action_dim=self.action_dim,
            embed_dim=self.config["MIXING_EMBED_DIM"],
            hypernet_embed=self.config["HYPERNET_EMBED"],
            adv_hypernet_embed=self.config["ADV_HYPERNET_EMBED"],
            n_head=self.config["N_HEAD"],
            num_kernel=self.config["NUM_KERNEL"],
            attend_reg_coef=self.config["ATTEND_REG_COEF"],
            weighted_head=self.config.get("WEIGHTED_HEAD", True),
            normalize_head_weights=self.config.get("NORMALIZE_HEAD_WEIGHTS", False),
            state_bias=self.config.get("STATE_BIAS", True),
            nonlinear=self.config.get("NONLINEAR", False),
            is_minus_one=self.config.get("IS_MINUS_ONE", True),
            q_tot_clip=self.config.get("Q_TOT_CLIP", None),
        )

    def agent_qs(
        self, hidden: jax.Array, obs: jax.Array, dones: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        # obs: (..., n_agents, obs_dim)   -> returns (hidden, q_vals)
        hidden, q_vals = self.agent_net(hidden, obs, dones)
        return hidden, q_vals

    def mix(
        self,
        chosen_qs: jax.Array,
        max_qs: jax.Array,
        state: jax.Array,
        obs: jax.Array,
        actions_onehot: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        return self.mixer(chosen_qs, max_qs, state, obs, actions_onehot)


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
        # FIX (init): the old code built AgentQNet/DMAQQattenMixer inside
        # QPLEXModel.setup(), then called model.agent_net.init / model.mixer.apply
        # from OUTSIDE init/apply. setup()-created submodules are lazy -- they do
        # not exist until the parent's init/apply runs -- so those calls raise
        # `QPLEXModel has no attribute agent_net`. Build each net as a standalone
        # @nn.compact module instead (same as the working SABLE/BiCNet/DICG
        # baselines) so .init/.apply work directly, keeping the params split
        # {"agent": ..., "mixer": ...} intact.
        agent_net = AgentQNet(
            action_dim=action_dim,
            hidden_dim=int(config["HIDDEN_DIM"]),
        )
        mixer = DMAQQattenMixer(
            n_agents=num_agents,
            action_dim=action_dim,
            embed_dim=config["MIXING_EMBED_DIM"],
            hypernet_embed=config["HYPERNET_EMBED"],
            adv_hypernet_embed=config["ADV_HYPERNET_EMBED"],
            n_head=config["N_HEAD"],
            num_kernel=config["NUM_KERNEL"],
            attend_reg_coef=config["ATTEND_REG_COEF"],
            weighted_head=config.get("WEIGHTED_HEAD", True),
            normalize_head_weights=config.get("NORMALIZE_HEAD_WEIGHTS", False),
            state_bias=config.get("STATE_BIAS", True),
            nonlinear=config.get("NONLINEAR", False),
            is_minus_one=config.get("IS_MINUS_ONE", True),
            q_tot_clip=config.get("Q_TOT_CLIP", None),
        )

        # Recurrence is required for SMAX partial observability. Hidden state is
        # (num_agents, batch, HIDDEN_DIM); the GRU is scanned over the time axis
        # (trajectory buffer) so temporal continuity is preserved.
        hidden_dim = int(config["HIDDEN_DIM"])

        rng, rng_a, rng_m = jax.random.split(rng, 3)
        # Init the shared-weights recurrent agent net (agent-major layout).
        # Shape reference: hidden (n_agent, batch, hid), obs (n_agent, time, batch, aug),
        # dones (n_agent, time, batch).
        aug_dim = obs_dim + (num_agents if config.get("ADD_AGENT_ID", True) else 0)
        init_h = ScannedRNN.initialize_carry(hidden_dim, num_agents, 1)  # (n_agent, batch, hid)
        init_obs_a = jnp.zeros((num_agents, 1, 1, aug_dim))
        init_done_a = jnp.zeros((num_agents, 1, 1), dtype=jnp.float32)
        agent_params = agent_net.init(
            rng_a,
            init_h,
            init_obs_a,
            init_done_a,
        )

        # Mixer init. The mixer is vmap'd over the time axis, so each call receives a
        # single (batch, n_agent, ...) slice; init with a batch of 1.
        init_m_obs = jnp.zeros((1, num_agents, aug_dim))
        init_m_ch = jnp.zeros((1, num_agents))
        init_m_max = jnp.zeros((1, num_agents))
        init_m_st = jnp.zeros((1, state_dim))
        init_m_oh = jnp.zeros((1, num_agents, action_dim))
        mixer_params = mixer.init(
            rng_m, init_m_ch, init_m_max, init_m_st, init_m_obs, init_m_oh
        )
        params = {"agent": agent_params, "mixer": mixer_params}

        tx = optax.chain(
            optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
            optax.adam(learning_rate=config["LR"], eps=1e-5),
        )
        train_state = CustomTrainState.create(
            apply_fn=None, params=params, target_params=params, tx=tx
        )

        # Replay buffer: Flashbax trajectory buffer stores time-ordered sequences
        # (needed for the RNN). Layout: data leaves are (batch, time, ...), where
        # batch = NUM_ENVS and time = NUM_STEPS.
        dummy_trans = Transition(
            obs=jnp.zeros((num_agents, obs_dim)),
            state=jnp.zeros((state_dim,)),
            actions=jnp.zeros((num_agents,), dtype=jnp.int32),
            avail_actions=jnp.ones((num_agents, action_dim)),
            reward=jnp.zeros((), dtype=jnp.float32),
            done=jnp.zeros((), dtype=jnp.float32),
            next_obs=jnp.zeros((num_agents, obs_dim)),
            next_state=jnp.zeros((state_dim,)),
            next_avail=jnp.ones((num_agents, action_dim)),
        )
        buffer = fbx.make_trajectory_buffer(
            max_length_time_axis=int(config["BUFFER_SIZE"]) // int(config["NUM_ENVS"]),
            min_length_time_axis=int(config["BUFFER_BATCH_SIZE"]),
            sample_batch_size=int(config["BUFFER_BATCH_SIZE"]),
            add_batch_size=int(config["NUM_ENVS"]),
            sample_sequence_length=1,
            period=1,
        )
        buffer_state = buffer.init(jax.tree.map(
            lambda x: jnp.zeros((config["NUM_STEPS"], *x.shape), x.dtype), dummy_trans))

        rng, rng_reset = jax.random.split(rng)
        reset_rngs = jax.random.split(rng_reset, config["NUM_ENVS"])
        obs_dict, env_state = jax.vmap(env.reset)(reset_rngs)
        last_obs = dict_to_agent_array(obs_dict, env.agents)  # (n_env, n_agent, obs_dim)
        last_state = obs_dict["world_state"]
        last_done = jnp.zeros(config["NUM_ENVS"], dtype=jnp.float32)
        # (n_agent, n_env, HIDDEN_DIM)
        last_hidden = ScannedRNN.initialize_carry(hidden_dim, num_agents, config["NUM_ENVS"])

        def _log_update(metrics, update_index):
            log_metrics(
                {key: float(value) for key, value in metrics.items()},
                step=int(update_index)
                * int(config["NUM_STEPS"])
                * int(config["NUM_ENVS"]),
            )

        def _agent_qs_greedy(hidden, params, obs, done):
            """Per-step agent Q for action selection over all envs.

            ``obs``: (n_env, n_agent, raw_dim); ``done``: (n_env,). Returns
            (new_hidden, q_vals) with vmap over the agent axis, where q_vals is
            (n_agent, n_env, n_actions). ``hidden`` is the carried recurrent state
            (n_agent, n_env, HIDDEN_DIM).
            """
            obs_aug = add_agent_id(obs, num_agents)
            # rearrange to agent-major for the shared-weights agent network, with a
            # leading time axis (length 1) so ScannedRNN scans over time (axis 0).
            obs_a = jnp.moveaxis(obs_aug, 1, 0)[:, None, :, :]   # (n_agent, 1, n_env, aug_dim)
            done_a = jnp.broadcast_to(
                done[None, None, :], (num_agents, 1, done.shape[0])
            )  # (n_agent, 1, n_env)
            new_hidden, q_vals = jax.vmap(
                agent_net.apply, in_axes=(None, 0, 0, 0)
            )(params["agent"], hidden, obs_a, done_a)
            # new_hidden: (n_agent, n_env, hid); q_vals: (n_agent, 1, n_env, n_act)
            q_vals = q_vals[:, 0, :, :]
            return new_hidden, q_vals

        def _update_step(runner_state, update_idx):
            (
                train_state,
                buffer_state,
                env_state,
                last_obs,
                last_state,
                last_done,
                last_hidden,
                rng,
                test_state,
            ) = runner_state
            eps = eps_scheduler(train_state.n_updates)

            # --- COLLECT ROLLOUT (epsilon-greedy, recurrent) ---
            def _env_step(carry, _):
                env_state, last_obs, last_state, last_done, last_hidden, rng = carry
                rng, rng_eps, rng_rand, rng_step = jax.random.split(rng, 4)

                avail_dict = jax.vmap(env.get_avail_actions)(env_state.env_state)
                avail_actions = dict_to_agent_array(avail_dict, env.agents).astype(jnp.float32)

                new_hidden, q_vals = _agent_qs_greedy(last_hidden, train_state.params, last_obs, last_done)
                q_vals = jnp.moveaxis(q_vals, 0, 1)          # (n_env, n_agent, n_act)
                greedy_act = jnp.where(avail_actions > 0.5, q_vals, -1e10)
                greedy_act = jnp.argmax(greedy_act, axis=-1)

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
                global_done = dones_dict["__all__"].astype(jnp.float32)

                next_avail_dict = jax.vmap(env.get_avail_actions)(env_state.env_state)
                next_avail = dict_to_agent_array(next_avail_dict, env.agents).astype(jnp.float32)

                # Store the RNN reset signal in the buffer: the done that was in
                # effect when computing Q for ``obs`` (i.e. the *prior* step's done,
                # ``last_done``). This is the same convention as ``qmix_rnn`` (guideline
                # #3): the GRU resets on this flag, and the sequence is >1 long so a
                # one-step bootstrap can shift by one. ``global_done`` (this step's
                # terminal) is carried into the next scan iteration as its reset.
                trans = Transition(
                    obs=last_obs,
                    state=last_state,
                    actions=actions,
                    avail_actions=avail_actions,
                    reward=team_reward,
                    done=last_done,
                    next_obs=next_obs,
                    next_state=next_state,
                    next_avail=next_avail,
                )
                return (
                    env_state,
                    next_obs,
                    next_state,
                    global_done,
                    new_hidden,
                    rng,
                ), (trans, infos)

            carry = (env_state, last_obs, last_state, last_done, last_hidden, rng)
            carry, (traj_trans, infos) = jax.lax.scan(_env_step, carry, None, config["NUM_STEPS"])
            env_state, last_obs, last_state, last_done, last_hidden, rng = carry

            # trajectory buffer: add as (add_batch_size=NUM_ENVS, 1 (dummy seq), time, ...)
            # so sampling (sample_sequence_length=1) yields (batch, 1, time, ...) and
            # ``_learn`` can drop the dummy seq dim via ``x[:, 0]`` (qmix_rnn convention).
            buf_trans = jax.tree.map(
                lambda x: jnp.swapaxes(x, 0, 1)[:, None], traj_trans
            )
            buffer_state = buffer.add(buffer_state, buf_trans)

            # --- QPLEX LEARNING STEP (recurrent, one-step bootstrap like qmix_rnn) ---
            def _learn(train_state, rng_learn):
                batch = buffer.sample(buffer_state, rng_learn).experience
                # batch leaves: (sample_batch, time, ...) -> drop scatter dim and put
                # time first (qmix_rnn convention), so time==axis 0.
                batch = jax.tree.map(lambda x: jnp.swapaxes(x[:, 0], 0, 1), batch)
                return _learn_parts(train_state, batch)

            def _learn_parts(train_state, batch):
                # batch: (time, batch_size, ...), time == axis 0 (qmix_rnn convention).
                timesteps = batch.obs.shape[0]
                n_batch = batch.obs.shape[1]
                init_hs = ScannedRNN.initialize_carry(hidden_dim, num_agents, n_batch)

                # Stored obs/dones, agent-major. Both online and target nets are
                # unrolled over the SAME stored sequence so episode resets (via
                # ``dones`` inside the GRU) are applied identically (guideline #3).
                _obs = agent_major_obs(batch.obs, num_agents)     # (n_agent, time, batch, aug)
                _actions = jnp.moveaxis(batch.actions, 2, 0)      # (n_agent, time, batch)
                _avail = jnp.moveaxis(batch.avail_actions, 2, 0)  # (n_agent, time, batch, n_act)
                _dones = jnp.broadcast_to(batch.done[None, :, :], (num_agents, timesteps, n_batch))

                # mixer obs: (time, batch, n_agent, aug_dim) -- agent axis kept inner
                obs_for_mix = add_agent_id(batch.obs, num_agents)

                # target net Q over the stored sequence (used for bootstrapping).
                _, q_next_target = jax.vmap(agent_net.apply, in_axes=(None, 0, 0, 0))(
                    train_state.target_params["agent"], init_hs, _obs, _dones
                )  # (n_agent, time, batch, n_act)

                # target agent Q function used under both live (double-Q argmax) and
                # target (plain) action selection.
                def _qs(params_):
                    _, q = jax.vmap(agent_net.apply, in_axes=(None, 0, 0, 0))(
                        params_["agent"], init_hs, _obs, _dones
                    )
                    return q

                q_online = _qs(train_state.params)

                def _masked_argmax(q):
                    return jnp.argmax(jnp.where(_avail > 0.5, q, -1e10), axis=-1)

                next_act = (
                    _masked_argmax(q_online) if config.get("DOUBLE_Q", True)
                    else _masked_argmax(q_next_target)
                )
                q_next = jnp.take_along_axis(
                    q_next_target, next_act[..., None], axis=-1
                ).squeeze(-1)  # (n_agent, time, batch)

                # Mixer for the live Q_tot and target Q_tot (agent axis inner).
                q_next_t = jnp.moveaxis(q_next, 0, -1)      # (time, batch, n_agent)
                chosen_oh = jax.nn.one_hot(batch.actions, action_dim)  # (time, batch, n_agent, act)
                next_act_oh = jnp.moveaxis(
                    jax.nn.one_hot(next_act, action_dim), 0, 2
                )  # (time, batch, n_agent, act)

                # Target Q_tot at the next state, under the argmax actions. For the
                # RNN hidden memory to align with bootstrap t->t+1 we mix the target
                # net's q_next over the *stored* sequence shifted by one.
                q_max_t = jnp.moveaxis(jnp.max(jnp.where(_avail > 0.5, q_next_target, -1e10), axis=-1), 0, -1)
                q_tot_next, _ = jax.vmap(
                    mixer.apply, in_axes=(None, 0, 0, 0, 0, 0)
                )(train_state.target_params["mixer"], q_next_t, q_max_t,
                  batch.state, obs_for_mix, next_act_oh)

                # one-step bootstrap: target[t] = r[t] + gamma*(1-done[t]) * Q_tot[t+1].
                # ``dones`` stored are the *previous-step* dones used to reset the GRU,
                # so they correctly mask the t -> t+1 bootstrapping (guideline #3).
                targets = jax.lax.stop_gradient(
                    batch.reward[:-1]
                    + config["GAMMA"] * (1.0 - batch.done[1:]) * q_tot_next[1:]
                )

                def _loss_fn(params_):
                    q_q = _qs(params_)
                    q_qc = jnp.take_along_axis(q_q, _actions[..., None], axis=-1).squeeze(-1)
                    q_qm = jnp.max(jnp.where(_avail > 0.5, q_q, -1e10), axis=-1)
                    qq_t = jnp.moveaxis(q_qc, 0, -1)   # (time, batch, n_agent)
                    qm_t = jnp.moveaxis(q_qm, 0, -1)
                    q_tot_l, reg_l = jax.vmap(
                        mixer.apply, in_axes=(None, 0, 0, 0, 0, 0)
                    )(params_["mixer"], qq_t, qm_t, batch.state, obs_for_mix, chosen_oh)
                    td_loss = jnp.mean(jnp.square(q_tot_l[:-1] - targets))
                    reg_l = jnp.mean(reg_l)
                    return td_loss + reg_l, (td_loss, reg_l)

                (loss, (td_l, reg_l)), grads = jax.value_and_grad(_loss_fn, has_aux=True)(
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
                return train_state, (loss, td_l, reg_l)

            rng, rng_learn = jax.random.split(rng)
            train_state, (loss, td_l, reg_l) = jax.lax.cond(
                buffer.can_sample(buffer_state),
                lambda: _learn(train_state, rng_learn),
                lambda: (train_state, (jnp.zeros(()), jnp.zeros(()), jnp.zeros(()))),
            )

            # --- METRICS ---
            done_ep = infos["returned_episode"].astype(jnp.float32)
            n_done = jnp.maximum(done_ep.sum(), 1.0)
            metrics = {
                "loss": loss,
                "td_loss": td_l,
                "attend_reg": reg_l,
                "epsilon": eps,
                "returned_won_episode": (infos["returned_won_episode"] * done_ep).sum() / n_done,
                "returned_episode_returns": (infos["returned_episode_returns"] * done_ep).sum() / n_done,
                "returned_episode_lengths": (infos["returned_episode_lengths"] * done_ep).sum() / n_done,
                "returned_episode": done_ep.sum() / num_agents,
            }

            # Periodic greedy evaluation (epsilon = 0) during training, recurrent.
            eval_interval = max(
                1, int(config.get("TEST_INTERVAL", 0.05) * config["NUM_UPDATES"])
            )

            def _run_eval(rng_eval):
                def _greedy_step(cur_hidden, obs, avail, done):
                    obs_aug = add_agent_id(obs, num_agents)
                    # obs/avail: (n_env, n_agent, dim); done: (n_env,)
                    # agent-major with leading time axis (length 1): (n_agent, 1, n_env, dim)
                    obs_a = jnp.moveaxis(obs_aug, 1, 0)[:, None, :, :]
                    done_a = jnp.broadcast_to(
                        done[None, None, :], (num_agents, 1, obs.shape[0])
                    )
                    new_hidden, q_vals = jax.vmap(
                        agent_net.apply, in_axes=(None, 0, 0, 0)
                    )(train_state.params["agent"], cur_hidden, obs_a, done_a)
                    q_vals = q_vals[:, 0, :, :]                # (n_agent, n_env, n_act)
                    q_vals = jnp.moveaxis(q_vals, 0, 1)       # (n_env, n_agent, n_act)
                    masked = jnp.where(avail > 0.5, q_vals, -1e10)
                    act = jnp.argmax(masked, axis=-1)
                    return new_hidden, act

                return greedy_eval_rollout_stateful(
                    env=env,
                    agents=env.agents,
                    num_agents=num_agents,
                    rng=rng_eval,
                    n_env=int(config.get("TEST_NUM_ENVS", 128)),
                    n_steps=int(config.get("TEST_NUM_STEPS", 128)),
                    init_state=ScannedRNN.initialize_carry(
                        hidden_dim, num_agents, int(config.get("TEST_NUM_ENVS", 128))
                    ),
                    greedy_step=_greedy_step,
                    dict_to_agent_array=dict_to_agent_array,
                )

            rng, rng_eval = jax.random.split(rng)
            # run eval across n_test_seeds, collecting per-seed arrays
            def _run_eval_multiseed(rng_m):
                rngs = jax.random.split(rng_m, int(config.get("TEST_NUM_SEEDS", 5)))
                def _one(_, seed_rng):
                    return None, _run_eval(seed_rng)
                _, per_seed = jax.lax.scan(_one, None, rngs)
                return per_seed

            new_test_state = jax.lax.cond(
                (update_idx + 1) % eval_interval == 0,
                lambda: _run_eval_multiseed(rng_eval),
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
                last_hidden,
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
            last_hidden,
            rng,
            test_template,
        )
        runner_state, metrics = jax.lax.scan(
            _update_step, runner_state, jnp.arange(config["NUM_UPDATES"])
        )
        return {"metrics": metrics, "params": runner_state[0].params}

    return train


@hydra.main(version_base=None, config_path="config", config_name="qplex_smax")
def main(config):
    config = OmegaConf.to_container(config)

    wandb.init(
        entity=config.get("ENTITY", None),
        project=config["WANDB_PROJECT"],
        tags=["QPLEX", "SMAX", config["MAP_NAME"]],
        config=config,
        mode=config["WANDB_MODE"],
    )

    rng = jax.random.PRNGKey(config.get("SEED", 42))
    out = jax.jit(make_train(config))(rng)
    final = out["metrics"]
    print(
        f"QPLEX on {config['MAP_NAME']} | "
        f"test win rate: {float(final['test_returned_won_episode/mean'][-1]):.3f} ± "
        f"{float(final['test_returned_won_episode/std'][-1]):.3f} | "
        f"test return: {float(final['test_returned_episode_returns/mean'][-1]):.3f} ± "
        f"{float(final['test_returned_episode_returns/std'][-1]):.3f}"
    )
    wandb.finish()


if __name__ == "__main__":
    main()