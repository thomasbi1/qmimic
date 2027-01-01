"""HE-FastSAC, the learner: soft actor-critic for massively parallel simulation that trains several objectives at once.

The environments are split into groups, each with its own target entropy and discount. One actor and one critic serve
all groups and take the group as an input. Every sampled transition is relabeled to a random group, so each group
learns from the experience of all. Everything here is a pure function of an ``AgentState``.

The actor's gradient comes from the forward pass that gives the critic its targets: the actor's loss is taken in the
next states, with the actions sampled there and their values from the target critic."""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ..config import (
    ALPHA_INIT,
    ALPHA_WEIGHT_DECAY,
    LR_DECAY_ITERATIONS,
    MAX_GRAD_NORM,
    N_STEP,
    POLICY_DELAY,
    V_MAX,
    Config,
)
from ..envs.tracking import Box
from . import networks as nets
from .normalizers import (
    ObsNorm,
    RewardNorm,
    normalize,
    obs_norm_init,
    obs_norm_update,
    reward_norm_init,
    reward_norm_update,
    reward_scale,
)
from .optimizers import adamw_init, adamw_step, clip_by_global_norm, muon_init, muon_step
from .symmetry import ALIGNMENT, Halves, NetworkInput, ordinary_actor

TRAIN_DTYPE = jnp.bfloat16  # of matrix products and hidden activations
STATISTICS_STRIDE = 8  # every 8th sample updates the observation statistics


class AgentState(NamedTuple):
    iteration: jax.Array
    actor: dict
    critic: dict
    target_critic: dict
    log_alpha: jax.Array  # [groups] entropy temperatures
    actor_opt: dict
    critic_opt: dict
    alpha_opt: dict
    obs_norm: ObsNorm
    critic_obs_norm: ObsNorm
    reward_norm: RewardNorm
    noise: dict  # exploration noise
    actor_ema: dict  # averages over the actor updates: the policy that is saved and deployed
    obs_norm_ema: ObsNorm


class Batch(NamedTuple):
    critic_obs: jax.Array
    action: jax.Array
    rewards: jax.Array  # [B, N_STEP]
    length: jax.Array  # steps the return covers
    done: jax.Array
    truncated: jax.Array  # the value of the next observation continues the return although the episode is done
    next_obs: jax.Array
    next_critic_obs: jax.Array
    motion_end: jax.Array  # ... because the motion ended


class HEFastSAC:
    def __init__(self, cfg: Config, obs_dim: int, critic_obs_dim: int, action_space: Box, mirror: dict):
        """``mirror``: the mirror images of observations and actions (envs/mirror.py)."""
        self.cfg, self.obs_dim, self.critic_obs_dim = cfg, obs_dim, critic_obs_dim
        self.num_actions = len(action_space.high)
        # The tanh policy fills the action space, which is symmetric around zero.
        assert np.array_equal(action_space.low, -action_space.high)
        self.action_bound = jnp.asarray(action_space.high)
        # Log-probabilities refer to actions in units of noise_scale, and so do the target entropies.
        self.log_unit = jnp.log(self.action_bound / cfg.noise_scale).sum()

        self.atoms = nets.atoms()
        self.num_groups = len(cfg.groups)
        self.group_of_env = jnp.arange(cfg.num_envs) % self.num_groups
        self.group_rows = jnp.asarray(nets.group_rows(cfg.groups))
        self._make_inputs(mirror)
        self.target_entropy = -self.num_actions * jnp.asarray([ratio for ratio, _ in cfg.groups], jnp.float32)
        self.gammas = jnp.asarray(cfg.gammas, jnp.float32)
        self.gamma_of_group = jnp.arange(self.num_groups) % len(cfg.gammas)

    def _make_inputs(self, mirror: dict):
        """The networks' inputs and outputs, in even and odd coordinates (symmetry.py)."""
        actions = Halves(self.num_actions, mirror["action"])
        log_stds = Halves(self.num_actions, (mirror["action"][0], np.ones(self.num_actions)))
        self.action_dim = -(-actions.dim // ALIGNMENT) * ALIGNMENT
        self.action_bases = actions.basis(self.action_dim), log_stds.basis(self.action_dim)
        group_dim = self.group_rows.shape[1]
        self.actor_input = NetworkInput(self.obs_dim, group_dim, mirror["actor"])
        self.critic_input = NetworkInput(self.critic_obs_dim, group_dim + self.action_dim, mirror["critic"])

    def init(self, key) -> AgentState:
        k_actor, k_critic = jax.random.split(key)
        cfg, group_dim = self.cfg, self.group_rows.shape[1]
        actor_dim = self.actor_input.size + group_dim
        actor = nets.actor_init(k_actor, actor_dim, self.action_dim, cfg.actor_width, cfg.hidden_layers)
        critic_dim = self.critic_input.size + group_dim + self.action_dim
        critic = nets.critic_init(k_critic, critic_dim, cfg.critic_width, cfg.hidden_layers)
        log_alpha = jnp.full(self.num_groups, math.log(ALPHA_INIT), jnp.float32)
        return AgentState(
            iteration=jnp.zeros((), jnp.int32),
            actor=actor,
            critic=critic,
            target_critic=jax.tree.map(jnp.copy, critic),
            log_alpha=log_alpha,
            actor_opt=muon_init(actor),
            alpha_opt=adamw_init(log_alpha),
            critic_opt=muon_init(critic),
            obs_norm=obs_norm_init(self.obs_dim),
            critic_obs_norm=obs_norm_init(self.critic_obs_dim),
            reward_norm=reward_norm_init(self.cfg.num_envs, len(self.gammas)),
            noise=nets.noise_init(self.cfg.num_envs, self.num_actions),
            actor_ema=jax.tree.map(jnp.copy, actor),
            obs_norm_ema=obs_norm_init(self.obs_dim),
        )

    # ---------------------------------------------------------------- acting
    def explore(self, state: AgentState, obs, key):
        """Actions of all environments, each following its own group's policy. Returns (state, actions)."""
        x = self.actor_input(state.obs_norm, obs, self.group_rows[self.group_of_env], TRAIN_DTYPE)
        mean, log_std = nets.actor_apply(state.actor, x, self.action_bases, TRAIN_DTYPE)
        noise = nets.noise_step(state.noise, key)
        return state._replace(noise=noise), jnp.tanh(mean + jnp.exp(log_std) * noise["noise"]) * self.action_bound

    def observe_rewards(self, state: AgentState, reward, terminated) -> AgentState:
        return state._replace(reward_norm=reward_norm_update(state.reward_norm, self.gammas, reward, terminated))

    def deployed_policy(self, state: AgentState) -> dict:
        """Everything ``policy_action`` needs: the averaged policy as an ordinary network, conditioned on the deployed
        group."""
        mean, std = self.actor_input.halves.scale(state.obs_norm_ema)
        return {
            "actor": ordinary_actor(state.actor_ema, self.actor_input, *self.action_bases),
            "obs_mean": mean,
            "obs_std": std,
            "group_row": self.group_rows[self.cfg.deploy_group],
            "action_bound": self.action_bound,
        }

    # ---------------------------------------------------------------- learning
    def update(self, state: AgentState, samples, batch_of, key) -> tuple[AgentState, dict]:
        """The gradient updates of one iteration, on ``updates_per_iteration`` minibatches. ``batch_of`` makes a Batch
        of a part of the ``samples``, a tree of arrays whose first axis is in random order."""
        cfg, num_updates = self.cfg, self.cfg.updates_per_iteration
        k_group, k_updates = jax.random.split(key)
        state = state._replace(iteration=state.iteration + 1)
        state = self._observe(state, batch_of(jax.tree.map(lambda x: x[::STATISTICS_STRIDE], samples)))

        groups = jax.random.randint(k_group, (num_updates, cfg.batch_size), 0, self.num_groups)
        scale = reward_scale(state.reward_norm, V_MAX)[self.gamma_of_group]
        progress = jnp.clip(state.iteration / LR_DECAY_ITERATIONS, 0.0, 1.0)
        lr_factor = 1.0 + 0.5 * (1.0 - jnp.cos(jnp.pi * progress)) * (cfg.final_lr_factor - 1.0)

        def updates(state, inputs):
            """POLICY_DELAY critic updates and one actor update."""
            critic_stats = []
            for i in range(POLICY_DELAY):
                part, group, key = jax.tree.map(lambda x: x[i], inputs)
                # The barrier puts the batch into memory once; XLA would otherwise look its values up for every use.
                batch = jax.lax.optimization_barrier(batch_of(part))
                # Only the last of these gradients is used, and XLA leaves the computation of the others out.
                (_, (evaluation, actor_stats)), actor_grads = policy_gradient(state.actor, state, batch, group, key)
                state, stats = self._update_critic(state, batch, group, evaluation, scale, lr_factor)
                critic_stats.append(stats)
            state, grad_norm = self._update_actor(state, actor_grads, lr_factor)
            stats = jax.tree.map(lambda *x: sum(x) / POLICY_DELAY, *critic_stats)
            return state, stats | actor_stats | {"actor_grad_norm": grad_norm}

        policy_gradient = jax.value_and_grad(self._policy_loss, has_aux=True)
        minibatches = jax.tree.map(lambda x: x.reshape((num_updates, cfg.batch_size) + x.shape[1:]), samples)
        inputs = (minibatches, groups, jax.random.split(k_updates, num_updates))
        inputs = jax.tree.map(lambda x: x.reshape((-1, POLICY_DELAY) + x.shape[1:]), inputs)
        state, stats = jax.lax.scan(updates, state, inputs)
        return state, {name: x.mean() for name, x in stats.items()} | {"alpha": jnp.exp(state.log_alpha).mean()}

    def _observe(self, state: AgentState, batch: Batch) -> AgentState:
        """Update the observation statistics."""
        critic_norm = obs_norm_update(state.critic_obs_norm, batch.critic_obs)
        return state._replace(
            obs_norm=obs_norm_update(state.obs_norm, batch.next_obs),
            critic_obs_norm=obs_norm_update(critic_norm, batch.next_critic_obs),
        )

    def _halves(self, action) -> tuple:
        """Actions [B, num_actions] as an input of the critic."""
        return tuple(action @ basis for basis in self.action_bases[0])

    def _policy_loss(self, actor: dict, state: AgentState, batch: Batch, group, key):
        """The actor's loss in the next states, and what the critic's targets need of the same evaluation: the
        log-probabilities of the actions and the logits of their values."""
        row = self.group_rows[group]
        x = self.actor_input(state.obs_norm, batch.next_obs, row, TRAIN_DTYPE)
        action, log_prob, log_std = nets.actor_sample(actor, x, self.action_bases, key, TRAIN_DTYPE)
        action, log_prob = action * self.action_bound, log_prob - self.log_unit  # in units of noise_scale
        x = self.critic_input(state.critic_obs_norm, batch.next_critic_obs, row, TRAIN_DTYPE)
        logits = nets.critic_apply(state.target_critic, x, self._halves(action), TRAIN_DTYPE)
        value = (jax.nn.softmax(logits, -1) * self.atoms).sum(-1).min(0)  # the lower of the two networks
        loss = (jnp.exp(state.log_alpha)[group] * log_prob - value).mean()
        stats = {"actor_loss": loss, "entropy": -log_prob.mean(), "action_std": jnp.exp(log_std).mean()}
        return loss, ((log_prob, logits), stats)

    def _update_critic(self, state: AgentState, batch: Batch, group, evaluation, scale, lr_factor):
        """One update of the critic, of the target critic and of the groups' entropy temperatures."""
        cfg, (log_prob, next_logits) = self.cfg, evaluation
        gamma = self.gammas[self.gamma_of_group[group]]
        reward = (batch.rewards * gamma[:, None] ** jnp.arange(N_STEP, dtype=jnp.float32)).sum(-1) / scale[group]
        discount = gamma**batch.length * (batch.truncated | ~batch.done).astype(jnp.float32)
        soft_reward = reward - discount * jnp.exp(state.log_alpha)[group] * log_prob
        # At the end of a motion, no value below 0 continues the return: that value is learned from targets that contain it,
        # and where a motion ends with a negative reward it would feed itself, until falling looks better.
        next_values = jax.nn.softmax(next_logits, -1)
        target = nets.project(next_values, soft_reward, discount, batch.motion_end)  # each network has its own
        x = self.critic_input(state.critic_obs_norm, batch.critic_obs, self.group_rows[group], TRAIN_DTYPE)
        action = self._halves(batch.action.astype(jnp.float32))

        def critic_loss(critic):
            logits = nets.critic_apply(critic, x, action, TRAIN_DTYPE)
            return -(target * jax.nn.log_softmax(logits, -1)).sum(-1).mean(1).sum()

        loss, grads = jax.value_and_grad(critic_loss)(state.critic)
        grads, grad_norm = clip_by_global_norm(grads, MAX_GRAD_NORM)
        lrs = cfg.muon_lr * lr_factor, cfg.critic_lr * lr_factor
        critic, critic_opt = muon_step(state.critic, grads, state.critic_opt, *lrs)
        target_critic = jax.tree.map(lambda t, c: (1 - cfg.tau) * t + cfg.tau * c, state.target_critic, critic)

        # Each group's temperature moves its policy's entropy towards the group's target.
        count = jnp.zeros(self.num_groups).at[group].add(1.0)
        mean_log_prob = jnp.zeros(self.num_groups).at[group].add(log_prob) / jnp.maximum(count, 1.0)
        alpha_grad = -jnp.exp(state.log_alpha) * (mean_log_prob + self.target_entropy) * (count > 0)
        log_alpha, alpha_opt = adamw_step(
            state.log_alpha, alpha_grad, state.alpha_opt, cfg.alpha_lr, ALPHA_WEIGHT_DECAY
        )

        state = state._replace(critic=critic, critic_opt=critic_opt, target_critic=target_critic)
        state = state._replace(log_alpha=log_alpha, alpha_opt=alpha_opt)
        return state, {
            "critic_loss": loss,
            "critic_grad_norm": grad_norm,
            "target_value": (target * self.atoms).sum(-1).mean(),
        }

    def _update_actor(self, state: AgentState, grads: dict, lr_factor):
        """One update of the actor and of the averaged policy. Returns (state, norm of the gradient)."""
        grads, grad_norm = clip_by_global_norm(grads, MAX_GRAD_NORM)
        cfg = self.cfg
        lrs = cfg.muon_lr * lr_factor, cfg.actor_lr * lr_factor
        actor, actor_opt = muon_step(state.actor, grads, state.actor_opt, *lrs)
        # This rate, which falls with the number of updates, keeps the window a constant share of the training.
        rate = jnp.minimum(1.0 / (cfg.policy_window * actor_opt["adamw"]["t"]), 1.0)
        average = (state.actor_ema, state.obs_norm_ema)
        average = jax.tree.map(lambda a, x: a + rate * (x - a), average, (actor, state.obs_norm))
        state = state._replace(actor=actor, actor_opt=actor_opt, actor_ema=average[0], obs_norm_ema=average[1])
        return state, grad_norm


def policy_action(policy: dict, obs):
    """The deployed policy (``HEFastSAC.deployed_policy``): its mean action for observations [B, obs_dim], in
    float32."""
    x = normalize(policy["obs_mean"], policy["obs_std"], obs)
    x = jnp.concatenate((x, jnp.broadcast_to(policy["group_row"], (len(x), len(policy["group_row"])))), -1)
    actor = jax.tree.map(lambda p: p[None] if p.ndim == 2 else p, policy["actor"])  # a single half
    per_joint = jnp.eye(len(policy["action_bound"]))[None]
    mean, _ = nets.actor_apply(actor, (x,), (per_joint, per_joint))
    return jnp.tanh(mean) * policy["action_bound"]
