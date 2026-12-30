"""Replay buffer for n-step returns that stores every observation once.

An actor observation holds 10 proprioceptive frames and 10 reference frames, nearly all of which it shares with its
neighbours in time. Each step therefore stores only the newest proprioceptive frame, the critic's features and the
index of the reference frame. The history is put together from the preceding steps when a batch is read, and the goal
is computed from the reference frame. The next observation of a transition is the one stored a step later, with two
exceptions whose newest frame and critic features are kept separately: the last observation of an episode that ended without
a fall, and the newest one.

``Replay`` holds the small fields on the GPU and draws the samples. The observation rows, about 90 % of the bytes, are in
host memory (``HostRows``). They are stored and read while the GPU is busy with the step that was just started. What is
stored and read therefore belongs to the step before, and a batch does not contain the environments' newest step yet.
"""

from __future__ import annotations

import concurrent.futures
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import warp as wp

from ..config import N_STEP
from ..envs.tracking import HISTORY_FRAMES, Observation

F16, F32, I32 = jnp.float16, jnp.float32, jnp.int32
MAX_TRUNCATIONS = (
    32  # per environment: so many of the latest episodes that ended without a fall keep their last observation
)


class Rows(NamedTuple):
    """The observation rows of one step of all environments, or those that a draw reads."""

    frames: jax.Array  # newest proprioceptive frames
    critic: jax.Array  # critic features and previous action


class Draw(NamedTuple):
    """B sampled transitions in random order, without their observation rows. Row -1 stands for the separate fields."""

    frame_rows: jax.Array  # [B, HISTORY_FRAMES] rows of the next observation's history; the learner needs no other
    critic_rows: jax.Array  # [B, 2] rows of the observation and of the next one
    frame: jax.Array  # [B] reference frame, of which the goal is a function
    next_frame: jax.Array
    separate_frame: jax.Array  # the newest frame and
    separate_critic: jax.Array  # the critic features of a next observation that is kept separately
    action: jax.Array
    rewards: jax.Array  # [B, N_STEP], zero after the end of the episode
    length: jax.Array  # [B] steps the return covers
    done: jax.Array
    truncated: jax.Array


def to_f16(x):
    limit = float(jnp.finfo(F16).max)
    return jnp.clip(x, -limit, limit).astype(F16)


class Replay:
    """The fields on the GPU as a pytree (``init``), with pure functions to add a step and to draw samples."""

    def __init__(self, cfg, num_actions: int):
        self.num_envs, self.num_actions = cfg.num_envs, num_actions
        self.steps = cfg.buffer_size // cfg.num_envs  # capacity per environment
        self.per_env = (
            cfg.batch_size * cfg.updates_per_iteration // cfg.num_envs
        )  # samples per environment and iteration
        self.recent_fraction, self.recent_window = cfg.recent_fraction, cfg.recent_window
        needed = cfg.recent_window + N_STEP + HISTORY_FRAMES
        if self.steps < needed or cfg.warmup_steps < N_STEP:
            raise ValueError(
                f"the buffer must hold at least {needed} steps per environment, and --warmup_steps be at least {N_STEP}"
            )

    def init(self, obs: Observation) -> dict:
        """An empty buffer for observations like ``obs``."""
        T, N, K = self.steps, self.num_envs, MAX_TRUNCATIONS
        frame_dim, critic_dim = obs.history.shape[1] // HISTORY_FRAMES, obs.critic.shape[1]
        return {
            "total": jnp.zeros((), I32),  # steps written so far; the next one goes to slot total % T
            "action": jnp.zeros((T, N, self.num_actions), F16),
            "reward": jnp.zeros((T, N)),
            "done": jnp.zeros((T, N), bool),
            "frame": jnp.zeros((T, N), I32),
            "age": jnp.zeros((T, N), jnp.int8),  # steps since the start of the episode, at most 127
            # Observations before the reset of truncated episodes: a ring per environment, and each slot's number, counted
            # without end, of which the ring holds the latest MAX_TRUNCATIONS.
            # Of their histories only the newest frame, since the others are rows of the buffer.
            "final": Observation(
                jnp.zeros((K, N, frame_dim), F16), jnp.zeros((K, N, critic_dim), F16), jnp.zeros((K, N), I32)
            ),
            "final_entry": jnp.full((T, N), -1, I32),
            "final_count": jnp.zeros(N, I32),
            # What follows the newest slot.
            "next": Observation(jnp.zeros((N, frame_dim), F16), jnp.zeros((N, critic_dim), F16), jnp.zeros(N, I32)),
            "next_age": jnp.zeros(N, I32),
        }

    def add(self, buffer: dict, obs: Observation, action, reward, done, truncated, next_obs: Observation):
        """Add one step of all environments. ``next_obs`` is what the step led to; where an episode was truncated,
        that is the observation before the reset. Returns (buffer, the step's observation rows)."""
        envs = jnp.arange(self.num_envs)
        slot = buffer["total"] % self.steps
        entry = buffer["final_count"] % MAX_TRUNCATIONS
        frame_dim = obs.history.shape[1] // HISTORY_FRAMES
        next_obs = Observation(to_f16(next_obs.history[:, -frame_dim:]), to_f16(next_obs.critic), next_obs.frame)

        def put(name, x):
            return jax.lax.dynamic_update_index_in_dim(buffer[name], x.astype(buffer[name].dtype), slot, 0)

        def put_final(ring, x):
            keep = truncated.reshape((-1,) + (1,) * (x.ndim - 1))
            return ring.at[entry, envs].set(jnp.where(keep, x, ring[entry, envs]))

        rows = Rows(to_f16(obs.history[:, -frame_dim:]), to_f16(obs.critic))
        return {
            "total": buffer["total"] + 1,
            "action": put("action", to_f16(action)),
            "reward": put("reward", reward),
            "done": put("done", done),
            "frame": put("frame", obs.frame),
            "age": put("age", jnp.minimum(buffer["next_age"], 127)),
            "final": jax.tree.map(put_final, buffer["final"], next_obs),
            "final_entry": put("final_entry", jnp.where(truncated, buffer["final_count"], -1)),
            "final_count": buffer["final_count"] + truncated,
            "next": next_obs,
            "next_age": jnp.where(done, 0, buffer["next_age"] + 1),
        }, rows

    def draw_starts(self, buffer: dict, key):
        """Slots [N, per_env] at which the samples start: a share of them are recent, the others uniform over the buffer."""
        T, total, shape = self.steps, buffer["total"], (self.num_envs, self.per_env)
        k_uniform, k_recent, k_back = jax.random.split(key, 3)
        full = total >= T
        # In a full buffer the oldest slots are left out, since their histories are partly overwritten.
        oldest = jnp.where(full, total % T + HISTORY_FRAMES - 1, 0)
        count = jnp.where(full, T - (HISTORY_FRAMES - 1), total - N_STEP + 1)
        u = jax.random.uniform(k_uniform, shape)
        starts = (oldest + jnp.minimum((u * count).astype(I32), count - 1)) % T
        recent = jnp.maximum(total - N_STEP - jax.random.randint(k_back, shape, 0, self.recent_window), 0) % T
        return jnp.where(jax.random.uniform(k_recent, shape) < self.recent_fraction, recent, starts)

    def draw(self, buffer: dict, key) -> Draw:
        """Sample ``per_env`` transitions of every environment, in random order: the learner's minibatches are parts of
        them."""
        k_starts, k_order = jax.random.split(key)
        starts = self.draw_starts(buffer, k_starts).reshape(-1)
        order = jax.random.permutation(k_order, len(starts))
        return self.transitions(buffer, starts[order], order // self.per_env)

    def transitions(self, buffer: dict, start, env) -> Draw:
        """The n-step transitions that start at the slots ``start`` [B] of the environments ``env`` [B]."""
        T, N = self.steps, self.num_envs
        newest = (buffer["total"] - 1) % T
        # The return stops at the end of the episode or at the newest step.
        window = (start[:, None] + jnp.arange(N_STEP)[None]) % T
        stop = buffer["done"][window, env[:, None]] | (window == newest)
        valid = jnp.cumprod(jnp.concatenate((jnp.ones_like(stop[:, :1]), ~stop[:, :-1]), 1).astype(F32), 1)
        length = valid.sum(1)
        last = jnp.take_along_axis(window, (length.astype(I32) - 1)[:, None], 1)[:, 0]
        after = (last + 1) % T
        done, is_newest = buffer["done"][last, env], last == newest

        # The next observation. After a truncation and after the newest step it is not in the slot ``after``.
        # (A truncation whose observation is no longer in the ring counts as a fall.)
        number = buffer["final_entry"][last, env]
        truncated = (number >= 0) & (buffer["final_count"][env] - number <= MAX_TRUNCATIONS)
        entry = number % MAX_TRUNCATIONS

        def pick(finals, newest_next):
            condition = truncated.reshape((-1,) + (1,) * (newest_next.ndim - 1))
            return jnp.where(condition, finals[entry, env], newest_next[env])

        kept = jax.tree.map(pick, buffer["final"], buffer["next"])
        # At the end of a motion a step leads back to its own observation (TrackingEnv.step), which is in the slot ``last``.
        held = truncated & (kept.frame == buffer["frame"][last, env])
        after = jnp.where(held, last, after)
        separate = (truncated | is_newest) & ~held
        age = jnp.where(is_newest, buffer["next_age"][env], buffer["age"][after, env])
        age = jnp.where(truncated, buffer["age"][last, env].astype(I32) + ~held, age)
        # The rows of its history, oldest first; before the episode's start its first frame repeats.
        back = jnp.minimum(jnp.arange(HISTORY_FRAMES - 1, -1, -1)[None], age[:, None])
        frame_rows = (after[:, None] - back) % T * N + env[:, None]
        return Draw(
            frame_rows=jnp.where(separate[:, None] & (back == 0), -1, frame_rows),
            critic_rows=jnp.stack((start * N + env, jnp.where(separate, -1, after * N + env)), 1),
            frame=buffer["frame"][start, env],
            next_frame=jnp.where(separate, kept.frame, buffer["frame"][after, env]),
            separate_frame=kept.history,
            separate_critic=kept.critic,
            action=buffer["action"][start, env],
            rewards=buffer["reward"][window, env[:, None]] * valid,
            length=length,
            done=done,
            truncated=truncated | (is_newest & ~done),
        )


def observations(draw: Draw, rows: Rows) -> tuple[Observation, Observation]:
    """The observations, without their histories, and the next observations of a draw, from the rows it reads."""
    frames = jnp.where(draw.frame_rows[..., None] < 0, draw.separate_frame[:, None], rows.frames)
    next_critic = jnp.where(draw.critic_rows[:, 1:] < 0, draw.separate_critic, rows.critic[:, 1])
    return (
        Observation(None, rows.critic[:, 0], draw.frame),
        Observation(frames.reshape(len(frames), -1), next_critic, draw.next_frame),
    )


def read_shapes(rows: Rows, draw: Draw) -> Rows:
    """What a store returns for ``draw``, given the ``rows`` of one step (shapes only)."""
    return Rows(
        jax.ShapeDtypeStruct(draw.frame_rows.shape + rows.frames.shape[1:], F16),
        jax.ShapeDtypeStruct(draw.critic_rows.shape + rows.critic.shape[1:], F16),
    )


class Slot:
    """Room for one batch, in host memory and on the GPU. The GPU arrays are overwritten with each new batch: if JAX
    allocated new ones instead, its other arrays would move as well. The host memory is page-locked, so that the GPU can read
    it by itself."""

    def __init__(self, shapes: Rows):
        wp.init()
        self.on_gpu = jax.block_until_ready(Rows(*(jnp.zeros(x.shape, x.dtype) for x in shapes)))
        self.targets = [wp.from_jax(x) for x in self.on_gpu]
        pinned = self.targets[0].device.is_cuda
        self.sources = [wp.zeros(x.shape, dtype=x.dtype, device="cpu", pinned=pinned) for x in self.targets]
        self.in_host = Rows(*(x.numpy() for x in self.sources))
        self.stream = wp.Stream(self.targets[0].device) if pinned else None

    def send(self) -> Rows:
        for target, source in zip(self.targets, self.sources):
            wp.copy(target, source, stream=self.stream)
        if self.stream:
            wp.synchronize_stream(self.stream)
        return self.on_gpu


class HostRows:
    """Observation rows in host memory. The training's own thread makes all copies from and to the GPU; the helper
    threads only move data within host memory."""

    def __init__(self, steps: int, rows: Rows, draw: Draw, threads: int):
        self.steps, self.step, self.threads = steps, 0, threads
        self.pool = concurrent.futures.ThreadPoolExecutor(threads)
        self.store = Rows(*(self._allocate((steps * x.shape[0], x.shape[1]), x.dtype) for x in rows))
        self.gigabytes = sum(x.nbytes for x in self.store) / 1e9
        # Two slots: the GPU trains on one while the next batch goes to the other.
        self.slots = [Slot(read_shapes(rows, draw)) for _ in range(2)]
        self.new = self.draw = None

    def _parallel(self, function, length: int):
        """function(part) for slices that cover range(length). NumPy releases Python's global lock in fill and take."""
        chunk = -(-length // self.threads)
        for future in [self.pool.submit(function, slice(i, i + chunk)) for i in range(0, length, chunk)]:
            future.result()

    def _allocate(self, shape, dtype) -> np.ndarray:
        """Memory that is really there: the system maps pages on their first write, which would slow down the training
        until the buffer has been filled once."""
        array = np.empty(shape, dtype)
        self._parallel(lambda part: array[part].fill(0), len(array))
        return array

    def write(self, rows: Rows):
        """Keep the newest step for the next call, and store the one before it, which the GPU has finished by now."""
        rows, self.new = self.new, rows
        if rows is not None:
            for store, x in zip(self.store, jax.device_get(rows)):
                store[self.step * len(x) : (self.step + 1) * len(x)] = x
            self.step = (self.step + 1) % self.steps

    def read(self, draw: Draw) -> tuple[Draw, Rows] | None:
        """Keep the draw for the next call, and read the one before it."""
        draw, self.draw = self.draw, draw
        if draw is None:
            return None
        slot = self.slots.pop(0)
        self.slots.append(slot)
        for store, rows, out in zip(self.store, jax.device_get((draw.frame_rows, draw.critic_rows)), slot.in_host):
            # mode "clip" writes to ``out`` directly; the default would go through a temporary copy.
            self._parallel(lambda part: np.take(store, rows[part], 0, out[part], mode="clip"), len(rows))
        return draw, slot.send()
