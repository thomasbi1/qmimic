"""The replay buffer against a plain list of all transitions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qmimic.agent.replay import HostRows, Replay, observations
from qmimic.config import N_STEP, Config
from qmimic.envs.tracking import HISTORY_FRAMES, Observation

N, FRAME, CRITIC, ACTIONS = 6, 3, 5, 2


def small_replay(steps=40, **changes):
    cfg = Config(num_envs=N, buffer_size=N * steps, batch_size=12, recent_window=16, warmup_steps=5, **changes)
    return Replay(cfg, ACTIONS)


def stream(steps, rng):
    """Transitions like the environment's: histories that shift by a frame, falls, episodes that end at the time limit and
    lead to their last observation, and those that end with the motion and lead back to the observation before."""

    def new(*shape):
        return rng.normal(size=shape).astype(np.float16)

    history, critic, frame = np.repeat(new(N, 1, FRAME), HISTORY_FRAMES, 1), new(N, CRITIC), rng.integers(0, 100, N)
    for _ in range(steps):
        kind = rng.choice(["goes on", "fall", "time limit", "motion ends"], N, p=[0.7, 0.1, 0.1, 0.1])
        now = Observation(history, critic, frame)
        final = Observation(np.concatenate((history[:, 1:], new(N, 1, FRAME)), 1), new(N, CRITIC), frame + 1)
        reset = Observation(np.repeat(new(N, 1, FRAME), HISTORY_FRAMES, 1), new(N, CRITIC), rng.integers(200, 300, N))

        def pick(mask, a, b):
            return Observation(*(np.where(mask.reshape((N,) + (1,) * (x.ndim - 1)), x, y) for x, y in zip(a, b)))

        after = pick(kind == "goes on", final, reset)
        yield {
            "obs": flat(now),
            "action": new(N, ACTIONS),
            "reward": rng.normal(size=N).astype(np.float32),
            "done": kind != "goes on",
            "truncated": (kind == "time limit") | (kind == "motion ends"),
            "next": flat(pick(kind == "motion ends", now, pick(kind == "time limit", final, after))),
        }
        history, critic, frame = after


def flat(obs):
    return Observation(obs.history.reshape(N, -1), obs.critic, obs.frame.astype(np.int32))


def expected(steps, start, env):
    """The n-step transition from step ``start`` on, by going through the list."""
    rewards = np.zeros(N_STEP, np.float32)
    for i in range(N_STEP):
        t = start + i
        rewards[i] = steps[t]["reward"][env]
        if steps[t]["done"][env] or t == len(steps) - 1:
            break
    newest = t == len(steps) - 1 and not steps[t]["done"][env]  # its return goes on
    return {
        "obs": steps[start]["obs"],
        "next": steps[t]["next"],
        "action": steps[start]["action"][env],
        "rewards": rewards,
        "length": t - start + 1,
        "done": steps[t]["done"][env],
        "truncated": steps[t]["truncated"][env] or newest,
    }


@pytest.mark.parametrize("num_steps", [30, 131])  # before the buffer is full, and after it was overwritten three times
def test_transitions_are_rebuilt_exactly(num_steps):
    replay = small_replay()
    steps = list(stream(num_steps, np.random.default_rng(num_steps)))
    buffer, store = replay.init(steps[0]["obs"]), None
    oldest = max(0, num_steps - replay.steps + HISTORY_FRAMES - 1)
    starts, envs = (x.ravel() for x in np.meshgrid(np.arange(oldest, num_steps), np.arange(N)))
    add = jax.jit(replay.add)
    for step in steps:
        fields = (step[name] for name in ("obs", "action", "reward", "done", "truncated", "next"))
        buffer, rows = add(buffer, *fields)
        if store is None:
            shapes = jax.eval_shape(replay.transitions, buffer, jnp.asarray(starts), jnp.asarray(envs))
            store = HostRows(replay.steps, rows, shapes, threads=3)
        store.write(rows)

    store.read(replay.transitions(buffer, jnp.asarray(starts % replay.steps), jnp.asarray(envs)))
    store.write(rows)  # the store is one step behind
    draw, rows = store.read(None)
    obs, next_obs = observations(draw, rows)
    for i, (start, env) in enumerate(zip(starts, envs)):
        want = expected(steps, start, env)
        for name in ("action", "rewards", "length", "done", "truncated"):
            np.testing.assert_array_equal(getattr(draw, name)[i], want[name], err_msg=name)
        np.testing.assert_array_equal(obs.critic[i], want["obs"].critic[env])
        assert obs.frame[i] == want["obs"].frame[env]
        for a, b in zip(next_obs, want["next"]):
            np.testing.assert_array_equal(a[i], b[env])


@pytest.mark.parametrize("total", [30, 131])
def test_a_share_of_the_samples_is_recent(total):
    draws = {}
    for share in (0.0, 0.25, 1.0):
        replay = small_replay(recent_fraction=share)
        starts = [replay.draw_starts({"total": jnp.asarray(total)}, jax.random.PRNGKey(i)) for i in range(300)]
        draws[share] = (total - 1 - np.asarray(starts)) % replay.steps  # age; 0: the newest step
    youngest, oldest = (0, 40 - HISTORY_FRAMES) if total >= 40 else (N_STEP - 1, total - 1)
    assert set(np.unique(draws[0.0])) == set(range(youngest, oldest + 1))
    assert set(np.unique(draws[1.0])) == set(range(N_STEP - 1, N_STEP - 1 + 16))
    mixed = 0.75 * draws[0.0].mean() + 0.25 * draws[1.0].mean()
    assert abs(draws[0.25].mean() - mixed) < 0.3
