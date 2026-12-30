"""Running normalization of observations and rewards, as pure functions on small states."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp


class ObsNorm(NamedTuple):
    mean: jax.Array
    var: jax.Array
    std: jax.Array
    count: jax.Array


def obs_norm_init(dim: int) -> ObsNorm:
    return ObsNorm(jnp.zeros(dim), jnp.ones(dim), jnp.ones(dim), jnp.zeros(()))


def obs_norm_update(norm: ObsNorm, x) -> ObsNorm:
    """Merge the batch x [n, dim] into the running statistics."""
    n = jnp.float32(x.shape[0])
    x = x.astype(jnp.float32)
    batch_mean, batch_var = x.mean(0), x.var(0)
    count = norm.count + n
    mean = norm.mean + (batch_mean - norm.mean) * (n / count)
    # holosoma's update: the distance is to the merged mean, not to the previous one
    distance = batch_mean - mean
    var = (norm.var * norm.count + batch_var * n + distance**2 * (norm.count * n / count)) / count
    return ObsNorm(mean, var, jnp.sqrt(var), count)


def normalize(mean, std, x):
    return (x - mean) / (std + 1e-2)


class RewardNorm(NamedTuple):
    """Statistics of the running discounted return, one per discount factor."""

    returns: jax.Array  # [N, gammas]
    largest: jax.Array  # [gammas]
    mean: jax.Array
    var: jax.Array
    count: jax.Array


def reward_norm_init(num_envs: int, num_gammas: int) -> RewardNorm:
    return RewardNorm(
        jnp.zeros((num_envs, num_gammas)),
        jnp.zeros(num_gammas),
        jnp.zeros(num_gammas),
        jnp.ones(num_gammas),
        jnp.zeros(()),
    )


def reward_norm_update(norm: RewardNorm, gammas, reward, terminated) -> RewardNorm:
    """One step of all environments. The returns restart at terminations and, like the critic, run on through
    truncations."""
    returns = gammas[None] * (1.0 - terminated.astype(jnp.float32))[:, None] * norm.returns + reward[:, None]
    n = jnp.float32(returns.shape[0])
    count = norm.count + n
    share = n / count
    delta = returns.mean(0) - norm.mean
    var = (norm.var * (norm.count + 1e-4) + returns.var(0) * n + delta**2 * norm.count * share) / count
    return RewardNorm(returns, jnp.maximum(norm.largest, returns.max(0)), norm.mean + delta * share, var, count)


def reward_scale(norm: RewardNorm, v_max: float):
    """[gammas] divisors of the rewards that bring the returns to unit variance and inside [-v_max, v_max]."""
    return jnp.maximum(jnp.sqrt(norm.var + 1e-8), norm.largest / v_max)
