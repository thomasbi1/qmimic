"""The learner's parts against their definitions."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qmimic.agent import networks
from qmimic.agent.hefastsac import Batch, HEFastSAC, policy_action
from qmimic.agent.normalizers import obs_norm_init
from qmimic.agent.optimizers import adamw_init, adamw_step, muon_init, muon_step, orthogonalize
from qmimic.config import LR_DECAY_ITERATIONS, V_MAX, WEIGHT_DECAY, Config, parse_config
from qmimic.envs.tracking import Box

OBS, CRITIC_OBS, ACTIONS, N = 12, 9, 4, 72
CFG = Config(num_envs=N, buffer_size=N * 100, batch_size=36, critic_width=64, actor_width=32, iterations=100)
MIRROR = {
    "action": (np.asarray([1, 0, 3, 2]), np.asarray([1, 1, -1, -1], np.float32)),
    "actor": (np.arange(OBS)[::-1].copy(), np.ones(OBS, np.float32)),
    "critic": (np.arange(CRITIC_OBS), np.asarray([1, -1, 1] * 3, np.float32)),
}


def make_agent(cfg=CFG):
    box = Box(np.full(ACTIONS, -6, np.float32), np.full(ACTIONS, 6, np.float32))
    return HEFastSAC(cfg, OBS, CRITIC_OBS, box, MIRROR)


@pytest.fixture(scope="module")
def agent():
    return make_agent()


def update(agent):
    return jax.jit(lambda state, batch, key: agent.update(state, batch, lambda part: part, key))


def batch(seed):
    rng, B = np.random.default_rng(seed), CFG.batch_size * CFG.updates_per_iteration
    done = rng.random(B) < 0.2

    def normal(*shape):
        return rng.normal(size=shape).astype(np.float32)

    return Batch(
        critic_obs=normal(B, CRITIC_OBS),
        action=6 * np.tanh(normal(B, ACTIONS)),
        rewards=0.1 * normal(B, 3) + 0.05,
        length=rng.integers(1, 4, B).astype(np.float32),
        done=done,
        truncated=done & (rng.random(B) < 0.5),
        next_obs=normal(B, OBS),
        next_critic_obs=normal(B, CRITIC_OBS),
        motion_end=np.zeros(B, bool),
    )


def test_settings():
    assert parse_config([]) == Config()
    assert parse_config("--critic_ahead 50 100 --seed 3".split()).critic_ahead == (50, 100)
    for wrong in ("--iterations 120", "--buffer_size 100", "--updates_per_iteration 3", "--deploy_group 9"):
        with pytest.raises(SystemExit):
            parse_config(wrong.split())


def test_projection_keeps_probability_and_mean():
    rng = np.random.default_rng(0)
    probs = jax.nn.softmax(jnp.asarray(rng.normal(size=(2, 50, 101)), jnp.float32))
    reward = jnp.asarray(rng.uniform(-0.1, 0.1, 50), jnp.float32)
    discount = jnp.asarray(rng.choice([0, 0.9, 0.97], 50), jnp.float32)
    never_negative = np.arange(50) % 2 == 0
    out, atoms = networks.project(probs, reward, discount, jnp.asarray(never_negative)), np.linspace(-V_MAX, V_MAX, 101)
    values = np.where(never_negative[:, None], np.maximum(atoms, 0), atoms)
    np.testing.assert_allclose(out.sum(-1), 1, rtol=1e-5)
    np.testing.assert_allclose(out @ atoms, reward + discount * (probs * values).sum(-1), atol=1e-4)
    # rewards on an atom and beyond the support
    out = networks.project(probs[:, :3], jnp.asarray([-7.0, 0.5, 5.0]), jnp.zeros(3), jnp.zeros(3, bool))
    np.testing.assert_allclose(out @ atoms, [[-5, 0.5, 5]] * 2, atol=1e-5)


def test_log_probability_of_the_tanh_policy(agent):
    params = agent.init(jax.random.PRNGKey(0)).actor
    params["log_std"]["bias"] += 0.3
    x = agent.actor_input(obs_norm_init(OBS), jnp.ones((5, OBS)), jnp.ones((5, 2)), jnp.float32)
    action, log_prob, _ = networks.actor_sample(params, x, agent.action_bases, jax.random.PRNGKey(1), jnp.float32)
    mean, log_std = networks.actor_apply(params, x, agent.action_bases)
    action = np.asarray(action, np.float64)
    gaussian = -0.5 * ((np.arctanh(action) - mean) / np.exp(log_std)) ** 2 - log_std - 0.5 * np.log(2 * np.pi)
    np.testing.assert_allclose(log_prob, (gaussian - np.log(1 - action**2)).sum(-1), rtol=1e-3)


def test_muon_for_the_hidden_matrices_and_adamw_for_the_rest(agent):
    """The first step, written out."""
    params, rng = agent.init(jax.random.PRNGKey(0)).critic, np.random.default_rng(1)
    grads = jax.tree.map(lambda x: 0.01 * jnp.asarray(rng.normal(size=x.shape), jnp.float32), params)
    lr, adamw_lr = 0.01, 1e-4
    new, _ = muon_step(params, grads, muon_init(params), lr, adamw_lr)
    want, _ = adamw_step(params, grads, adamw_init(params), adamw_lr)
    for i in range(CFG.hidden_layers):
        old, grad = params["layers"][i]["weight"], grads["layers"][i]["weight"]
        scale = max(1, old.shape[-1] / old.shape[-2]) ** 0.5
        direction = orthogonalize(grad + 0.95 * grad).astype(jnp.float32)
        want["layers"][i]["weight"] = old * (1 - adamw_lr * WEIGHT_DECAY) - lr * scale * direction
    for a, b in zip(jax.tree.leaves(new), jax.tree.leaves(want), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-6)


def test_orthogonalize_brings_singular_values_near_one():
    weights = jnp.asarray(np.random.default_rng(0).normal(size=(2, 48, 24)), jnp.float32)
    for w in (weights, jnp.swapaxes(weights, 1, 2)):
        singular_values = np.linalg.svd(np.asarray(orthogonalize(w), np.float32), compute_uv=False)
        assert singular_values.min() > 0.4 and singular_values.max() < 1.3


def test_critic_learns_the_rewards(agent):
    """With returns that end after one step, the critic's loss comes down to the entropy of its targets."""
    step = update(agent)
    state, samples = agent.init(jax.random.PRNGKey(0)), batch(0)
    samples = samples._replace(done=np.ones_like(samples.done), truncated=np.zeros_like(samples.done))
    losses = []
    for i in range(60):
        state, stats = step(state, samples, jax.random.PRNGKey(i))
        losses.append(float(stats["critic_loss"]))
    assert losses[-1] < 0.75 * losses[0]
    assert int(state.critic_opt["adamw"]["t"]) == 2 * int(state.actor_opt["adamw"]["t"]) == 60 * 8


@pytest.mark.parametrize("iteration", (LR_DECAY_ITERATIONS, 2 * LR_DECAY_ITERATIONS))
def test_learning_rates_fall_to_their_final_factor_and_stay_there(iteration):
    """With a final factor of 0, the last iteration of the decay changes neither network, nor do later ones."""
    frozen = make_agent(dataclasses.replace(CFG, final_lr_factor=0.0))
    state = frozen.init(jax.random.PRNGKey(0))._replace(iteration=jnp.asarray(iteration - 1))
    new, _ = update(frozen)(state, batch(0), jax.random.PRNGKey(0))
    for a, b in zip(jax.tree.leaves((state.actor, state.critic)), jax.tree.leaves((new.actor, new.critic))):
        np.testing.assert_allclose(a, b, atol=1e-9)


def test_deployed_policy_is_the_averaged_one_as_an_ordinary_network(agent):
    state, _ = update(agent)(agent.init(jax.random.PRNGKey(0)), batch(0), jax.random.PRNGKey(0))
    policy, row = agent.deployed_policy(state), networks.group_rows(CFG.groups)[7]
    assert [layer["weight"].shape for layer in policy["actor"]["layers"]] == [(14, 32), (32, 16), (16, 8), (8, 4)]
    obs = jnp.asarray(np.random.default_rng(0).normal(size=(3, OBS)), jnp.float32)
    x = agent.actor_input(state.obs_norm_ema, obs, jnp.broadcast_to(row, (3, 2)), jnp.float32)
    mean, _ = networks.actor_apply(state.actor_ema, x, agent.action_bases)
    np.testing.assert_allclose(policy_action(policy, obs), 6 * jnp.tanh(mean), rtol=1e-3, atol=1e-6)
