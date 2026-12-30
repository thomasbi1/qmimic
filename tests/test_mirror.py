"""The robot's symmetry: the mirror maps against the observation code, the coordinates, and the networks."""

import json

import jax
import jax.numpy as jnp
import numpy as np

from qmimic.agent import networks
from qmimic.agent.normalizers import ObsNorm
from qmimic.agent.symmetry import Halves
from qmimic.envs.mirror import VECTOR, join, mirror_maps
from qmimic.envs.motions import Motions
from qmimic.envs.tracking import FEET, ROBOT
from qmimic.envs.xmimic.kin import Kinematics
from qmimic.envs.xmimic.mdp import MDP


def mirrored(x, mirror):
    return x[..., mirror[0]] * mirror[1]


def test_maps_against_the_observation_code():
    """Observing a mirrored state next to the mirrored motion gives the mirrored observation."""
    meta, rng, n = json.loads(ROBOT.read_text()), np.random.default_rng(0), 32
    kinematics, feet = Kinematics(meta), [meta["tracked_bodies"].index(name) for name in FEET]
    mdp = MDP(kinematics, meta["default_joint_pos"], feet, 33)
    maps = mirror_maps(meta, history_frames=2, goal_frames=10, frames_ahead=2)
    joints = maps["action"]

    def noise(*shape):
        return rng.normal(size=shape).astype(np.float32)

    def flip(qpos, qvel):
        """The mirror image of states in MuJoCo's convention."""
        rotation = np.asarray([1, -1, 1, -1], np.float32)
        position = np.concatenate((qpos[:, :3] * VECTOR, qpos[:, 3:7] * rotation, mirrored(qpos[:, 7:], joints)), 1)
        return position, np.concatenate(
            (qvel[:, :3] * VECTOR, -qvel[:, 3:6] * VECTOR, mirrored(qvel[:, 6:], joints)), 1
        )

    def motion(qpos, qvel):
        clip = jnp.zeros(len(qpos), jnp.int32)
        first, last = jnp.zeros(1, jnp.int32), jnp.asarray([len(qpos) - 1])
        return Motions(jnp.asarray(qpos), jnp.asarray(qvel), None, clip, first, last, kinematics)

    reference, robot = (noise(300, 36), noise(300, 35)), (noise(n, 36), noise(n, 35))
    action, physics = noise(n, 29), noise(n, 33)
    frame = jnp.asarray(rng.integers(0, 299, n))
    physics_map = join((np.arange(1), np.ones(1)), joints, (np.arange(3), VECTOR))

    def observe(reference, robot, action, physics):
        motions = motion(*reference)
        state = motion(*robot).state(jnp.arange(n))
        goal, ahead = motions.goal(frame, np.arange(1, 11)), motions.goal(frame, np.asarray([25, 50]))
        frames = jnp.tile(mdp.obs(motions, state, action, physics, frame), (1, 2))
        features = mdp.critic_features(motions, state, frame, physics)
        time_left = jnp.ones((n, 1))
        return jnp.concatenate((frames, goal), -1), jnp.concatenate((features, goal, ahead, time_left, action), -1)

    actor, critic = observe(reference, robot, action, physics)
    images = flip(*reference), flip(*robot), mirrored(action, joints), mirrored(physics, physics_map)
    actor_image, critic_image = observe(*images)
    np.testing.assert_allclose(mirrored(actor, maps["actor"]), actor_image, atol=2e-4)
    np.testing.assert_allclose(mirrored(critic, maps["critic"]), critic_image, atol=2e-4)


MIRROR = np.asarray([1, 0, 2, 4, 3]), np.asarray([1, 1, -1, -1, -1], np.float32)


def test_halves_are_an_orthonormal_change_of_coordinates():
    halves, x = Halves(5, MIRROR), np.random.default_rng(0).normal(size=(100, 5)).astype(np.float32)
    basis = halves.basis(8)
    np.testing.assert_allclose(sum(b @ b.T for b in basis), np.eye(5), atol=1e-6)
    for part, b in zip(halves.split(x), basis, strict=True):
        np.testing.assert_allclose(np.pad(part, ((0, 0), (0, 8 - part.shape[1]))), x @ b, atol=1e-6)
    data = np.concatenate((x, mirrored(x, MIRROR)))
    mean, std = halves.scale(ObsNorm(x.mean(0), x.var(0), x.std(0), 100.0))
    np.testing.assert_allclose(mean, data.mean(0), atol=1e-6)
    np.testing.assert_allclose(std, data.std(0), rtol=1e-5)
    for part, image, sign in zip(halves.split(x), halves.split(mirrored(x, MIRROR)), (1, -1)):
        np.testing.assert_allclose(image, sign * part, atol=1e-6)


def test_networks_are_symmetric():
    key = jax.random.PRNGKey(0)
    even, odd = jax.random.normal(key, (2, 7, 6))
    action = jax.random.normal(key, (7, 5))
    bases = Halves(5, MIRROR).basis(8), Halves(5, (MIRROR[0], np.ones(5))).basis(8)
    critic = networks.critic_init(key, 6 + 8, 32, depth=3)

    def value(x, action):
        return networks.critic_apply(critic, x, tuple(action @ b for b in bases[0]))

    np.testing.assert_allclose(value((even, odd), action), value((even, -odd), mirrored(action, MIRROR)), atol=1e-5)
    assert abs(value((even, odd), action) - value((even, odd), mirrored(action, MIRROR))).max() > 1e-2

    actor = networks.actor_init(key, 6, 8, 32, depth=3)
    actor["mean"]["weight"], actor["log_std"]["weight"] = jax.random.normal(key, (2, 2, 4, 8))
    mean, log_std = networks.actor_apply(actor, (even, odd), bases)
    mean_of_image, log_std_of_image = networks.actor_apply(actor, (even, -odd), bases)
    np.testing.assert_allclose(mirrored(mean, MIRROR), mean_of_image, atol=1e-5)
    np.testing.assert_allclose(log_std[:, MIRROR[0]], log_std_of_image, atol=1e-5)
