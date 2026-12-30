"""The Unitree G1 in NablaEngine: physics, domain randomization, resets and proprioception.

The robot is NablaPO's (MuJoCo Menagerie's G1, which can collide with itself). Domain randomization, reset noise and
observation noise are XMimic's: the friction of the robot and the torso's center of mass per environment, the offsets of the
joint encoders per episode."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .xmimic.mdp import MDP
from .xmimic.rot import mat_to_quat, mv3, quat_to_mat, so3_exp, tr3

SOLVER_ITERATIONS = 10


class SimState(NamedTuple):
    qpos: jax.Array  # [N, 36] as in motions.py
    qvel: jax.Array  # [N, 35]
    warmstart: jax.Array  # [N, 35] of the solver
    context: jax.Array  # [N, 33] what is randomized: friction, offsets of the joint encoders, center of mass
    frame: jax.Array  # [N] current frame of the reference
    steps: jax.Array  # [N] since the start of the episode
    target: jax.Array  # [N, 29] the last joint targets, relative to the default pose, in units of the action


class Simulator:
    """``num_envs`` robots, stepped together at 50 Hz (4 physics steps of 5 ms). In an ``evaluation`` nothing is random."""

    def __init__(self, num_envs: int, meta: dict, mdp: MDP, evaluation: bool, floor_friction: float):
        from nablapo.physics import engine
        from nablapo.tasks.g1 import model as g1
        from nablapo.tasks.tracking.task import scene_path

        self.num_envs, self.evaluation, self.mdp = num_envs, evaluation, mdp
        self.robot, _ = g1.build_model(scene_path(), SOLVER_ITERATIONS)
        assert g1.joint_names(self.robot) == meta["joint_names"]
        self.lowest, self.highest = self.robot.actuator_ctrlrange.T.astype(np.float32)
        self.default_pose = np.asarray(meta["default_joint_pos"], np.float32)
        self.action_scale = np.asarray(meta["action_scale"], np.float32)
        self.floor_friction = 1.0 if evaluation else floor_friction
        self.random = random = meta["dr"]
        self.com_range = np.asarray(meta["com_range"], np.float32)
        self.offset = random["joint_offset"][".*"]
        # The context for the critic: centered, and divided by half its range.
        (low, high), joints = random["friction_range"], len(self.default_pose)
        self.context_center = np.asarray([(low + high) / 2] + [0.0] * (joints + 3), np.float32)
        self.context_scale = np.asarray([(high - low) / 2] + [self.offset] * joints + [0.05] * 3, np.float32)
        floor_contacts = [i for i in range(self.robot.npair) if self.robot.pair(i).name.endswith("_floor")]
        torso = self.robot.body("torso_link").id
        self.engine = engine.make(self.robot, (num_envs,), floor_contacts, torso)[num_envs]

    def init(self, key, motions, frames) -> tuple[tuple, SimState]:
        """(friction and center of mass of the robots, state at the ``frames`` of the reference)."""
        n, joints = self.num_envs, len(self.default_pose)
        k_friction, k_com, k_reset = jax.random.split(key, 3)
        friction, com = jnp.ones((n, 1)), jnp.zeros((n, 3))
        if not self.evaluation:
            low, high = self.random["friction_range"]
            friction = jax.random.uniform(k_friction, (n, 1), minval=low, maxval=high)
            com = jax.random.uniform(k_com, (n, 3), minval=self.com_range[:, 0], maxval=self.com_range[:, 1])
        state = SimState(
            qpos=jnp.zeros((n, self.robot.nq)),
            qvel=jnp.zeros((n, self.robot.nv)),
            warmstart=jnp.zeros((n, self.robot.nv)),
            context=jnp.concatenate((friction, jnp.zeros((n, joints)), com), 1),
            frame=jnp.zeros(n, jnp.int32),
            steps=jnp.zeros(n, jnp.int32),
            target=jnp.zeros((n, joints)),
        )
        # MuJoCo takes the larger friction of the two sides of a contact.
        robots = jnp.maximum(friction[:, 0], self.floor_friction), com
        return robots, self.reset(motions, state, jnp.ones(n, bool), frames, k_reset)

    def reset(self, motions, state: SimState, mask, frames, key) -> SimState:
        """Put the robots of ``mask`` onto the reference at ``frames``, in training with noise."""
        n, joints, random = self.num_envs, len(self.default_pose), self.random
        p, R, v, w, q, qd = motions.state(frames)
        context = state.context
        if not self.evaluation:
            keys = jax.random.split(key, 6)

            def noise(key, size):
                return (2 * jax.random.uniform(key, (n, len(size))) - 1) * np.asarray(size, np.float32)

            p = p + noise(keys[0], random["reset_pos"])
            R = jnp.einsum("nij,njk->nik", so3_exp(noise(keys[1], random["reset_rot"])), R)
            v = v + noise(keys[2], random["reset_lin_vel"])
            w = w + noise(keys[3], random["reset_ang_vel"])
            q = q + noise(keys[4], [random["reset_joint_pos"]] * joints)
            context = context.at[:, 1 : 1 + joints].set(noise(keys[5], [self.offset] * joints))
        q = jnp.clip(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        new = SimState(
            qpos=jnp.concatenate((p, mat_to_quat(R), q), 1),
            qvel=jnp.concatenate((v, mv3(tr3(R), w), qd), 1),
            warmstart=jnp.zeros_like(state.warmstart),
            context=context,
            frame=frames,
            steps=jnp.zeros_like(state.steps),
            target=jnp.zeros_like(state.target),
        )
        return jax.tree.map(lambda x, y: jnp.where(mask.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), new, state)

    def step(self, robots, state: SimState, target) -> tuple[SimState, jax.Array]:
        """20 ms with PD controllers that track the joint targets. Returns (state, whether the physics diverged)."""
        offsets = state.context[:, 1 : 1 + len(self.default_pose)]
        angles = self.default_pose + offsets + self.action_scale * target
        angles = jnp.clip(angles, self.lowest, self.highest)
        # (The engine returns the new state twice; the second time with a normalized quaternion.)
        _, v, warmstart, q, *_ = self.engine.step(state.qpos, state.qvel, state.warmstart, angles, *robots)
        diverged = ~(jnp.isfinite(q).all(-1) & jnp.isfinite(v).all(-1)) | (jnp.abs(v) > 1e3).any(-1)

        def unless_diverged(new, old):
            return jnp.where(diverged[:, None], old, new)

        return state._replace(
            qpos=unless_diverged(q, state.qpos),
            qvel=unless_diverged(v, 0.0),
            warmstart=unless_diverged(jnp.where(jnp.isfinite(warmstart), warmstart, 0.0), 0.0),
            frame=state.frame + 1,
            steps=state.steps + 1,
            target=target,
        ), diverged

    def robot_state(self, state: SimState) -> tuple:
        """(position, rotation, velocity and angular velocity of the root in the world, joint angles and velocities)"""
        R = quat_to_mat(state.qpos[:, 3:7])
        return state.qpos[:, :3], R, state.qvel[:, :3], mv3(R, state.qvel[:, 3:6]), state.qpos[:, 7:], state.qvel[:, 6:]

    def proprioception(self, motions, state: SimState, key):
        """What the robot measures, with noise in training."""
        measured = self.mdp.obs(motions, self.robot_state(state), state.target, state.context, state.frame)
        return measured if self.evaluation else self.mdp.add_noise(key, measured)

    def scaled_context(self, state: SimState):
        return (state.context - self.context_center) / self.context_scale
