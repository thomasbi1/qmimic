"""The robot's left-right symmetry: how the observations, goals and actions change when everything is mirrored at the
sagittal plane, M = diag(1, -1, 1).

Each map is a signed permutation, mirrored x = x[..., index] * sign: joints swap left and right and negate roll and yaw;
vectors flip y; angular velocities (pseudovectors) flip x and z; rotations become M X M, i.e. their 6D form (first two
columns, row by row) flips (+, -, -, +, +, -); vectors per body also swap left and right bodies; scalars stay."""

from __future__ import annotations

import numpy as np

VECTOR = np.asarray([1.0, -1.0, 1.0], np.float32)
ROTATION = np.asarray([1.0, -1.0, -1.0, 1.0, 1.0, -1.0], np.float32)


def _partner(name: str) -> str:
    return name.replace("left_", "@").replace("right_", "left_").replace("@", "right_")


def join(*maps):
    """The map of the concatenation of several quantities."""
    offsets = np.cumsum([0] + [len(index) for index, _ in maps])
    index = np.concatenate([i + offset for (i, _), offset in zip(maps, offsets)])
    return index, np.concatenate([sign for _, sign in maps]).astype(np.float32)


def mirror_maps(meta: dict, history_frames: int, goal_frames: int, frames_ahead: int) -> dict:
    """(index, sign) for the ``action`` and for the whole observations of the ``actor`` and the ``critic``, which sees
    ``frames_ahead`` more reference frames and the time left in the motion."""
    names, bodies = list(meta["joint_names"]), list(meta["tracked_bodies"])
    joints = (
        np.asarray([names.index(_partner(n)) for n in names]),
        np.asarray([-1.0 if "_roll_" in n or "_yaw_" in n else 1.0 for n in names], np.float32),
    )
    vector, pseudovector, rotation = (np.arange(3), VECTOR), (np.arange(3), -VECTOR), (np.arange(6), ROTATION)
    scalar = (np.arange(1), np.ones(1, np.float32))
    body = np.asarray([bodies.index(_partner(b)) for b in bodies])
    per_body = ((3 * body[:, None] + np.arange(3)[None]).reshape(-1), np.tile(VECTOR, len(bodies)))
    frame = joints, joints, pseudovector, vector, joints, rotation  # mdp.MDP.obs
    goal_frame = vector, rotation, vector, pseudovector, joints, joints  # Motions.goal
    state = scalar, rotation, vector, pseudovector, joints, joints  # mdp.invariant_features
    errors, physics = (joints, per_body, vector, rotation), (scalar, joints, vector)
    critic_goal = *goal_frame * (goal_frames + frames_ahead), scalar  # TrackingEnv.critic_goal
    return {
        "action": joints,
        "actor": join(*frame * history_frames, *goal_frame * goal_frames),  # TrackingEnv.actor_input
        "critic": join(*state, *errors, *physics, *critic_goal, joints),  # TrackingEnv.critic_input
    }
