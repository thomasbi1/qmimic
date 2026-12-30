"""The gap between the left and the right leg, and a cost on it that follows MimicNow's (its self_collision.LegClearance): from
a distance of 5 instead of 3 cm on, and relative to the reference."""

from __future__ import annotations

import jax.numpy as jnp
import mujoco
import numpy as np

from .xmimic.rot import mv3

MARGIN = 0.05  # m, distance between the legs from which on it costs nothing
LARGEST = 3.0  # of the cost


def segment_distance(p, d, q, e):
    """Distance between the segments p + s d and q + t e with s and t in [-1, 1]."""
    r = p - q
    a, b, c = (d * d).sum(-1), (d * e).sum(-1), (e * e).sum(-1)
    f, g = (d * r).sum(-1), (e * r).sum(-1)
    det = a * c - b * b
    s = jnp.where(det > 1e-9 * a * c, jnp.clip((b * g - c * f) / jnp.maximum(det, 1e-12), -1, 1), 0.0)
    t = jnp.clip((b * s + g) / c, -1, 1)
    s = jnp.clip((b * t - f) / a, -1, 1)
    return jnp.linalg.norm(r + s[..., None] * d - t[..., None] * e + 1e-9, axis=-1)


def is_leg(name: str) -> bool:
    return any(part in name for part in ("hip", "thigh", "shin", "linkage_brace", "foot")) and name.endswith(
        "_collision"
    )


class Legs:
    """The capsules of the two legs on the bodies of ``kinematics`` (xmimic.kin), from a MuJoCo model."""

    def __init__(self, model: mujoco.MjModel, kinematics, body_names: list[str]):
        self.kinematics = kinematics
        parts = {"left": [], "right": []}
        for g in range(model.ngeom):
            geom = model.geom(g)
            if is_leg(geom.name):
                turn = np.zeros(9)
                mujoco.mju_quat2Mat(turn, geom.quat)
                axis = turn.reshape(3, 3)[:, 2] * geom.size[1]
                body = body_names.index(model.body(geom.bodyid[0]).name)
                parts[geom.name.split("_")[0]].append((body, geom.pos.copy(), axis, geom.size[0]))
        self.sides = [
            (np.asarray([x[0] for x in p]), *(np.asarray([x[k] for x in p], np.float32) for k in (1, 2, 3)))
            for p in parts.values()
        ]

    def gap(self, q):
        """[...] smallest distance between the surfaces of a left and a right capsule (m), negative if they overlap."""
        shape = q.shape[:-1]
        zero, eye = jnp.zeros(shape + (3,)), jnp.broadcast_to(jnp.eye(3), shape + (3, 3))
        P, R, *_ = self.kinematics.forward(zero, eye, zero, zero, q, jnp.zeros_like(q), all_bodies=True)
        (c, d, r), (c2, d2, r2) = (
            (P[..., b, :] + mv3(R[..., b, :, :], pos), mv3(R[..., b, :, :], axis), radius)
            for b, pos, axis, radius in self.sides
        )
        distance = segment_distance(c[..., :, None, :], d[..., :, None, :], c2[..., None, :, :], d2[..., None, :, :])
        return (distance - r[:, None] - r2).min((-2, -1))

    def cost(self, q, reference):
        """0 with the legs MARGIN apart, 1 when they touch, at most LARGEST. Where the ``reference`` itself has them closer (1 %
        of BONES-SEED's frames, crossed legs), only what is closer than the reference counts: MimicNow charges those poses in
        full, which here would make falling better than sitting."""
        target = jnp.clip(self.gap(reference), 0.0, MARGIN)
        return jnp.clip((target - self.gap(q)) / MARGIN, 0.0, LARGEST)
