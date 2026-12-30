"""The reference motions: a library of more than a hundred thousand motions, 50 frames per second, on the GPU.

``Motions`` keeps the state of the robot in every frame, 71 numbers, and computes everything else (the bodies' poses and
velocities, the policy's goal) for the frames that are read. The file is written by tools/prepare_data.py, in the format of
NablaPO's compact library: ``qpos`` and ``qvel`` of every frame in MuJoCo's convention, all motions one after the other.

The self-tests and the sampler divide motions of more than 30 s into ``Pieces``."""

from __future__ import annotations

import dataclasses
import functools
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .xmimic.rot import mat_to_6d, mm3, mv3, quat_to_mat, tr3, yaw_mat

FILE = "bones_seed_raw_compact.npz"  # NablaPO's name for it
LONGEST_PIECE = 1_500  # frames; also the longest training episode
OVERLAP = 100  # frames by which the pieces of a motion overlap
SHORTEST_EPISODE = 10  # steps from the last possible start to the end of the motion


class Column:
    """A quantity of every frame that is computed when it is read: ``column[frames]``."""

    def __init__(self, read):
        self.read = read

    def __getitem__(self, frames):
        return self.read(frames)


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=["qpos", "qvel", "contact", "clip_id", "clip_start", "clip_end"],
    meta_fields=["kinematics"],
)
@dataclasses.dataclass
class Motions:
    qpos: jax.Array  # [frames, 36] root position, root quaternion (w first), joint angles
    qvel: jax.Array  # [frames, 35] root velocity in the world, angular velocity in the root's frame, joint velocities
    contact: jax.Array  # [frames] bit 0: the left foot stands on the ground, bit 1: the right foot
    clip_id: jax.Array  # [frames] the motion to which a frame belongs
    clip_start: jax.Array  # [motions] first frame
    clip_end: jax.Array  # [motions] last frame
    kinematics: object

    # The names are those of XMimic's motions, which its reward and observations read (xmimic/mdp.py).
    root_p = property(lambda self: Column(lambda f: self.qpos[f][..., :3]))
    root_R = property(lambda self: Column(lambda f: quat_to_mat(self.qpos[f][..., 3:7])))
    root_v = property(lambda self: Column(lambda f: self.qvel[f][..., :3]))
    root_w = property(lambda self: Column(lambda f: mv3(self.root_R[f], self.qvel[f][..., 3:6])))
    q = property(lambda self: Column(lambda f: self.qpos[f][..., 7:]))
    qd = property(lambda self: Column(lambda f: self.qvel[f][..., 6:]))
    # (XLA computes the kinematics once for all of these.)
    body_p = property(lambda self: Column(lambda f: self.bodies(f)[0]))
    body_R = property(lambda self: Column(lambda f: self.bodies(f)[1]))
    body_v = property(lambda self: Column(lambda f: self.bodies(f)[2]))
    body_w = property(lambda self: Column(lambda f: self.bodies(f)[3]))
    ref_contact = property(
        lambda self: Column(lambda f: jnp.stack((self.contact[f] & 1, self.contact[f] >> 1), -1).astype(jnp.float32))
    )

    def state(self, f):
        return self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], self.q[f], self.qd[f]

    def bodies(self, f):
        """Positions, rotations, linear and angular velocities of the tracked bodies."""
        return self.kinematics.forward(*self.state(f))

    def last_frame(self, f):
        """The last frame of the motions to which the frames f belong."""
        return self.clip_end[self.clip_id[f]]

    def goal(self, f, steps):
        """The frames ``steps`` after f, held at the motion's last frame, relative to the heading and position in f."""
        future = jnp.minimum(f[..., None] + jnp.asarray(steps, f.dtype), self.last_frame(f)[..., None])
        return relative_goal(self.qpos[f], self.qpos[future], self.qvel[future])


def relative_goal(now, qpos, qvel):
    """The states ``qpos`` and ``qvel`` [..., K, *] of future frames, relative to the state ``now`` [..., 36]."""
    heading = tr3(yaw_mat(quat_to_mat(now[..., 3:7])))[..., None, :, :]
    rotation = quat_to_mat(qpos[..., 3:7])
    features = (
        mv3(heading, qpos[..., :3] - now[..., None, :3]),
        mat_to_6d(mm3(heading, rotation)),
        mv3(tr3(rotation), qvel[..., :3]),
        qvel[..., 3:6],
        qpos[..., 7:],
        qvel[..., 6:] * 0.1,
    )
    return jnp.concatenate(features, -1).reshape(now.shape[:-1] + (-1,))


class Pieces(NamedTuple):
    """The motions, with those of more than 30 s cut into overlapping pieces, in the order of their frames."""

    motion: np.ndarray
    start: np.ndarray  # first frame
    end: np.ndarray  # last frame
    twin: np.ndarray  # the same piece of the motion's mirror image, or the piece itself if there is none


def load_motions(data_dir: str, kinematics, feet: list[int]) -> tuple[Motions, Pieces]:
    path = Path(data_dir) / FILE
    if not path.is_file():
        raise SystemExit(f"{path} is missing: prepare the motions with tools/prepare_data.py (see README.md)")
    with np.load(path) as file:
        qpos, qvel = jnp.asarray(file["qpos"]), jnp.asarray(file["qvel"])
        start, length, names = file["starts"].astype(np.int64), file["lengths"].astype(np.int64), file["names"]
    if length.min() < 2 * SHORTEST_EPISODE:
        raise SystemExit(f"every motion needs at least {2 * SHORTEST_EPISODE} frames")
    int32 = functools.partial(jnp.asarray, dtype=jnp.int32)
    motions = Motions(
        qpos=qpos,
        qvel=qvel,
        contact=jnp.zeros(len(qpos), jnp.uint8),
        clip_id=int32(np.repeat(np.arange(len(length)), length)),
        clip_start=int32(start),
        clip_end=int32(start + length - 1),
        kinematics=kinematics,
    )
    cache = Path(data_dir) / "foot_contact.npy"
    contact = np.load(cache) if cache.exists() and cache.stat().st_mtime > path.stat().st_mtime else []
    if len(contact) != len(qpos):
        contact = foot_contact(motions, feet, start, length)
        np.save(cache, contact)
    return dataclasses.replace(motions, contact=jnp.asarray(contact)), cut(start, length, names.astype(str))


def cut(start, length, names) -> Pieces:
    """The pieces of the motions. The mirror image of the motion NAME is called NAME_M."""
    first, last, motion = [], [], []
    for i, (a, b) in enumerate(zip(start, start + length - 1)):
        count = max(int(np.ceil((b - a - OVERLAP) / (LONGEST_PIECE - OVERLAP))), 1)
        cuts = np.linspace(a, b - OVERLAP, count + 1).astype(np.int64) if count > 1 else np.asarray([a, b - OVERLAP])
        first, last, motion = first + cuts[:-1].tolist(), last + (cuts[1:] + OVERLAP).tolist(), motion + [i] * count
    first, last, motion = np.asarray(first), np.asarray(last), np.asarray(motion)
    index = {name: i for i, name in enumerate(names)}
    image = np.asarray(
        [index.get(name[:-2] if name.endswith("_M") else name + "_M", i) for i, name in enumerate(names)]
    )
    image = np.where(length[image] == length, image, np.arange(len(names)))
    twin = np.searchsorted(first, start[image[motion]] + first - start[motion])
    return Pieces(motion, first, last, twin)


def foot_contact(motions: Motions, feet: list[int], start, length, chunk: int = 1 << 18) -> np.ndarray:
    """When the reference's feet stand on the ground, by XMimic's rule: lower than 1.5 cm above the motion's own floor (the
    5 % quantile of the foot's height) and slower than 0.5 m/s."""

    @jax.jit
    def height_and_speed(motions, frames):
        position, _, velocity, _ = motions.bodies(frames)
        return position[:, feet, 2], jnp.linalg.norm(velocity[:, feet, :2], axis=-1)

    total = len(motions.qpos)
    frames = np.minimum(np.arange(0, total, chunk)[:, None] + np.arange(chunk), total - 1)
    parts = [jax.device_get(height_and_speed(motions, jnp.asarray(part, jnp.int32))) for part in frames]
    height, speed = (np.concatenate(x)[:total] for x in zip(*parts))
    floor = np.stack([np.quantile(height[s : s + n], 0.05, axis=0) for s, n in zip(start, length)])
    stands = (height < np.repeat(floor, length, 0) + 0.015) & (speed < 0.5)
    return (stands[:, 0] + 2 * stands[:, 1]).astype(np.uint8)
