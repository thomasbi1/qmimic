"""The left-right symmetry of the robot in the inputs and outputs of the networks.

The mirror image of a good action is the good action in the mirrored situation, and both situations have the same value.
The networks (networks.py) have this property built in. They work in coordinates that the mirror leaves unchanged
(even) or negates (odd): for two quantities that it exchanges, these are their sum and their difference. This is an
orthonormal change of coordinates of the normalized observation, so nothing is lost."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from .normalizers import ObsNorm, normalize

ALIGNMENT = 16  # cuBLAS is fastest for matrix sizes that are multiples of 16

# Even and odd half to left and right half, and back. For the deployed policy, which has a single half: nothing to do.
TURN = {1: np.ones((1, 1), np.float32), 2: np.asarray([[1, 1], [1, -1]], np.float32) * np.float32(np.sqrt(0.5))}


class Halves:
    """The even and the odd coordinates of vectors with the mirror image x[index] * sign, where ``mirror`` = (index,
    sign)."""

    def __init__(self, dim: int, mirror):
        self.full_dim, self.mirror, self.parts = dim, mirror, []
        (index, sign), mine = mirror, np.arange(dim)
        for parity in (1, -1):
            use = (mine < index) | ((mine == index) & (sign == parity))
            i, j = mine[use], index[use]  # each coordinate combines two entries; i = j for one without a partner
            weight = np.where(i == j, 0.5, np.sqrt(0.5)).astype(np.float32)
            self.parts.append((i, j, weight, weight * parity * sign[use]))
        self.dim = max(len(i) for i, *_ in self.parts)

    def split(self, x):
        """[..., full_dim] -> a tuple of the halves"""
        return tuple(x[..., i] * a + x[..., j] * b for i, j, a, b in self.parts)

    def basis(self, size: int) -> np.ndarray:
        """[halves, full_dim, size] x @ basis gives the halves, filled up with zeros."""
        parts = self.split(np.eye(self.full_dim, dtype=np.float32))
        return np.stack([np.pad(part, ((0, 0), (0, size - part.shape[1]))) for part in parts])

    def scale(self, norm: ObsNorm):
        """Mean and standard deviation of the observations, together with their mirror images."""
        index, sign = self.mirror
        mirrored = norm.mean[index] * sign
        var = (norm.var + norm.var[index]) / 2 + ((norm.mean - mirrored) / 2) ** 2
        return (norm.mean + mirrored) / 2, jnp.sqrt(var)


class NetworkInput:
    """An observation as the input of a network, together with ``extra`` inputs that the network gets besides."""

    def __init__(self, dim: int, extra: int, mirror):
        self.halves = Halves(dim, mirror)
        self.size = -(-(self.halves.dim + extra) // ALIGNMENT) * ALIGNMENT - extra  # of a half, without the extra ones

    def __call__(self, norm: ObsNorm, x, group_row, dtype):
        """The halves of the normalized observations x [B, dim], with the group's inputs, which are even, at the end."""
        parts = self.halves.split(normalize(*self.halves.scale(norm), x.astype(jnp.float32)))
        rows = (group_row, jnp.zeros_like(group_row))
        return tuple(
            jnp.concatenate((jnp.pad(part, ((0, 0), (0, self.size - part.shape[1]))), row), -1).astype(dtype)
            for part, row in zip(parts, rows)
        )


def ordinary_actor(actor: dict, observation: NetworkInput, mean_basis, log_std_basis) -> dict:
    """The actor as an ordinary network on the normalized observation and the group: the same function, with the weights
    of the left and the right half written out."""
    first, *layers = (layer["weight"] for layer in actor["layers"])
    turn = TURN[len(first)]
    inputs = observation.halves.basis(observation.size) @ first[:, : observation.size]
    group = first[:, observation.size :].at[1:].set(0.0)  # not an input of the odd half
    weights = [jnp.einsum("pio,pu->iuo", jnp.concatenate((inputs, group), 1), turn)]
    weights += [jnp.einsum("up,pio,pv->uivo", turn, weight, turn) for weight in layers]

    def head(params, basis):
        weight = jnp.einsum("up,pia,pja->uij", turn, params["weight"], basis)
        return {"weight": weight.reshape(-1, weight.shape[-1]), "bias": basis[0] @ params["bias"]}

    def layer(params, weight):
        width = len(turn) * weight.shape[-1]
        vectors = {name: jnp.tile(params[name], len(turn)) for name in ("bias", "norm_gain", "norm_bias")}
        return {"weight": weight.reshape(-1, width), **vectors}

    return {
        "layers": [layer(params, weight) for params, weight in zip(actor["layers"], weights)],
        "mean": head(actor["mean"], mean_basis),
        "log_std": head(actor["log_std"], log_std_basis),
    }
