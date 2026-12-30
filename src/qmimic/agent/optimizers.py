"""The two optimizers, as functions on parameter trees: AdamW for all parameters, or Muon for the hidden weight
matrices with AdamW for the rest. ``*_init`` gives the optimizer's state, ``*_step`` one update."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..config import ADAM_BETAS, MUON_MOMENTUM, WEIGHT_DECAY


def adamw_init(params) -> dict:
    return {
        "m": jax.tree.map(jnp.zeros_like, params),
        "v": jax.tree.map(jnp.zeros_like, params),
        "t": jnp.zeros((), jnp.int32),
    }


def adamw_step(params, grads, state: dict, lr, weight_decay: float = WEIGHT_DECAY):
    b1, b2 = ADAM_BETAS
    t = state["t"] + 1
    m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, state["m"], grads)
    v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g * g, state["v"], grads)
    m_scale, v_scale = 1 - b1 ** t.astype(jnp.float32), 1 - b2 ** t.astype(jnp.float32)

    def step(p, m, v):
        return p * (1 - lr * weight_decay) - lr * (m / m_scale) / (jnp.sqrt(v / v_scale) + 1e-8)

    return jax.tree.map(step, params, m, v), {"m": m, "v": v, "t": t}


def muon_init(params: dict) -> dict:
    weights, rest = split_hidden(params)
    return {"momentum": jax.tree.map(jnp.zeros_like, weights), "adamw": adamw_init(rest)}


def muon_step(params: dict, grads: dict, state: dict, lr, adamw_lr):
    """Muon with Nesterov momentum for the hidden weight matrices of a network, AdamW for its other parameters."""
    (weights, rest), (weight_grads, rest_grads) = split_hidden(params), split_hidden(grads)
    rest, adamw = adamw_step(rest, rest_grads, state["adamw"], adamw_lr)
    momentum = jax.tree.map(lambda m, g: MUON_MOMENTUM * m + g, state["momentum"], weight_grads)

    def step(w, g, m):
        direction = orthogonalize(g + MUON_MOMENTUM * m).astype(w.dtype)
        scale = max(1.0, w.shape[-1] / w.shape[-2]) ** 0.5
        return w * (1.0 - adamw_lr * WEIGHT_DECAY) - (lr * scale) * direction

    weights = jax.tree.map(step, weights, weight_grads, momentum)
    return join_hidden(weights, rest), {"momentum": momentum, "adamw": adamw}


def split_hidden(tree: dict) -> tuple[list, dict]:
    """(hidden weight matrices, the tree without them) of a network's parameters or gradients. The hidden layers are the
    normalized ones; None takes the place of their weights, which JAX skips."""
    weights = [layer["weight"] for layer in tree["layers"] if "norm_gain" in layer]
    return weights, join_hidden([None] * len(weights), tree)


def join_hidden(weights: list, tree: dict) -> dict:
    layers = [{**layer, "weight": weight} for layer, weight in zip(tree["layers"], weights)]
    return {**tree, "layers": layers + tree["layers"][len(weights) :]}


def orthogonalize(g, steps: int = 5):
    """Newton-Schulz iteration with Keller Jordan's coefficients: pushes the singular values of every matrix in
    g [..., m, n] towards 1. Runs in bfloat16 with float32 accumulation."""
    f32, bf16 = jnp.float32, jnp.bfloat16

    def matmul(a, b):
        return jnp.matmul(a, b, preferred_element_type=f32)

    x = g.astype(bf16)
    x = (x.astype(f32) / (jnp.sqrt(jnp.sum(jnp.square(x.astype(f32)), axis=(-2, -1), keepdims=True)) + 1e-7)).astype(
        bf16
    )
    tall = g.shape[-2] > g.shape[-1]
    if tall:
        x = jnp.swapaxes(x, -2, -1)
    for _ in range(steps):
        a = matmul(x, jnp.swapaxes(x, -2, -1)).astype(bf16)
        b = (-4.7750 * a.astype(f32) + 2.0315 * matmul(a, a)).astype(bf16)
        x = (3.4445 * x.astype(f32) + matmul(b, x)).astype(bf16)
    return jnp.swapaxes(x, -2, -1) if tall else x


def clip_by_global_norm(grads, max_norm: float):
    norm = jnp.sqrt(sum(jnp.sum(jnp.square(g)) for g in jax.tree.leaves(grads)))
    factor = jnp.minimum(max_norm / (norm + 1e-6), 1.0)
    return jax.tree.map(lambda g: g * factor, grads), norm
