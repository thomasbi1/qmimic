"""The actor and the two-network distributional critic, as pure functions on parameter trees.

Hidden layers are Linear-RMSNorm-SiLU of widths W, W/2, W/4 and so on. In training, matrix products and hidden activations are
bfloat16 (``dtype``); normalization statistics, output layers and everything after them are float32.

The networks have the robot's left-right symmetry built in: mirroring state and action leaves the critic's values as
they are, and mirroring the observation mirrors the actor's action. Every hidden layer has a left and a right half with
the same weights, which the mirror exchanges. The features are handed on as a tuple of two halves, the sum and the
difference of left and right (up to a factor): the even and the odd half. In these coordinates (symmetry.py) a matrix
product falls into two of half the size: half of the arithmetic of an ordinary network of the same width, and a quarter
of it in Muon. The deployed policy, an ordinary network, runs through the same code with a single half.

Weights are stored [halves, in, out], the critic's with another leading axis for its two networks.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

from ..config import LOG_STD_MAX, LOG_STD_MIN, NOISE_HOLD_EXPONENT, NOISE_HOLD_MAX, NUM_ATOMS, NUM_Q, V_MAX
from .symmetry import TURN

F32 = jnp.float32


# -------------------------------------------------------------------- layers
def linear_init(key, fan_in: int, fan_out: int) -> dict:
    """PyTorch's default initialization."""
    k_weight, k_bias = jax.random.split(key)
    bound = 1.0 / math.sqrt(fan_in)
    return {
        "weight": jax.random.uniform(k_weight, (fan_in, fan_out), F32, -bound, bound),
        "bias": jax.random.uniform(k_bias, (fan_out,), F32, -bound, bound),
    }


def hidden_init(key, fan_in: int, fan_out: int) -> dict:
    """A hidden layer whose two halves have ``fan_in`` inputs and ``fan_out`` units each. Only the weights are different for
    the even and the odd half; the other parameters belong to left and right, which share them."""
    layers = jax.vmap(lambda key: linear_init(key, fan_in, fan_out))(jax.random.split(key, 2))
    vectors = {"bias": layers["bias"][0], "norm_gain": jnp.ones(fan_out), "norm_bias": jnp.zeros(fan_out)}
    return {"weight": layers["weight"], **vectors}


def matmul(x, weight, dtype):
    return jnp.matmul(x.astype(dtype), weight.astype(dtype), preferred_element_type=dtype)


def products(halves: tuple, weight, dtype) -> tuple:
    """Every half [..., B, in] times its weights, from ``weight`` [..., halves, in, out]."""
    return tuple(matmul(h, weight[..., i, :, :], dtype) for i, h in enumerate(halves))


def turn(halves: tuple) -> tuple:
    """Even and odd to left and right, or back, in float32."""
    halves = [h.astype(F32) for h in halves]
    return tuple(sum(h * w for h, w in zip(halves, row)) for row in TURN[len(halves)])


def hidden_layer(layer: dict, product: tuple, dtype) -> tuple:
    """The rest of a hidden layer after its matrix products: bias, RMSNorm over all halves, SiLU, for left and right."""
    halves = [h + layer["bias"][..., None, :] for h in turn(product)]
    scale = jax.lax.rsqrt(sum((h**2).mean(-1, keepdims=True) for h in halves) / len(halves) + 1e-5)
    gain, shift = layer["norm_gain"][..., None, :], layer["norm_bias"][..., None, :]
    return tuple(h.astype(dtype) for h in turn([jax.nn.silu(h * scale * gain + shift) for h in halves]))


# -------------------------------------------------------------------- actor
def actor_init(key, in_dim: int, out_dim: int, width: int, depth: int) -> dict:
    """``in_dim`` and ``out_dim`` are those of a half, ``width`` is that of both halves together. Each of the ``depth``
    hidden layers has half the units of the one before."""
    dims = (in_dim, *(width // 2 ** (i + 1) for i in range(depth)))
    layers = [hidden_init(k, i, o) for k, i, o in zip(jax.random.split(key, depth), dims[:-1], dims[1:])]
    head = {"weight": jnp.zeros((2, dims[-1], out_dim)), "bias": jnp.zeros(out_dim)}
    return {"layers": layers, "log_std": head, "mean": jax.tree.map(jnp.copy, head)}


def actor_apply(params: dict, x: tuple, bases: tuple, dtype=F32):
    """Mean and log standard deviation of the Gaussian before the tanh. ``bases`` (Halves.basis) turn the halves of the
    two outputs into values per joint."""
    h = x
    for layer in params["layers"]:
        h = hidden_layer(layer, products(h, layer["weight"], dtype), dtype)

    def head(params, basis):
        even, *odd = (y.astype(F32) for y in products(h, params["weight"], dtype))
        return sum(y @ b.T for y, b in zip((even + params["bias"], *odd), basis))

    mean, squashed = head(params["mean"], bases[0]), jnp.tanh(head(params["log_std"], bases[1]))
    return mean, LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (squashed + 1)


def actor_sample(params: dict, x: tuple, bases: tuple, key, dtype):
    """A sample in [-1, 1], its log-probability (summed over the joints) and the log standard deviation."""
    mean, log_std = actor_apply(params, x, bases, dtype)
    u = mean + jnp.exp(log_std) * jax.random.normal(key, mean.shape)
    action = jnp.tanh(u)
    z = (u - mean) * jnp.exp(-log_std)
    log_prob = -0.5 * z**2 - log_std - 0.5 * math.log(2 * math.pi)
    log_prob = log_prob - 2.0 * (
        math.log(2.0) - u - jax.nn.softplus(-2.0 * u)
    )  # log(1 - tanh(u)^2), numerically stable
    return action, log_prob.sum(-1), log_std


# -------------------------------------------------------------------- exploration noise
def noise_init(num_envs: int, num_actions: int) -> dict:
    return {
        "noise": jnp.zeros((num_envs, num_actions)),
        "age": jnp.zeros((), jnp.int32),
        "hold": jnp.ones((), jnp.int32),
    }


def noise_step(state: dict, key) -> dict:
    """Noise repeat (FlashSAC): all environments keep their noise for the same random number of steps, then redraw
    it."""
    k_noise, k_hold = jax.random.split(key)
    lengths = np.arange(1, NOISE_HOLD_MAX + 1, dtype=np.float64)
    weights = lengths**-NOISE_HOLD_EXPONENT
    cdf = jnp.asarray(np.cumsum(weights / weights.sum()), F32)
    redraw = (state["age"] == 0) | (state["age"] >= state["hold"])
    noise = jnp.where(redraw, jax.random.normal(k_noise, state["noise"].shape), state["noise"])
    hold = jnp.where(redraw, jnp.argmax(jax.random.uniform(k_hold, ()) < cdf).astype(jnp.int32) + 1, state["hold"])
    return {"noise": noise, "age": jnp.where(redraw, 0, state["age"]) + 1, "hold": hold}


# -------------------------------------------------------------------- critic
def critic_init(key, in_dim: int, width: int, depth: int) -> dict:
    """``in_dim`` is that of a half, ``width`` is that of both halves together."""
    dims = (in_dim, *(width // 2 ** (i + 1) for i in range(depth)))

    def one_network(key):
        *keys, head_key = jax.random.split(key, depth + 1)
        layers = [hidden_init(k, i, o) for k, i, o in zip(keys, dims[:-1], dims[1:])]
        head = linear_init(head_key, width // 2 ** (depth - 1), NUM_ATOMS)
        return {"layers": layers + [{**head, "weight": head["weight"][: dims[-1]]}]}  # the same for left and right

    return jax.vmap(one_network)(jax.random.split(key, NUM_Q))


def critic_apply(params: dict, state: tuple, action: tuple, dtype=F32):
    """Logits [NUM_Q, B, NUM_ATOMS] of the value distributions; ``state`` is everything but the action."""
    first, *middle, last = params["layers"]
    h = tuple(_input_product(s, a, first["weight"][:, i], dtype) for i, (s, a) in enumerate(zip(state, action)))
    h = hidden_layer(first, h, dtype)
    for layer in middle:
        h = hidden_layer(layer, products(h, layer["weight"], dtype), dtype)
    # The output layer adds up left and right, which is sqrt(2) times the even half.
    return math.sqrt(len(h)) * matmul(h[0], last["weight"], dtype).astype(F32) + last["bias"][..., None, :]


@functools.partial(jax.custom_vjp, nondiff_argnums=(3,))
def _input_product(state, action, weight, dtype):
    """[state, action] @ weight. The custom gradient keeps the state's and the action's parts apart: the actor update
    only needs the action's few columns, and XLA then drops the product for the many columns of the state."""
    x = jnp.concatenate((state.astype(dtype), action.astype(dtype)), -1)
    return matmul(jnp.broadcast_to(x, (NUM_Q,) + x.shape), weight, dtype)


def _input_product_fwd(state, action, weight, dtype):
    return _input_product(state, action, weight, dtype), (state, action, weight)


def _input_product_bwd(dtype, residuals, grad):
    state, action, weight = residuals
    x = jnp.concatenate((state.astype(dtype), action.astype(dtype)), -1)
    n = state.shape[-1]
    d_state = matmul(grad, jnp.swapaxes(weight[:, :n], 1, 2), dtype).astype(F32).sum(0).astype(state.dtype)
    d_action = matmul(grad, jnp.swapaxes(weight[:, n:], 1, 2), dtype).astype(F32).sum(0)
    d_weight = matmul(jnp.broadcast_to(x.T, (NUM_Q,) + x.T.shape), grad, dtype).astype(F32)
    return d_state, d_action, d_weight


_input_product.defvjp(_input_product_fwd, _input_product_bwd)


def atoms():
    """The support of the value distributions."""
    return jnp.linspace(-V_MAX, V_MAX, NUM_ATOMS)


def project(probs, reward, discount, never_negative):
    """C51: the distributions ``probs`` [NUM_Q, B, NUM_ATOMS] of reward + discount * value, projected onto the
    support. Where ``never_negative`` [B], values below 0 count as 0."""
    num_q, batch, _ = probs.shape
    spacing = 2 * V_MAX / (NUM_ATOMS - 1)
    values = jnp.where(never_negative[:, None], jnp.maximum(atoms(), 0.0), atoms())
    position = (jnp.clip(reward[:, None] + discount[:, None] * values, -V_MAX, V_MAX) + V_MAX) / spacing
    lower, upper = jnp.floor(position).astype(jnp.int32), jnp.ceil(position).astype(jnp.int32)
    # Where a value falls exactly on an atom, move one of the two neighbours away so that no probability is lost.
    exact = lower == upper
    lower, upper = jnp.where(exact & (lower > 0), lower - 1, lower), jnp.where(exact & (lower == 0), upper + 1, upper)
    q, b = jnp.arange(num_q)[:, None, None], jnp.arange(batch)[None, :, None]
    out = jnp.zeros_like(probs).at[q, b, lower[None]].add(probs * (upper - position)[None])
    return out.at[q, b, upper[None]].add(probs * (position - lower)[None])


# -------------------------------------------------------------------- policy groups
def group_rows(groups) -> np.ndarray:
    """[groups, 2] network inputs that identify a group: its entropy ratio and log horizon, standardized over the
    groups."""
    raw = np.stack(
        [
            np.asarray([ratio for ratio, _ in groups], np.float32),
            -np.log1p(-np.asarray([gamma for _, gamma in groups], np.float32)),
        ],
        1,
    )
    std = raw.std(0)
    return ((raw - raw.mean(0)) / np.where(std > 0, std, 1.0)).astype(np.float32)
