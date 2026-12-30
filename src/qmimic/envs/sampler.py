"""Where the episodes start. A motion in which a robot has just fallen gets 0.1 extra starts per iteration, half as many
every 250 iterations. Of all other starts, half go to all pieces in turn, and half by how weak they were in the last
self-test (self_test.py):

    after falls:  0.1 * 2^(-t_i / 250) starts per iteration,    t_i = iterations since a robot last fell in motion i
    the others:   1/2 * 1/N + 1/2 * x_i / sum(x),               x_i = (share of the score lost * largest error / limit)^2

- A motion and its mirror image count as one.
- At the start of a training every motion counts as one in which a robot has just fallen, so that nearly all starts of the
  first 1,500 iterations are motions drawn at random. Until the first self-test, the others are the turns only.
- The turns go through all pieces in a fixed mixed order and begin at a piece's first frame, like the self-test. Of the other
  starts, half begin there, too, and half in the last 2 s before the fall or the largest error."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np

from .motions import OVERLAP, SHORTEST_EPISODE, Pieces
from .xmimic.mdp import MAX_STEP_REWARD

RISK_SHARE = 0.5  # of the starts that do not follow falls
RUN_UP = 100  # frames, the longest one before a fall


class Sampler:
    def __init__(self, pieces: Pieces, motion_start, practice_starts: float, practice_time: float):
        self.practice_starts, self.practice_time = practice_starts, practice_time
        self.start, self.end, self.twin = (jnp.asarray(x, jnp.int32) for x in (pieces.start, pieces.end, pieces.twin))
        self.motion_start = jnp.asarray(np.asarray(motion_start)[pieces.motion], jnp.int32)
        self.has_twin = self.twin != jnp.arange(len(self.twin))
        self.order = jnp.asarray(np.random.default_rng(0).permutation(len(self.start)), jnp.int32)

    def init(self) -> dict:
        pieces = len(self.start)
        return {
            "clock": jnp.zeros((), jnp.int32),  # iterations
            "next_turn": jnp.zeros((), jnp.int32),
            "risk": jnp.zeros(pieces),  # x
            "worst": jnp.zeros(pieces, jnp.int32),  # frame of the largest error, or of a fall since
            "fell": jnp.zeros(pieces, jnp.int32),  # iteration of the last fall
        }

    def piece_of(self, frame):
        """The piece to which a frame belongs: where two overlap, the one whose robots arrive there with a run-up."""
        piece = jnp.searchsorted(self.start, frame, side="right") - 1
        within_overlap = (self.start[piece] > self.motion_start[piece]) & (frame - self.start[piece] <= OVERLAP)
        return piece - within_overlap

    def after_falls(self, state: dict, frame, fell) -> dict:
        """The state after robots have fallen at the frames ``frame`` where ``fell``."""
        piece = self.piece_of(frame)
        both = jnp.where(fell, jnp.stack((piece, self.twin[piece])), len(self.start))  # (out of range: ignored)
        worst = self.start[both] + frame - self.start[piece]
        return state | {
            "fell": state["fell"].at[both].set(state["clock"], mode="drop"),
            "worst": state["worst"].at[both].set(worst, mode="drop"),
        }

    @functools.partial(jax.jit, static_argnums=0)
    def after_self_test(self, state: dict, error, frame, reward, fallen) -> dict:
        """The state after a self-test, given every piece's largest error as a share of the limit, the frame of that error
        and the sum of the rewards. Errors above ``fallen`` count as falls."""
        clipped = jnp.minimum(error, 1.0)
        lost = 1 - reward / ((self.end - self.start) * MAX_STEP_REWARD)
        risk = (jnp.maximum(lost, lost[self.twin]) * jnp.maximum(clipped, clipped[self.twin])) ** 2
        in_twin = self.start + frame[self.twin] - self.start[self.twin]
        worst = jnp.where(clipped >= clipped[self.twin], frame, in_twin)
        lately = state["clock"] - state["fell"] < self.practice_time
        worst = jnp.where(lately, state["worst"], jnp.minimum(worst, self.end - SHORTEST_EPISODE))
        return self.after_falls(state | {"risk": risk / risk.mean(), "worst": worst}, frame, error > fallen)

    def starts(self, motions, state: dict, done, key) -> tuple[jax.Array, dict]:
        """(first frame of the next episode of every robot that is ``done``, state)."""
        k_kind, k_which, k_half, k_lead = jax.random.split(key, 4)
        kind, which, half = (jax.random.uniform(k, done.shape) for k in (k_kind, k_which, k_half))

        def draw(total):
            return jnp.minimum(jnp.searchsorted(total, which * total[-1], side="right"), len(total) - 1)

        age = (state["clock"] - state["fell"]).astype(jnp.float32)
        falls = jnp.cumsum(jnp.exp2(-age / self.practice_time) * jnp.where(self.has_twin, 0.5, 1.0))
        risk = jnp.cumsum(state["risk"])
        falls_share = jnp.minimum(self.practice_starts * falls[-1] / jnp.maximum(done.sum(), 1), 1.0)
        practice = done & (kind < falls_share + (1 - falls_share) * RISK_SHARE * (risk[-1] > 0))
        turn = done & ~practice
        next_turn = (state["next_turn"] + jnp.cumsum(turn) - 1) % len(self.order)
        piece = jnp.where(kind < falls_share, draw(falls), draw(risk))
        piece = jnp.where(practice, piece, self.order[next_turn])
        start = self.start[piece]
        run_up = jax.random.randint(k_lead, done.shape, 0, RUN_UP)
        before = jnp.minimum(state["worst"][piece], motions.last_frame(start) - SHORTEST_EPISODE) - run_up
        before = jnp.maximum(before, self.motion_start[piece])
        frame = jnp.where(practice & (half >= 0.5), before, start)
        next_turn = (state["next_turn"] + turn.sum()) % len(self.order)
        return frame, state | {"clock": state["clock"] + 1, "next_turn": next_turn}
