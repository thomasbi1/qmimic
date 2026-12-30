"""Where the episodes start, against the formula in envs/sampler.py."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qmimic.envs.motions import OVERLAP, Motions, cut
from qmimic.envs.sampler import Sampler
from qmimic.envs.xmimic.mdp import MAX_STEP_REWARD

LENGTHS = np.asarray([200, 200, 4000, 300])
NAMES = np.asarray(["walk", "walk_M", "dance", "jump"])
START = np.cumsum(LENGTHS) - LENGTHS


@pytest.fixture(scope="module")
def library():
    clip = np.repeat(np.arange(4), LENGTHS)
    end = START + LENGTHS - 1
    motions = Motions(None, None, None, *(jnp.asarray(x, jnp.int32) for x in (clip, START, end)), None)
    return motions, cut(START, LENGTHS, NAMES)


def test_pieces(library):
    _, pieces = library
    assert pieces.motion.tolist() == [0, 1, 2, 2, 2, 3]
    assert pieces.twin.tolist() == [1, 0, 2, 3, 4, 5]
    assert pieces.start[2] == START[2] and pieces.end[4] == START[2] + 3999 and pieces.end[0] == 199
    assert (pieces.end - pieces.start <= 1500).all()
    assert (pieces.end[2:4] - pieces.start[3:5] == OVERLAP).all()


def count_starts(library, sampler, state, robots=4096, rounds=20):
    """Starts per piece, as a share of all, and the frames."""
    motions, pieces = library
    frames = []
    for i in range(rounds):
        frame, new = sampler.starts(motions, state, jnp.ones(robots, bool), jax.random.PRNGKey(i))
        state = new | {"clock": state["clock"]}
        frames.append(np.asarray(frame))
    frames = np.concatenate(frames)
    first = np.searchsorted(pieces.start, frames, side="right") - 1
    piece = np.where(np.isin(frames, pieces.start), first, sampler.piece_of(jnp.asarray(frames)))
    return np.bincount(piece, minlength=len(pieces.start)) / len(frames), frames


def test_without_falls_and_self_test_all_pieces_take_turns(library):
    motions, pieces = library
    sampler = Sampler(pieces, motions.clip_start, 0.1, 250.0)
    state = sampler.init() | {"clock": jnp.asarray(100_000)}
    shares, frames = count_starts(library, sampler, state)
    assert set(frames) == set(pieces.start)
    np.testing.assert_allclose(np.bincount(np.searchsorted(pieces.start, frames)) / len(frames), 1 / 6, atol=1e-3)


def test_starts_after_falls_and_by_risk(library):
    motions, pieces = library
    practice = 400.0  # starts per iteration, for enough of them
    sampler = Sampler(pieces, motions.clip_start, practice, 250.0)
    state = sampler.init() | {"clock": jnp.asarray(100_000)}
    # A self-test in which two pieces came close to the limit.
    error = np.asarray([0.5, 0.1, 0.1, 0.1, 0.1, 0.7], np.float32)
    lost = np.asarray([0.2, 0.1, 0.1, 0.1, 0.1, 0.3])
    reward = ((1 - lost) * (pieces.end - pieces.start) * MAX_STEP_REWARD).astype(np.float32)
    frame = (pieces.start + 150).astype(np.int32)
    state = sampler.after_self_test(state, error, frame, reward, fallen=0.8)
    risk = np.asarray([0.1, 0.1, 0.01, 0.01, 0.01, 0.21]) ** 2  # a motion and its mirror image count as one
    np.testing.assert_allclose(state["risk"], risk / risk.mean(), rtol=1e-3)
    assert (state["clock"] - state["fell"] > 10_000).all()
    # Then a robot falls in the middle piece of the long motion, and 250 iterations pass.
    fall = int(pieces.start[3]) + 700
    state = sampler.after_falls(state, jnp.asarray([fall, 5]), jnp.asarray([True, False]))
    assert int(state["worst"][3]) == fall and int(state["worst"][0]) == 150
    state["clock"] += 250
    shares, frames = count_starts(library, sampler, state)
    after_falls = practice / 2 / 4096
    want = (1 - after_falls) * (0.5 / 6 + 0.5 * risk / risk.sum())
    want[3] += after_falls
    np.testing.assert_allclose(shares, want, atol=0.01)
    # Half of the starts that are not turns lie in the 2 s before the fall.
    before = (frames > fall - 100) & (frames <= fall)
    np.testing.assert_allclose(before.mean(), (want[3] - (1 - after_falls) * 0.5 / 6) / 2, atol=0.01)


def test_errors_beyond_the_limit_count_as_falls_of_both_images(library):
    motions, pieces = library
    sampler = Sampler(pieces, motions.clip_start, 0.1, 250.0)
    state = sampler.init() | {"clock": jnp.asarray(5_000)}
    error, frame = np.zeros(6, np.float32), pieces.start.astype(np.int32)
    error[1], frame[1] = 0.9, pieces.start[1] + 60
    state = sampler.after_self_test(state, error, frame, np.zeros(6, np.float32), fallen=0.8)
    assert np.asarray(state["fell"]).tolist() == [5_000, 5_000, 0, 0, 0, 0]
    assert np.asarray(state["worst"])[:2].tolist() == [60, 260]
