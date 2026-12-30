"""Self-tests: during the training, the averaged policy plays all motions once, without noise and randomization, in the
simulator of the training. The sampler (envs/sampler.py) then starts more episodes where the policy was weak.

The training's own episodes do not show well where that is: they are noisy and randomized, start anywhere and belong to nine
policies. A self-test costs one control step per 32,768 frames. Every robot takes the next piece of a motion when it is done
with one, the longest first. The final evaluation (evaluate.py) plays every motion in one go, in another simulator."""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np

from .agent.hefastsac import policy_action
from .envs.tracking import TrackingEnv
from .envs.xmimic.mdp import MAX_STEP_REWARD

STEPS = 100  # per call of the compiled function


class SelfTest:
    def __init__(self, env: TrackingEnv):
        """``env``: the training's environment, whose motions are shared."""
        self.pieces = pieces = env.pieces
        self.order = np.argsort(pieces.start - pieces.end, kind="stable")  # longest first
        self.start, self.end = (jnp.asarray(x[self.order], jnp.int32) for x in (pieces.start, pieces.end))
        self.env = TrackingEnv(env.cfg, min(env.num_envs, len(self.order)), evaluation=True, share=env)
        self.world, state, _ = self.env.init(jax.random.PRNGKey(0))
        self.sim = state["sim"]
        self._begin, self._play = jax.jit(self.begin), jax.jit(self.play, donate_argnames="carry")

    def begin(self, world, sim) -> dict:
        """Every robot at the start of its first piece."""
        n, motions = self.env.num_envs, world["motions"]
        everyone, results = jnp.ones(n, bool), jnp.zeros(len(self.start) + 1)
        sim = self.env.sim.reset(motions, sim, everyone, self.start[:n], None)
        history = jnp.zeros((n, *self.env.history_shape))
        return {
            "sim": sim,
            "history": self.env.next_history(history, self.env.sim.proprioception(motions, sim, None), everyone),
            "piece": jnp.arange(n),
            "next": jnp.asarray(n),
            # Results of the pieces; the last entry is for the robots that have none left.
            "error": results,  # largest error as a share of the limit; more than 1: the robot fell
            "frame": results.astype(jnp.int32),  # where that was
            "reward": results,
        }

    def play(self, world, policy, carry) -> tuple[dict, jax.Array]:
        """STEPS control steps. Returns (carry, whether all pieces are done)."""
        env, motions, pieces = self.env, world["motions"], len(self.start)
        start, end = jnp.append(self.start, 0), jnp.append(self.end, 2**31 - 1)

        def step(carry, _):
            sim, piece = carry["sim"], carry["piece"]
            busy = piece < pieces
            obs = env.observation(motions, sim, carry["history"])
            action = policy_action(policy, env.actor_input(obs, env.goal(motions, obs.frame)))
            sim, reward, error, fell = env.act(world, sim, action)
            error = jnp.where(fell, 2.0, error) * busy
            worse = error > carry["error"][piece]
            done = fell | (sim.frame >= end[piece]) | ~busy
            results = {
                "error": carry["error"].at[piece].max(error),
                "frame": carry["frame"].at[piece].set(jnp.where(worse, sim.frame, carry["frame"][piece])),
                "reward": carry["reward"].at[piece].add(reward * busy),
            }
            new = done & busy
            piece = jnp.where(new, jnp.minimum(carry["next"] + jnp.cumsum(new) - 1, pieces), piece)
            sim = env.sim.reset(motions, sim, done, start[piece], None)  # (robots without a piece stay at frame 0)
            history = env.next_history(carry["history"], env.sim.proprioception(motions, sim, None), done)
            return {"sim": sim, "history": history, "piece": piece, "next": carry["next"] + new.sum(), **results}, None

        carry, _ = jax.lax.scan(step, carry, None, STEPS)
        return carry, (carry["piece"] >= pieces).all()

    def compile(self, policy: dict):
        jax.block_until_ready(self._play(self.world, policy, self._begin(self.world, self.sim)))

    def __call__(self, policy: dict) -> tuple[dict, dict]:
        """(results of every piece, in the order of ``pieces``; summary)"""
        begin, carry, done = time.time(), self._begin(self.world, self.sim), False
        while not done:
            carry, done = self._play(self.world, policy, carry)
        results = {name: np.empty(len(self.order), carry[name].dtype) for name in ("error", "frame", "reward")}
        for name, x in results.items():
            x[self.order] = np.asarray(carry[name])[:-1]
        score = results["reward"] / ((self.pieces.end - self.pieces.start) * MAX_STEP_REWARD)
        failed = len(np.unique(self.pieces.motion[results["error"] > 1]))
        return results, {"failed": failed, "score": float(score.mean()), "seconds": time.time() - begin}
