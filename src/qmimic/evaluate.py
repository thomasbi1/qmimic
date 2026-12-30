"""Score the checkpoints of a training in an independent evaluation: every motion once, from its first frame to its end.

    python -m qmimic.evaluate RUN_DIR [--iterations 7500 50000] [--data_dir DIR]

Simulator (MuJoCo Warp), robot, reward, termination, rollout and scores are NablaPO's evaluation of BONES-SEED
(its configs/eval/bones_seed_full_raw.toml), unmodified; only the observations and the policy are ours. A motion fails when
the height of the robot's root is more than 25 cm off the reference, or the vertical component of its upright axis more than
0.8. The return of a motion is the sum of its rewards up to there as a share of the largest possible one. The results are
printed and added to RUN_DIR/evaluation.csv."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from . import checkpoint
from .agent.hefastsac import policy_action
from .envs.motions import Column, relative_goal
from .envs.tracking import FEET, GOAL_FRAMES, HISTORY_FRAMES, ROBOT
from .envs.xmimic.kin import Kinematics
from .envs.xmimic.mdp import MDP
from .envs.xmimic.rot import mv3, quat_to_mat
from .runtime import configure_jax
from .train import write_row


def with_our_observations(env):
    """NablaPO's environment, whose policy sees our observations. Its state keeps our history in place of its own."""
    from nablapo.tasks.tracking.env import PROPRIO_DIM

    meta = json.loads(ROBOT.read_text())
    joints, feet = len(meta["joint_names"]), [meta["tracked_bodies"].index(name) for name in FEET]
    mdp = MDP(Kinematics(meta), meta["default_joint_pos"], feet, 4 + joints)
    assert np.allclose(np.asarray(env.action_scale), meta["action_scale"], rtol=1e-6) and env.cfg.residual_action
    assert np.allclose(np.asarray(env.q0), meta["default_joint_pos"])

    class Ours(type(env)):
        def newest(self, state, first: bool):
            """Our proprioceptive frame. The previous action is the whole joint target, as in training, and zero at first."""
            q, v, frame = state.dx.qpos, state.dx.qvel, state.index
            R = quat_to_mat(q[:, 3:7])
            robot = q[:, :3], R, v[:, :3], mv3(R, v[:, 3:6]), q[:, 7:], v[:, 6:]
            target = (self.ref_qpos[frame][:, 7:] - self.q0) / self.action_scale + state.prev_a
            motions = SimpleNamespace(root_R=Column(lambda f: quat_to_mat(self.ref_qpos[f][..., 3:7])))
            nothing_random = jnp.zeros((len(q), mdp.xi_dim))
            return mdp.obs(motions, robot, jnp.zeros_like(target) if first else target, nothing_random, frame)

        def reset(self, key, frame):
            state = super().reset(key, frame)
            return state._replace(hist=jnp.repeat(self.newest(state, True)[:, None], HISTORY_FRAMES, 1))

        def batch_step(self, state, action):
            theirs = state._replace(hist=jnp.zeros((*state.hist.shape[:2], PROPRIO_DIM)))
            after = super().batch_step(theirs, action)
            return after._replace(hist=jnp.concatenate((state.hist[:, 1:], self.newest(after, False)[:, None]), 1))

        def policy_obs(self, state, key):
            now = state.index
            future = jnp.minimum(now[:, None] + jnp.arange(1, GOAL_FRAMES + 1), self.ref_last[now][:, None])
            goal = relative_goal(self.ref_qpos[now], self.ref_qpos[future], self.ref_qvel[future])
            return state.hist.reshape(len(now), -1), goal

    env.__class__ = Ours
    return env


class Evaluator:
    def __init__(self, data_dir: str, batch: int):
        from nablapo.config import load_config
        from nablapo.config.loader import configs_root
        from nablapo.core.trainer import actor_spec_for
        from nablapo.eval.runner import load_protocol
        from nablapo.tasks.tracking import bones_seed
        from nablapo.tasks.tracking.evaluate import TrackingEvaluator, make_chunk
        from nablapo.tasks.tracking.task import TrackingTask

        cfg = load_config(
            configs_root(None) / "bones_seed_tracking.toml", [f"task.data_dir={json.dumps(data_dir)}"], extensions=False
        )
        library, task = bones_seed.load(data_dir, verify=False), TrackingTask(cfg.task)
        spec = actor_spec_for(task.make_env(bones_seed.subset(library, library.names[:1])), cfg)
        protocol = load_protocol("bones_seed_full_raw") | {"batch": batch}
        self.evaluator = ev = TrackingEvaluator(task, protocol, spec, lib=library, wrap=with_our_observations)

        def act(policy, history, goal):
            return policy_action(policy, jnp.concatenate((history, goal), -1))

        ev.init_fn, ev.chunk_fn = make_chunk(ev.env, ev.chunk, ev.nb, act)

    def score(self, policy: dict) -> dict:
        begin = time.time()
        self.evaluator.evaluate(jax.tree.map(jnp.asarray, policy))
        motions = self.evaluator.last_per_clip
        failed, score = int(motions["failed"].sum()), float(motions["norm_return"].mean())
        return {"motions": len(motions["failed"]), "failed": failed, "return": score, "seconds": time.time() - begin}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--iterations", type=int, nargs="+", help="only these checkpoints (default: all)")
    parser.add_argument("--data_dir", help="the motions, if they are not where the training found them")
    parser.add_argument("--batch", type=int, default=4_096, help="motions played at a time")
    args = parser.parse_args()
    paths = checkpoint.find(args.run_dir)
    if args.iterations:
        paths = [checkpoint.path_of(args.run_dir, iteration) for iteration in args.iterations]
    if not paths or not all(path.exists() for path in paths):
        parser.error(f"{args.run_dir} does not contain these checkpoints")

    configure_jax(preallocate=False)
    data_dir = args.data_dir or json.loads((args.run_dir / "config.json").read_text())["data_dir"]
    evaluator = Evaluator(data_dir, args.batch)
    for path in paths:
        policy, info = checkpoint.load(path)
        row = info | evaluator.score(policy)
        write_row(args.run_dir / "evaluation.csv", row)
        print(
            f"iteration {row['iteration']:6d} | {row['minutes']:6.2f} min | "
            f"{row['failed']} of {row['motions']} motions failed | return {row['return']:.4f} | {row['seconds']:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
