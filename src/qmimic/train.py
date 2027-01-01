"""Train QMimic on one GPU.

    python -m qmimic.train --log_dir runs/qmimic
    python -m qmimic.evaluate runs/qmimic

An iteration is one step of all environments, followed by the gradient updates on a batch from the replay buffer:

    collect      act, step the environments, add the step to the buffer, draw the samples to train on
    write, read  store the step's observations and read those of the samples, in host memory
    update       the gradient updates

The minutes count from the start of the program. The settings are in config.py.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import functools
import gc
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import checkpoint
from .agent.hefastsac import Batch, HEFastSAC
from .agent.replay import Draw, HostRows, Replay, Rows, observations, read_shapes
from .config import LOG_EVERY, Config, parse_config
from .envs.mirror import mirror_maps
from .envs.tracking import GOAL_FRAMES, HISTORY_FRAMES, TrackingEnv
from .runtime import configure_jax, seconds_since_process_start
from .self_test import SelfTest


class Trainer:
    """The parts of the training and the two programs that the GPU runs in every iteration."""

    def __init__(self, cfg: Config):
        self.env = env = TrackingEnv(cfg, cfg.num_envs)
        mirror = mirror_maps(env.meta, HISTORY_FRAMES, GOAL_FRAMES, len(cfg.critic_ahead))
        self.agent = HEFastSAC(cfg, env.actor_input_dim, env.critic_input_dim, env.action_space, mirror)
        self.replay = Replay(cfg, env.num_joints)
        self.deployed = self.agent.group_of_env == cfg.deploy_group

    def init(self, seed: int) -> tuple[tuple, dict]:
        """(world, state): what stays fixed during training, and what changes. The world is a plain tuple of its arrays:
        for every call, JAX would take a nested structure apart again."""
        k_env, k_agent, key = jax.random.split(jax.random.PRNGKey(seed), 3)
        world, env_state, obs = self.env.init(k_env)
        state = {
            "env": env_state,
            "obs": obs,
            "agent": self.agent.init(k_agent),
            "buffer": self.replay.init(obs),
            "key": key,
            "sums": zero_sums(),
        }
        # The programs reuse the memory of their input state, so none of its arrays may share memory.
        arrays, self.world_structure = jax.tree.flatten(world)
        return tuple(arrays), jax.tree.map(jnp.copy, state)

    def collect(self, world: tuple, state: dict) -> tuple[dict, Rows, Draw]:
        """One step of all environments. Returns (state, the step's observations, the samples to train on)."""
        world, env, obs = jax.tree.unflatten(self.world_structure, world), self.env, state["obs"]
        key, k_act, k_env, k_draw = jax.random.split(state["key"], 4)
        actor_input = env.actor_input(obs, env.goal(world["motions"], obs.frame))
        agent, action = self.agent.explore(state["agent"], actor_input, k_act)
        env_state, next_obs, step = env.step(world, state["env"], obs, action, k_env)
        agent = self.agent.observe_rewards(agent, step.reward, step.fell)
        truncated = step.done & ~step.fell
        buffer, rows = self.replay.add(state["buffer"], obs, action, step.reward, step.done, truncated, step.led_to)
        draw = self.replay.draw(buffer, k_draw)
        deployed = step.done & self.deployed
        stats = {
            "episodes": step.done.sum(),
            "return": (step.episode_return * step.done).sum(),
            "length": (step.episode_length * step.done).sum(),
            "falls": step.fell.sum(),
            "deployed_episodes": deployed.sum(),
            "deployed_return": (step.episode_return * deployed).sum(),
        }
        sums = add_to(state["sums"], stats)
        state = {"env": env_state, "obs": next_obs, "agent": agent, "buffer": buffer, "key": key, "sums": sums}
        return state, rows, draw

    def update(self, world: tuple, state: dict, draw: Draw, rows: Rows) -> dict:
        """The gradient updates of one iteration. Returns the state."""
        world = jax.tree.unflatten(self.world_structure, world)
        key, k_update = jax.random.split(state["key"])
        batch_of = functools.partial(self.batch, world["motions"])
        agent, stats = self.agent.update(state["agent"], (draw, rows), batch_of, k_update)
        return {**state, "agent": agent, "key": key, "sums": add_to(state["sums"], stats)}

    def batch(self, motions, samples: tuple[Draw, Rows]) -> Batch:
        """The learner's view of (a part of) the samples, in the replay's float16."""
        (draw, rows), env = samples, self.env
        obs, next_obs = observations(draw, rows)
        goal, next_goal = (env.goal(motions, f).astype(jnp.float16) for f in (draw.frame, draw.next_frame))
        last_frame = draw.frame + draw.length.astype(jnp.int32)
        return Batch(
            critic_obs=env.critic_input(obs, env.critic_goal(motions, draw.frame, goal)),
            action=draw.action,
            rewards=draw.rewards,
            length=draw.length,
            done=draw.done,
            truncated=draw.truncated,
            next_obs=env.actor_input(next_obs, next_goal),
            next_critic_obs=env.critic_input(next_obs, env.critic_goal(motions, draw.next_frame, next_goal)),
            motion_end=draw.done & draw.truncated & (last_frame >= motions.last_frame(draw.frame)),
        )


# What is logged, summed over the iterations since the last log line, as a part of the training state.
EPISODE_SUMS = ("episodes", "return", "length", "falls", "deployed_episodes", "deployed_return")
UPDATE_SUMS = (
    "critic_loss",
    "actor_loss",
    "target_value",
    "critic_grad_norm",
    "actor_grad_norm",
    "alpha",
    "entropy",
    "action_std",
)


def zero_sums() -> dict:
    return {name: jnp.zeros(()) for name in EPISODE_SUMS + UPDATE_SUMS}


def add_to(sums: dict, stats: dict) -> dict:
    return sums | {name: sums[name] + x for name, x in stats.items()}


def write_row(path: Path, row: dict):
    """Append a row to a CSV file."""
    with open(path, "a") as file:
        if file.tell() == 0:
            file.write(",".join(row) + "\n")
        file.write(",".join(f"{x:.6g}" for x in row.values()) + "\n")


def log(path: Path, iteration: int, minutes: float, speed: float, sums: dict):
    """One line on the console and one row in train.csv."""
    episodes, deployed = max(sums["episodes"], 1), max(sums["deployed_episodes"], 1)
    row = {
        "iteration": iteration,
        "minutes": minutes,
        "iterations_per_second": speed,
        "episode_return": sums["return"] / episodes,
        "episode_length": sums["length"] / episodes,
        "fall_rate": sums["falls"] / episodes,
        "deployed_return": sums["deployed_return"] / deployed,
        **{name: sums[name] / LOG_EVERY for name in UPDATE_SUMS},
    }
    write_row(path, row)
    print(
        f"iteration {iteration:6d} | {minutes:6.2f} min | {speed:4.1f} it/s | "
        f"episodes: return {row['episode_return']:.3f} (deployed group {row['deployed_return']:.3f}), "
        f"length {row['episode_length']:.0f}, falls {row['fall_rate']:.0%} | "
        f"critic loss {row['critic_loss']:.3f} | entropy {row['entropy']:.1f}",
        flush=True,
    )


def train(cfg: Config):
    run_dir = Path(cfg.log_dir)
    if (run_dir / "train.csv").exists():
        raise SystemExit(f"{run_dir} already contains a training: choose another --log_dir")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=1))

    trainer = Trainer(cfg)
    world, state = trainer.init(cfg.seed)
    # Bound to the device from the start, as they are after the first iteration; JAX would otherwise compile twice.
    world, state = jax.device_put((world, state), jax.devices()[0])
    _, new_rows, draw = jax.eval_shape(trainer.collect, world, state)
    in_place = {"donate_argnames": "state", "keep_unused": True}  # the programs overwrite the state
    lowered = (
        jax.jit(trainer.collect, **in_place).lower(world, state),
        jax.jit(trainer.update, **in_place).lower(world, state, draw, read_shapes(new_rows, draw)),
    )
    with concurrent.futures.ThreadPoolExecutor() as pool:
        collect, update = pool.map(lambda program: program.compile(), lowered)
    store = HostRows(trainer.replay.steps, new_rows, draw, cfg.replay_threads)
    deployed_policy = jax.jit(trainer.agent.deployed_policy)
    self_test = SelfTest(trainer.env)
    self_test.compile(deployed_policy(state["agent"]))
    zeros = np.zeros(len(trainer.env.pieces.start), np.float32)
    learn = functools.partial(trainer.env.sampler.after_self_test, fallen=cfg.train_limit)
    jax.block_until_ready(learn(state["env"]["sampler"], zeros, zeros.astype(np.int32), zeros))
    print(
        f"{jax.devices()[0].device_kind} | {len(trainer.env.motions.clip_start)} motions | {cfg.num_envs} environments | "
        f"replay: {store.gigabytes:.1f} GB in host memory | "
        f"setup: {seconds_since_process_start():.0f} s",
        flush=True,
    )

    saver, saves = concurrent.futures.ThreadPoolExecutor(1), []
    gc.collect()
    gc.freeze()  # the garbage collector then no longer scans everything above, which would interrupt the training
    start, paused, logged = time.time() - seconds_since_process_start(), 0.0, seconds_since_process_start() / 60

    for _ in range(cfg.warmup_steps):
        state, new_rows, draw = collect(world, state)
        store.write(new_rows)
    store.read(draw)  # (returned in the first iteration)
    state["sums"] = zero_sums()
    del new_rows, draw

    def iterate(state: dict) -> dict:
        """One iteration. ``collect`` and ``update`` return at once, and the GPU works through them in this order."""
        state, new_rows, draw = collect(world, state)
        store.write(new_rows)
        draw, rows = store.read(draw)
        return update(world, state, draw, rows)

    for iteration in range(1, cfg.iterations + 1):
        state = iterate(state)
        if iteration % LOG_EVERY:
            continue
        jax.block_until_ready(state)
        minutes = (time.time() - start - paused) / 60
        speed, logged = LOG_EVERY / (60 * (minutes - logged)), minutes
        log(run_dir / "train.csv", iteration, minutes, speed, jax.device_get(state["sums"]))
        state["sums"] = zero_sums()

        last = iteration == cfg.iterations or 0 < cfg.max_minutes <= minutes
        test = iteration % cfg.test_every == 0
        measure = cfg.measure_every and iteration % cfg.measure_every == 0
        save = last or iteration % cfg.save_every == 0
        if not (test or measure or save):
            continue
        policy = deployed_policy(state["agent"])
        if save:
            path = checkpoint.path_of(run_dir, iteration)
            saves.append(saver.submit(checkpoint.save, path, jax.device_get(policy), iteration, minutes))
        if test or measure:
            results, summary = self_test(policy)
            if test:
                state["env"]["sampler"] = learn(state["env"]["sampler"], **results)
            else:
                paused += summary["seconds"]
            write_row(run_dir / "self_tests.csv", {"iteration": iteration, "minutes": minutes, **summary})
            print(
                f"self-test at iteration {iteration}: {summary['failed']} of {len(trainer.env.motions.clip_start)} motions "
                f"failed, score {summary['score']:.4f} ({summary['seconds']:.0f} s)",
                flush=True,
            )
        if last:
            break

    for save in saves:
        save.result()  # raises if a checkpoint could not be written
    print(f"done: {iteration} iterations in {minutes:.2f} min", flush=True)


if __name__ == "__main__":
    config = parse_config()
    configure_jax(preallocate=True)
    train(config)
