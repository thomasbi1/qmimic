"""Checkpoints: the deployed policy (``HEFastSAC.deployed_policy``) and where in the training it was saved, as one
.npz file."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import jax
import numpy as np


def save(path: Path, policy: dict, iteration: int, minutes: float):
    leaves, _ = jax.tree_util.tree_flatten_with_path(policy)
    arrays = {jax.tree_util.keystr(key, simple=True, separator="/"): np.asarray(x) for key, x in leaves}
    # The file gets its name only once it is complete, so an evaluator that watches the directory never reads half of
    # one.
    partial = path.with_name(path.name + ".partial")
    with open(partial, "wb") as file:
        np.savez(file, **arrays, info=json.dumps({"iteration": iteration, "minutes": minutes}))
    os.replace(partial, path)


def load(path: Path) -> tuple[dict, dict]:
    """(policy, {"iteration", "minutes"}); names such as actor/layers/0/weight become nested dicts and lists again."""
    policy: dict = {}
    with np.load(path) as file:
        info = json.loads(str(file["info"]))
        for name in file.files:
            if name != "info":
                *parents, leaf = name.split("/")
                node = policy
                for parent in parents:
                    node = node.setdefault(parent, {})
                node[leaf] = file[name]
    policy["actor"]["layers"] = [policy["actor"]["layers"][str(i)] for i in range(len(policy["actor"]["layers"]))]
    return policy, info


def path_of(run_dir: str | Path, iteration: int) -> Path:
    return Path(run_dir) / f"checkpoint_{iteration:07d}.npz"


def find(run_dir: str | Path) -> list[Path]:
    """The complete checkpoints of a run, oldest first."""
    return sorted(
        path for path in Path(run_dir).glob("checkpoint_*.npz") if re.fullmatch(r"checkpoint_\d+\.npz", path.name)
    )
