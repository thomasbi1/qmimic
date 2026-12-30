"""A short training from the command line to the independent evaluation, on motions made up here. Needs a GPU."""

import csv
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

SMALL = (
    "--num_envs 64 --buffer_size 6400 --batch_size 64 --critic_width 64 --actor_width 64 --warmup_steps 10 "
    "--iterations 200 --save_every 100 --test_every 100 --measure_every 50 --recent_window 20 --replay_threads 2"
)


def run(module, *args):
    env = {name: x for name, x in os.environ.items() if name != "JAX_PLATFORMS"}
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    result = subprocess.run([sys.executable, "-m", module, *map(str, args)], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout


@pytest.mark.skipif(shutil.which("nvidia-smi") is None, reason="needs a GPU")
def test_training_and_evaluation(standing, tmp_path):
    from nablapo.tasks.tracking.bones_seed import library_fingerprint
    from nablapo.tasks.tracking.env import BODIES

    from qmimic.envs.motions import FILE

    names, qpos, qvel = zip(*standing)
    lengths = np.asarray([len(x) for x in qpos])
    starts = np.cumsum(lengths) - lengths
    meta = library_fingerprint(names, lengths) | {"fps": 50.0, "ref_height": "raw", "bodies": BODIES}
    np.savez(
        tmp_path / FILE,
        qpos=np.concatenate(qpos),
        qvel=np.concatenate(qvel),
        names=np.asarray(names),
        starts=starts,
        lengths=lengths,
        last=np.repeat(starts + lengths - 1, lengths).astype(np.int32),
        meta=json.dumps(meta),
    )
    run_dir = tmp_path / "run"
    out = run("qmimic.train", "--data_dir", tmp_path, "--log_dir", run_dir, *SMALL.split())
    assert "done: 200 iterations" in out and out.count("self-test at iteration") == 4
    rows = list(csv.DictReader(open(run_dir / "self_tests.csv")))
    assert [int(row["iteration"]) for row in rows] == [50, 100, 150, 200]
    out = run("qmimic.evaluate", run_dir, "--batch", 8)
    evaluated = list(csv.DictReader(open(run_dir / "evaluation.csv")))
    assert [int(row["iteration"]) for row in evaluated] == [100, 200] and evaluated[0]["motions"] == "6"
    # The simulators and the reward code differ, the policy does not: the scores are about the same.
    for i, row in enumerate(evaluated):
        assert abs(float(row["return"]) - float(rows[2 * i + 1]["score"])) < 0.1
