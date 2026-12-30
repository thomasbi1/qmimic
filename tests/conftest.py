"""The unit tests run on the CPU. test_training.py starts processes of its own, which need a GPU."""

import os

os.environ["JAX_PLATFORMS"] = "cpu"

import numpy as np  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(scope="session")
def standing():
    """(names, qpos, qvel) of six motions of a robot that sways while it stands: three, one of them long, and their mirror
    images."""
    import json

    from qmimic.envs.mirror import mirror_maps
    from qmimic.envs.tracking import ROBOT

    meta = json.loads(ROBOT.read_text())
    index, sign = mirror_maps(meta, 1, 1, 0)["action"]
    motions = []
    for i, seconds in enumerate((3, 5, 40)):
        t = np.arange(50 * seconds) / 50
        qpos = np.zeros((len(t), 36))
        qpos[:, 2:4] = 0.755, 1.0
        qpos[:, 7:] = meta["default_joint_pos"]
        qpos[:, 7 + 12 + i] += 0.2 * np.sin(2 * t)  # a joint of the waist
        image = qpos.copy()
        image[:, 7:] = qpos[:, 7:][:, index] * sign
        for name, q in ((f"sway_{i}", qpos), (f"sway_{i}_M", image)):
            qvel = np.concatenate((np.zeros((len(t), 6)), np.gradient(q[:, 7:], 0.02, axis=0)), 1)
            motions.append((name, q.astype(np.float32), qvel.astype(np.float32)))
    return motions
