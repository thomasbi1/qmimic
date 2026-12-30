import os
from pathlib import Path

# Where NablaPO finds the robot (tools/setup.sh).
os.environ.setdefault("MENAGERIE_DIR", str(Path(__file__).resolve().parents[2] / "third_party" / "mujoco_menagerie"))
