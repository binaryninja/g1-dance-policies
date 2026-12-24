"""The simulated Unitree G1-29 used to train and score the policies."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ROBOT_XML = ROOT / "vendor/unitree_mujoco/unitree_robots/g1/g1_29dof.xml"
