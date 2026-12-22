#!/usr/bin/env bash
# Fetch Unitree's G1 model (BSD-3-Clause) at the commit these policies were tested with.
set -euo pipefail
cd "$(dirname "$0")"
[ -d unitree_mujoco ] || git clone --filter=blob:none --no-checkout https://github.com/unitreerobotics/unitree_mujoco.git
git -C unitree_mujoco sparse-checkout set unitree_robots/g1
git -C unitree_mujoco checkout -q 1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d
echo "G1 model ready."
