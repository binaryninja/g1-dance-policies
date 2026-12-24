#!/usr/bin/env bash
# CPU environment for simulation, scoring and weight editing. Add --gpu for PPO training as well.
set -euo pipefail
cd "$(dirname "$0")"
../get_robot.sh
mkdir -p vendor && ln -sfn ../../unitree_mujoco vendor/unitree_mujoco
[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
if [ "${1:-}" = "--gpu" ]; then (cd rl/mjlab && uv sync --frozen); fi
echo "Ready. Next: source env.sh"
