# Environment for GPU training. Caches stay inside rl/mjlab.
RL="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export WANDB_MODE=disabled WANDB_DISABLED=true PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MUJOCO_GL=egl
export XDG_CACHE_HOME=$RL/mjlab/.cache WARP_CACHE_PATH=$RL/mjlab/.cache/warp
export PYTHONPATH=$RL/train
PY=$RL/mjlab/.venv/bin/python
