# Source from anywhere: puts this folder on the import path and pins thread counts.
TRAINING_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$TRAINING_ROOT${PYTHONPATH:+:$PYTHONPATH}" PYTHONNOUSERSITE=1
export MUJOCO_GL="${MUJOCO_GL:-egl}" PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-${MUJOCO_GL:-egl}}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
if [ -f "$TRAINING_ROOT/.venv/bin/activate" ]; then source "$TRAINING_ROOT/.venv/bin/activate"; fi
