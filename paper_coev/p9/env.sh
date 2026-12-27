set -eu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 WANDB_MODE=disabled TMPDIR=$PWD/paper_coev/.tmp XDG_CACHE_HOME=$PWD/paper_coev/.cache PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1
export V=$PWD/paper_coev/p9 W=$PWD/paper_coev/runs/bicoskill_p9 Q=$PWD/baselines/.venv-marl/bin/python
if test "${1:-}" = craft;then
 source paper_coev/craft_coop/env.sh
 export XLA_PYTHON_CLIENT_MEM_FRACTION=.31
fi
export PYTHONPATH=$V:$V/craft:$PWD/paper_coev/craft_p2:$PYTHONPATH:$PWD/paper_coev/craft_coop
