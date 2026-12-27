set -eu
export F=$PWD/paper_coev/p10 R=$PWD/paper_coev/runs/bicoskill_p10 Q=$PWD/baselines/.venv-marl/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 WANDB_MODE=disabled TMPDIR=$PWD/paper_coev/.tmp XDG_CACHE_HOME=$PWD/paper_coev/.cache PYTHONPATH=$F:$PWD PYTHONDONTWRITEBYTECODE=1
