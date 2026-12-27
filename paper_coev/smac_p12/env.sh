export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 WANDB_MODE=disabled TMPDIR=$PWD/paper_coev/.tmp XDG_CACHE_HOME=$PWD/paper_coev/.cache PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1
export Q=$PWD/baselines/.venv-marl/bin/python S=$PWD/paper_coev/smac_p12 Z=$PWD/paper_coev/runs/smac_p12
