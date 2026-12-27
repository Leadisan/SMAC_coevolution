#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/home/ubuntu/yunpan/RSI-STAR/paper_coev/.tmp
export XDG_CACHE_HOME=/home/ubuntu/yunpan/RSI-STAR/paper_coev/.cache
export CUDA_CACHE_PATH=/home/ubuntu/yunpan/RSI-STAR/paper_coev/.cache/cuda
export TORCH_HOME=/home/ubuntu/yunpan/RSI-STAR/paper_coev/.cache/torch
export WANDB_MODE=disabled
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/home/ubuntu/yunpan/RSI-STAR
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
cd /home/ubuntu/yunpan/RSI-STAR
exec /home/ubuntu/yunpan/RSI-STAR/baselines/.venv-marl/bin/python -u -m paper_coev.coev_v41.run_v41_main \
  --run-dir /home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v41_s101 \
  --n-envs 16 \
  --seed 101 \
  --device cuda
