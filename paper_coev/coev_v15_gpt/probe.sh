#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/yunpan/RSI-STAR
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$PWD/paper_coev/.tmp" XDG_CACHE_HOME="$PWD/paper_coev/.cache"
O=paper_coev/runs/bicoskill_v15_gpt
exec >> "$O/logs/probe.log" 2>&1
trap 'echo $? > "$O/logs/probe.exit"' EXIT
baselines/.venv-marl/bin/python -Bu -m paper_coev.coev_v15_gpt.diagnostic
