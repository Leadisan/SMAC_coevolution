#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/yunpan/RSI-STAR
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD/paper_coev/.tmp" XDG_CACHE_HOME="$PWD/paper_coev/.cache"
O=paper_coev/runs/bicoskill_v15_gpt
exec >> "$O/logs/first_result.log" 2>&1
for seed in 8100 8200 8300; do
  until [[ -f "$O/seed_$seed/diagnostic_r1/phase_a_summary.json" ]]; do
    if [[ -f "$O/sealed.json" ]]; then exit 1; fi
    sleep 25
  done
  baselines/.venv-marl/bin/python -Bu -m paper_coev.coev_v15_gpt.first_result
  echo "$(date -Is) updated dev report for $seed"
done
