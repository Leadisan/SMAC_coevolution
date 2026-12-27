#!/usr/bin/env bash
set -euo pipefail
cd /home/ubuntu/yunpan/RSI-STAR
export PATH="/home/ubuntu/.local/bin:$PATH" PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 WANDB_MODE=disabled
export TMPDIR="$PWD/paper_coev/.tmp" XDG_CACHE_HOME="$PWD/paper_coev/.cache"
O=paper_coev/runs/bicoskill_v15_gpt
P=baselines/.venv-marl/bin/python
if [[ $1 == supervise ]]; then
  exec "$P" -Bu -m paper_coev.coev_v15_gpt.supervise >>"$O/logs/supervise.log" 2>&1
fi
name=$1
seed=$2
gpu=$3
port=$4
panel=${5:-blind_in_dist_300}
log="$O/logs/${name}_s${seed}"
if [[ $name == eval_panel ]]; then log="${log}_$panel"; fi
exec >>"$log.log" 2>&1
exec 9>"$log.lock"
flock -n 9 || exit 99
echo "[$(date -Is)] $$ $*"
echo "running $$" > "$log.exit"
trap 'echo $? > "$log.exit"' EXIT
"$P" -Bu -m paper_coev.coev_v15_gpt.run_v15 "$name" --seed "$seed" --workers 10 --device "cuda:$gpu" --port-offset "$port" --panel "$panel"
