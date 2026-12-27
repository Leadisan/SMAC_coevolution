#!/bin/bash
set -euo pipefail
cd /home/ubuntu/yunpan/RSI-STAR
export PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR=$PWD/paper_coev/.tmp XDG_CACHE_HOME=$PWD/paper_coev/.cache
O=paper_coev/runs/bicoskill_v9_1m_s2100
D=$O/replicas/s$1
mkdir -p "$D"
exec 9>"$D/stage1.lock"
flock -n 9 || exit 9
exec >>"$D/stage1.log" 2>&1
trap 'echo $? >"$D/stage1.exit"' EXIT
date -Is
echo $$ >"$D/stage1.pid"
sha256sum -c "$O/stage1.sha256"
sha256sum -c "$O/replicas.sha256"
baselines/.venv-marl/bin/python -Bu -m paper_coev.coev_v9.replicas "$@"
date -Is
