#!/bin/bash
set -euo pipefail
cd /home/ubuntu/yunpan/RSI-STAR
export PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR=$PWD/paper_coev/.tmp XDG_CACHE_HOME=$PWD/paper_coev/.cache
export PATH="/home/ubuntu/.local/bin:$PATH"
O=paper_coev/runs/bicoskill_v9_1m_s2100
exec 8>"$O/main.lock"
flock -n 8 || exit 9
exec >>"$O/main.log" 2>&1
P=baselines/.venv-marl/bin/python
date -Is
echo $$ >"$O/main.pid"
echo running >"$O/main.exit"
$P -Bu -m paper_coev.coev_v9.progress --watch &
watcher=$!
finish_status(){
    local code=$?
    echo "$code" >"$O/main.exit"
    kill "$watcher" 2>/dev/null || true
    wait "$watcher" 2>/dev/null || true
    $P -Bu -m paper_coev.coev_v9.progress
    date -Is
}
trap finish_status EXIT
$P -Bu -m paper_coev.coev_v9.main
$P -Bu -m paper_coev.coev_v9.report
