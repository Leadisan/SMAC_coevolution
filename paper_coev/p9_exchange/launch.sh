#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
V=paper_coev/p9_exchange
O=paper_coev/runs/p9_exchange
Q=baselines/.venv-marl/bin/python
L="$O/logs"
mkdir -p "$L"
exec 7>"$L/launch.lock"
flock -n 7 || exit 77
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum --quiet -c "$O/train.sha256" "$O/score.sha256"
date -Is
nvidia-smi --query-gpu=index,name,memory.used --format=csv
function run_phase() {
    local domain=$1 phase=$2 lanes=$3 lane pid rc=0
    local -a jobs=()
    for ((lane=0;lane<lanes;lane++));do
        CUDA_VISIBLE_DEVICES=$((lane%4)) bash "$V/$domain/run.sh" "$phase" "$lane" "$lanes" >>"$L/$domain.$phase.$lane" 2>&1 &
        jobs+=($!)
        echo "$(date -Is) $domain $phase lane=$lane pid=$! gpu=$((lane%4))"
        sleep .35
    done
    for pid in "${jobs[@]}";do wait "$pid" || rc=1; done
    echo "$rc" >"$L/$domain.$phase.exit"
    echo "$(date -Is) $domain $phase exit=$rc"
    return "$rc"
}
function run_experiment() {
    run_phase "$1" train "$2" || return 1
    run_phase "$1" eval "$2" || return 1
    sha256sum --quiet -c "$O/score.sha256" || return 1
    "$Q" -Bu "$V/score.py" "$1" >"$L/$1.score" 2>&1 || return 1
    "$Q" -Bu "$V/score.py" "$1" --recheck >>"$L/$1.score" 2>&1 || return 1
    echo "verified $(date -Is)" >"$L/$1.done"
}
run_experiment smac 9 & a=$!
run_experiment craft 4 & b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
date -Is
echo "$rc" >"$L/exit"
exit "$rc"
