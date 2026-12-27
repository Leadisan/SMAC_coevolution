set -euo pipefail
source paper_coev/craft_p5/env.sh
export XLA_PYTHON_CLIENT_MEM_FRACTION=.12
label=$1
prog=$2
shift 2
pids=()
for i in 0 1 2 3;do
 CUDA_VISIBLE_DEVICES="$i" taskset -c "$((i*11))-$((i*11+10))" "$P" -Bu "$V/$prog" "$i" "$@" >"$W/logs/$label.$i.log" 2>&1 &
 pids+=("$!")
done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1;done
exit "$rc"
