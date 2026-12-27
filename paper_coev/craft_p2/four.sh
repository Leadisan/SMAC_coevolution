set -eu
source paper_coev/craft_p2/env.sh
label=$1
prog=$2
shift 2
mkdir -p "$O/$label"
pids=()
for i in 0 1 2 3;do
 CUDA_VISIBLE_DEVICES="$i" taskset -c "$((i*11))-$((i*11+10))" "$P" -Bu "$D/$prog" "$i" "$@" >"$O/$label/g$i.log" 2>&1 &
 pids+=("$!")
done
for p in "${pids[@]}";do wait "$p";done
# Opt in only for this experiment's GPT-enabled run. The sequential entry point
# subsequently verifies each recorded plan, without making another call.
if [[ "$prog" == train2.py && -e "$O/logs/parallel-$label.enabled" ]]; then
  source "$D/setup.sh"
  env -u LD_LIBRARY_PATH -u JAX_PLATFORMS -u XLA_FLAGS baselines/.venv-marl/bin/python -Bu "$D/parallel_next.py" "$label" >>"$O/logs/next-$label.log" 2>&1
  mv "$O/logs/parallel-$label.enabled" "$O/logs/parallel-$label.done"
fi
