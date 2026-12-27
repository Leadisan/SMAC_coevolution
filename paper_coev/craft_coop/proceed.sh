set -eu
source paper_coev/craft_coop/env.sh
planner() {
  env -u LD_LIBRARY_PATH -u JAX_PLATFORMS -u XLA_FLAGS http_proxy=http://127.0.0.1:7897 https_proxy=http://127.0.0.1:7897 HTTP_PROXY=http://127.0.0.1:7897 HTTPS_PROXY=http://127.0.0.1:7897 baselines/.venv-marl/bin/python -Bu "$M/plan.py" "$@"
}
workers() {
  mkdir -p "$R/$1"
  pids=()
  for i in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES="$i" taskset -c "$((i*11))-$((i*11+10))" "$P" -Bu "$M/worker.py" "$i" "$@" >"$R/$1/g$i.log" 2>&1 &
    pids+=("$!")
  done
  for p in "${pids[@]}";do wait "$p";done
}
date -Is
planner r1 precommit_choice
date -Is
workers joint
date -Is
planner feedback_choice
date -Is
workers feedback precommit
date -Is
echo done
