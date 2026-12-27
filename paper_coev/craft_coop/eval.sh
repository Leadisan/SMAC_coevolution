set -eu
source paper_coev/craft_coop/env.sh
if ! grep -qx done "$R/progress.log";then echo 'not done';exit 1;fi
"$P" -B "$M/verify.py"
mkdir -p "$R/test_logs"
pids=()
for i in 0 1 2 3;do
  CUDA_VISIBLE_DEVICES="$i" taskset -c "$((i*11))-$((i*11+10))" "$P" -Bu "$M/testpanel.py" "$i" >"$R/test_logs/g$i.log" 2>&1 &
  pids+=("$!")
done
for p in "${pids[@]}";do wait "$p";done
"$P" -Bu "$M/score.py"
