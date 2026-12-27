set -eu
source paper_coev/p9/env.sh smac
sha256sum -c --quiet "$W/base.sha256"
pids=()
for i in 0 1 2 3;do
 (source "$V/env.sh" craft; export CUDA_VISIBLE_DEVICES=$i; taskset -c "$((i*11))-$((i*11+10))" "$P" -Bu "$V/craft/warm.py" "$i") >"$W/craft/logs/warm.$i" 2>&1 &
 pids+=($!)
done
for i in 0 1 2; do
 CUDA_VISIBLE_DEVICES=$i "$Q" -Bu "$V/smac/base.py" "$i" >"$W/smac/logs/base.$i" 2>&1 &
 pids+=($!)
done
rc=0
for p in "${pids[@]}";do wait "$p"||rc=1;done
echo $rc > "$W/logs/base.exit";exit "$rc"
