set -eu
source paper_coev/p11/env.sh
mode=$1
case "$mode" in
 dev) src=pairs;check="core";;
 train) src=train;check="core planner train";;
 blind) src=blind;check="core planner train score";test -f "$R/sealed.json";;
esac
for k in $check;do sha256sum -c --quiet "$R/$k.sha256";done
test ! -e "$R/logs/$mode.exit"
pids=()
for i in {0..8};do
 CUDA_VISIBLE_DEVICES=$((i%4)) "$Q" -Bu "$F/$src.py" "$i" >>"$R/logs/$mode.$i" 2>&1 &
 pids+=($!)
 sleep .5
done
rc=0
for p in "${pids[@]}";do wait "$p"||rc=1;done
echo "$rc" > "$R/logs/$mode.exit"
exit "$rc"
