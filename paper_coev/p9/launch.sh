set -eu
dom=$1
phase=$2
source paper_coev/p9/env.sh "$dom"
for f in base planner "$dom"; do sha256sum -c --quiet "$W/$f.sha256";done
test "$(cat "$W/logs/base.exit")" = 0
if test "$phase" = train; then test ! -e "$W/$dom/sealed.json";else test -e "$W/$dom/sealed.json";sha256sum -c --quiet "$W/analysis.sha256";fi
lanes=9;python=$Q
if test "$dom" = craft;then lanes=4;python=$P;fi
ids=()
for ((i=0;i<lanes;i++));do
 CUDA_VISIBLE_DEVICES=$((i%4)) "$python" -Bu "$V/$dom/$phase.py" "$i" >>"$W/$dom/logs/$phase.$i" 2>&1 &
 ids+=($!)
 sleep 0.35
done
rc=0
for pid in "${ids[@]}";do wait "$pid"||rc=1;done
echo "$rc" > "$W/$dom/logs/$phase.exit"
exit "$rc"
