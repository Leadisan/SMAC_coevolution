set -eu
source paper_coev/craft_p6/env.sh
sha256sum -c "$W/gate_analysis.sha256" >/dev/null
export XLA_PYTHON_CLIENT_MEM_FRACTION=.15
ids=()
for g in 0 1 2 3;do
 CUDA_VISIBLE_DEVICES=$g taskset -c "$((g*11))-$((g*11+10))" "$P" -Bu "$V/gates6.py" "$g" > "$W/logs/gates.$g.log" 2>&1 &
 ids+=($!)
done
rc=0
for i in "${ids[@]}";do wait "$i" || rc=1;done
test "$rc" = 0
until test -f "$W/logs/held.exit";do sleep 8;done
"$P" -Bu "$V/gates6.py" score
echo 0 >"$W/logs/gates.exit"
