set -eu
source paper_coev/craft_p5/env.sh
for phase in main unit;do
    while ! test -f "$W/logs/$phase.exit";do sleep 8;done
    test "$(cat "$W/logs/$phase.exit")" = 0
done
date -Is
bash "$V/verify.sh"
sha256sum -c "$W/analysis.sha256" >/dev/null
bash "$V/four.sh" held eval4.py &
p=$!
bash "$V/unit_four.sh" extra unit_eval.py &
q=$!
wait "$p"
wait "$q"
for phase in held extra;do
    for g in 0 1 2 3;do grep -q '^complete ' "$W/logs/$phase.$g.log";done
done
sha256sum -c "$W/analysis.sha256" >/dev/null
"$P" -Bu "$V/score5.py"
date -Is
