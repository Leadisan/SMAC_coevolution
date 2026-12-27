set -euo pipefail
source paper_coev/craft_p5/env.sh
sha256sum -c "$W/units.sha256" >/dev/null
bash "$V/unit_coach.sh" >"$W/logs/units_plan.log" 2>&1 &
p=$!
bash "$V/unit_four.sh" unit unit_train.py &
q=$!
rc=0
wait "$p" || rc=1
wait "$q" || rc=1
echo "$rc" >"$W/logs/unit.exit"
exit "$rc"
