set -euo pipefail
source paper_coev/craft_p6/env.sh
until test -e "$W/logs/main.exit";do sleep 10;done
test "$(cat "$W/logs/main.exit")" = 0
bash "$V/verify.sh" > "$W/logs/audit.log" 2>&1
bash "$V/four.sh" held eval4.py
echo 0 > "$W/logs/held.exit"
"$P" -Bu "$V/score6.py" >"$W/logs/score.log" 2>&1 &
proc=$!
bash "$V/four.sh" replay replay6.py
wait "$proc"
echo 0 > "$W/logs/final.exit"
