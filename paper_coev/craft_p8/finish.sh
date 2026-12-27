set -euo pipefail
source paper_coev/craft_p8/env.sh
for p in warm coach main;do
 until test -e "$W/logs/$p.exit";do sleep 8;done
 test "$(cat "$W/logs/$p.exit")" = 0
done
bash "$V/verify.sh" >"$W/logs/audit.log" 2>&1
bash "$V/four.sh" held eval7.py
echo 0 > "$W/logs/held.exit"
"$P" -Bu "$V/score7.py" > "$W/logs/score.log" 2>&1
echo 0 > "$W/logs/final.exit"
