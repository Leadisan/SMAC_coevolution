set -eu
dom=$1
source paper_coev/p9/env.sh smac
for f in plan train;do
 until test -e "$W/$dom/logs/$f.exit";do sleep 8;done
 test "$(cat "$W/$dom/logs/$f.exit")" = 0
done
sha256sum -c --quiet "$W/analysis.sha256"
"$Q" -Bu "$V/seal.py" "$dom" >"$W/$dom/logs/audit" 2>&1
bash "$V/launch.sh" "$dom" blind
"$Q" -Bu "$V/score.py" "$dom" >"$W/$dom/logs/score" 2>&1
echo 0 >"$W/$dom/logs/final.exit"
