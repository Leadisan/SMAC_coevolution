set -eu
source paper_coev/p11/env.sh
for f in plan train;do
 until test -e "$R/logs/$f.exit";do sleep 8;done
 test "$(cat "$R/logs/$f.exit")" = 0
done
sha256sum -c --quiet "$R/score.sha256"
"$Q" -Bu "$F/audit.py" >"$R/logs/audit" 2>&1
"$Q" -Bu "$F/diversity.py" >"$R/logs/diversity" 2>&1 &
divpid=$!
bash "$F/run.sh" blind
"$Q" -Bu "$F/score.py" >"$R/logs/score" 2>&1
wait "$divpid"
echo 0 > "$R/logs/final.exit"
