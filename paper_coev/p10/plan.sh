set -eu
source paper_coev/p10/env.sh
for m in core planner;do sha256sum -c --quiet "$R/$m.sha256";done
test ! -e "$R/sealed.json"
test ! -e "$R/logs/plan.exit"
rc=0
"$Q" -Bu "$F/coach.py" >> "$R/logs/plan" 2>&1 || rc=$?
echo $rc > "$R/logs/plan.exit"
exit $rc
