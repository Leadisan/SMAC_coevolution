set -euo pipefail
source paper_coev/craft_p4/env.sh
sha256sum -c "$W/before.sha256" >/dev/null
test ! -e "$W/sealed.json"
test ! -e "$W/failed"
date -Is
bash "$V/four.sh" main queue4.py &
p1=$!
bash "$V/coach.sh" coach >"$W/logs/plan.log" 2>&1 &
p2=$!
rc=0
wait "$p1" || rc=1
wait "$p2" || rc=1
date -Is
exit "$rc"
