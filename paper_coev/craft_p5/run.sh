set -euo pipefail
source paper_coev/craft_p5/env.sh
for part in warm initial before; do sha256sum -c "$W/$part.sha256" >/dev/null;done
test ! -e "$W/sealed.json"
date -Is
bash "$V/four.sh" main queue4.py &
p1=$!
bash "$V/coach.sh" coach >"$W/logs/plan.log" 2>&1 &
p2=$!
rc=0
wait "$p1" || rc=1
wait "$p2" || rc=1
date -Is
echo "$rc" >"$W/logs/main.exit"
exit "$rc"
