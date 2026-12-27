set -euo pipefail
source paper_coev/craft_p4/env.sh
for g in 0 1 2 3; do
    grep -q '^complete ' "$W/logs/main.$g.log"
done
grep -q '^complete ' "$W/logs/plan.log"
bash "$V/verify.sh"
sha256sum -c "$W/before.sha256" > /dev/null
sha256sum -c "$W/analysis.sha256" > /dev/null
bash "$V/four.sh" held eval4.py
for g in 0 1 2 3; do
    grep -q '^complete ' "$W/logs/held.$g.log"
done
"$P" -Bu "$V/score4.py"
date -Is
