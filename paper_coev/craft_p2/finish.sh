set -euo pipefail
source paper_coev/craft_p2/env.sh
for f in basefix openrun mid2 mid3 mid4;do
 for g in {0..3};do grep -q '^complete' "$O/$f/g$g.log";done
done
JAX_PLATFORMS=cpu "$P" -Bu "$D/audit_plans.py"
JAX_PLATFORMS=cpu "$P" -Bu "$D/seal2.py"
bash "$D/four.sh" held_run evaluation.py
JAX_PLATFORMS=cpu "$P" -Bu "$D/seal2.py"
JAX_PLATFORMS=cpu "$P" -Bu "$D/score2.py"
JAX_PLATFORMS=cpu "$P" -Bu "$D/figure2.py"
date -Is
