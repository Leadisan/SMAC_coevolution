set -euo pipefail
source paper_coev/craft_p3/env.sh
sha256sum -c "$W/before.sha256"
sha256sum -c "$W/planner.sha256"
for g in {0..3}; do grep -q '^complete ' "$W/logs/foundation.$g.log"; done
coach_p3(){ bash "$V/coach.sh" "$@" >>"$W/logs/plan-$1.log" 2>&1; }
coach_p3 open
bash "$V/four.sh" scheduled train3.py open1 open2 open3 open4 yoked1
coach_p3 full2
bash "$V/four.sh" after2 train3.py full2 yoked2
coach_p3 full3
bash "$V/four.sh" after3 train3.py full3 yoked3
coach_p3 full4 late4
bash "$V/four.sh" after4 train3.py full4 yoked4 late4
date -Is
