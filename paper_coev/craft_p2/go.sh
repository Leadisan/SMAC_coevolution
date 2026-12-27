set -euo pipefail
source paper_coev/craft_p2/setup.sh
planner(){
 env -u LD_LIBRARY_PATH -u JAX_PLATFORMS -u XLA_FLAGS baselines/.venv-marl/bin/python -Bu "$D/upper2.py" "$1" >> "$O/logs/$1.log" 2>&1
}
sha256sum -c "$O/before_base.sha256"
for n in {22101..22116};do test -s "$O/$n/base.json";done
planner open
for g in {0..3};do grep -q '^complete ' "$O/basefix/g$g.log";done
bash "$D/four.sh" openrun train2.py open1 open2 open3 open4
planner full2
bash "$D/four.sh" mid2 train2.py full2 route2 need2
planner full3
bash "$D/four.sh" mid3 train2.py full3 route3 need3
planner full4
planner late4
bash "$D/four.sh" mid4 train2.py full4 route4 need4 late4
date -Is
