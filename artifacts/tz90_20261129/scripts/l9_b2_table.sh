#!/bin/bash
# Work order #L-9, phase B2: the 600-game four-cell paired table of the Zerg BC arms (reuses L-8's table script unchanged).
# The base BC's z_dev games (L-7, played read-only) are linked next to the new z_dev2 games, so bc_s3_h128 is one arm of 600.
set -u
L9=/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129/scripts
source $L9/l9_env.sh
R=$L9_S/rl_v4/runs/l9_bc_zerg
mkdir -p $R/base_bc_s3_h128
[ -e $R/base_bc_s3_h128/eval_z_dev ] || ln -s $L9_TZ/zerg_rl/runs/bc_s3_h128/eval_zdev_full_team $R/base_bc_s3_h128/eval_z_dev
$SC2PY $L9/l8_z600_table.py --base runs:incumbent --out $L9_STATE/parts/b2_zerg_table.md \
  "BEST_Z_EXPERT=runs:z_v1_clean_fm48" "bc_s3_h128=root:$R/base_bc_s3_h128/eval_{split}" \
  "wins_only=root:$R/wins_only/eval_{split}" "lw025=root:$R/lw025/eval_{split}"
echo "b2 table exit=$?"
$SC2PY $L9/l9_b2_pairs.py $L9_STATE/parts/b2_zerg_table.md "wins_only=root:$R/wins_only/eval_{split}" "lw025=root:$R/lw025/eval_{split}"
echo "b2 pairs exit=$?"
