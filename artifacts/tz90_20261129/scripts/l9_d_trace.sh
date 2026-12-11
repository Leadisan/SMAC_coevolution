#!/bin/bash
# Work order #L-9, phase D: reproduce the slim per-beat traces of the strongest Terran policy on t_dev + t_dev2 with the
# existing run_eval.py (--trace, warm engine, 20 processes) and compare every game with the historical records.
set -u
L9=/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129/scripts
source $L9/l9_env.sh
ARM='t_v2:medfix=conflict_only,spreadfix=intercept,fm=off'
cd $L9_TZ
for split in t_dev t_dev2; do
  echo "=== trace $split $(date +%T) SC2=$(l9_sc2)"
  $SC2PY run_eval.py --race terran --split $split --arm "$ARM" --workers 20 --trace --out-tag l9_audit_t_v2_conf_nofm --compare-to t_v2_conf_nofm 2>&1 | grep -E "^\[|SUMMARY|Error|Traceback" | cut -c1-300
  echo "=== trace $split exit=${PIPESTATUS[0]} $(date +%T)"
done
echo "d traces done $(date +%T)"
