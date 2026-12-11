#!/bin/bash
# Work order #L-7, task 3: z_v2 screening on z_dev (three arms), then the best one on z_dev2; all through run_eval.py.
TZ=/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129
PY=/home/ubuntu/yunpan/RSI-STAR/SMAC_skills/sc2_skill_adapter/.venv/bin/python
cd "$TZ"
export TMPDIR=/home/ubuntu/yunpan/RSI-STAR/.tmp_tz90 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/home/ubuntu/yunpan/RSI-STAR
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
arm() { echo "=== $3 start $(date +%T) SC2=$(ls -l /proc/[0-9]*/exe 2>/dev/null | grep -c SC2_x64)"
  $PY run_eval.py --race zerg --split "$1" --arm "$2" --out-tag "$3" --workers 16 --compare-to incumbent > "logs/l7_zerg_$1_$3.log" 2>&1
  echo "=== $3 exit=$? $(date +%T): $(grep '^SUMMARY' logs/l7_zerg_$1_$3.log | cut -c21-200)"; }
arm z_dev 'z_v2:base=hybrid_open,fm=off' z_v2_hyb_nofm
arm z_dev 'z_v2:base=hybrid_open,fm=on,fm_len=64,fm_moves=2,fm_thr=8,beam=3' z_v2_hyb_fm8
arm z_dev 'z_v2:base=hybrid_open,fm=on,fm_len=64,fm_moves=3,fm_thr=4,beam=3' z_v2_hyb_fm4
[ -n "$1" ] && arm z_dev2 "$1" "$2"
echo "chain done $(date +%T)"
