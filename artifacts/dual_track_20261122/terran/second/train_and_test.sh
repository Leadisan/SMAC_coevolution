#!/bin/bash
set -eu
cd /home/ubuntu/yunpan/RSI-STAR/artifacts/dual_track_20261122/terran
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
runner=/home/ubuntu/yunpan/RSI-STAR/SMAC_skills/sc2_skill_adapter/.venv/bin/python
"$runner" -B second/round2.py dev 2 > second/development.log 2>&1
if [ -e attribution_rows.json ]; then workers=5; else workers=3; fi
"$runner" -B second/round2.py fresh "$workers" > second/fresh.log 2>&1
