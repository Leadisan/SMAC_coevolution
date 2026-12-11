#!/bin/bash
set -eu
cd /home/ubuntu/yunpan/RSI-STAR/artifacts/dual_track_20261122/terran
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
while [ "$(find games/Test* -name result.json | wc -l)" -lt 96 ]; do
    if grep -q 'Traceback (most recent call last)' formal.log; then exit 2; fi
    sleep 2
done
exec /home/ubuntu/yunpan/RSI-STAR/SMAC_skills/sc2_skill_adapter/.venv/bin/python -B confirmation.py > confirmation.log 2>&1
