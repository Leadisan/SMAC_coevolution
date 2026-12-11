#!/bin/bash
set -eu
cd /home/ubuntu/yunpan/RSI-STAR/artifacts/dual_track_20261122/terran
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
while [ "$(find games/Confirm* -name result.json | wc -l)" -lt 600 ]; do
    if grep -q 'concurrent.futures.process._RemoteTraceback' confirmation.log; then exit 2; fi
    sleep 3
done
exec /home/ubuntu/yunpan/RSI-STAR/SMAC_skills/sc2_skill_adapter/.venv/bin/python -B attribution.py run > attribution.log 2>&1
