#!/bin/bash
set -eu
cd /home/ubuntu/yunpan/RSI-STAR/artifacts/dual_track_20261122/terran
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec /home/ubuntu/yunpan/RSI-STAR/SMAC_skills/sc2_skill_adapter/.venv/bin/python -B experiment.py Dev relay_open,relay_guard 5 > dev_relay.log 2>&1
