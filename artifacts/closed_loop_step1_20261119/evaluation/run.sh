#!/usr/bin/env bash
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=../../../SMAC_skills/sc2_skill_adapter/.venv/bin/python
for kind in control revised; do
  for seed in 171 172 173; do
    while [ ! -s "../learning/$kind/seed-$seed/summary.json" ]; do sleep 2; done
  done
  test -s "checkpoints_$kind.json" || "$py" evaluate.py checkpoint "$kind"
done
"$py" evaluate.py batch development all
"$py" audit.py development
while [ ! -s ../model/deploy/frozen.json ]; do sleep 2; done
"$py" evaluate.py batch fresh all
"$py" audit.py fresh
"$py" seal.py
