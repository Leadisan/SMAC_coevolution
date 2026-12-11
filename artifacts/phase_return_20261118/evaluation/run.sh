#!/usr/bin/env bash
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
study="$(dirname "$here")"
native_python="$(cd "$study/../.." && pwd)/SMAC_skills/sc2_skill_adapter/.venv/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for kind in control revised; do
  for seed in 171 172 173; do
    while [ ! -f "$study/learning/$kind/seed-$seed/summary.json" ]; do sleep 2; done
  done
  if [ ! -e "$here/checkpoints_$kind.json" ]; then
    "$native_python" "$here/evaluate.py" freeze-checkpoints "$kind"
  fi
done
for split in development fresh; do
  if [ "$split" = fresh ]; then
    while [ ! -f "$study/model/deploy/frozen.json" ]; do sleep 2; done
  fi
  "$native_python" -u "$here/evaluate.py" batch "$split" --workers 18
  if [ ! -e "$here/${split}_audit.json" ]; then "$native_python" "$here/audit.py" "$split"; fi
  if [ ! -e "$here/${split}_cards.json" ]; then "$native_python" "$here/cards.py" "$split"; fi
  if [ ! -e "$here/${split}_rates.json" ]; then "$native_python" "$here/rates.py" "$split"; fi
done
