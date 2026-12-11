#!/usr/bin/env bash
set -eu
study_dir="$(cd "$(dirname "$0")/.." && pwd)"
eval_dir="$study_dir/eval"
project_dir="$(cd "$study_dir/../.." && pwd)"
native_python="$project_dir/SMAC_skills/sc2_skill_adapter/.venv/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for kind in control revised; do
  for seed in 171 172 173; do
    while [ ! -f "$study_dir/learning/$kind/seed-$seed/summary.json" ]; do sleep 3; done
  done
  if [ ! -f "$eval_dir/checkpoints_$kind.json" ]; then
    "$native_python" "$eval_dir/evaluate.py" freeze-checkpoints "$kind"
  fi
done
"$native_python" "$eval_dir/evaluate.py" batch development --workers 16
if [ ! -f "$eval_dir/development_audit.json" ]; then "$native_python" "$eval_dir/audit.py" development; fi
if [ ! -f "$eval_dir/development_cards.json" ]; then "$native_python" "$eval_dir/cards.py" development; fi
while [ ! -f "$study_dir/model/deploy/frozen.json" ]; do sleep 2; done
"$native_python" "$eval_dir/evaluate.py" batch fresh --workers 18
if [ ! -f "$eval_dir/fresh_audit.json" ]; then "$native_python" "$eval_dir/audit.py" fresh; fi
if [ ! -f "$eval_dir/fresh_cards.json" ]; then "$native_python" "$eval_dir/cards.py" fresh; fi
