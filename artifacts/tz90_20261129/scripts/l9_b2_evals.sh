#!/bin/bash
# Work order #L-9, phase B2: the greedy evaluations of the Zerg BC arms, one after another (20 SC2 processes each).
# Exits non-zero when an evaluation fails (the driver then records the step as failed); the other evaluations still run.
set -u
L9=/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129/scripts
source $L9/l9_env.sh
R=$L9_S/rl_v4/runs/l9_bc_zerg
fail=0
ev() {
  echo "=== eval $1 $3 $(date +%T) SC2=$(l9_sc2)"
  if ! $SC2PY $L9/l9_eval.py --race zerg --weights "$2" --manifest "$L9_TZ/manifests/$3.json" --start 0 --count 300 --out "$R/$1/eval_$3"; then
    echo "=== eval $1 $3 FAILED ($?)"; fail=1
  fi
}
ev wins_only   $R/wins_only/model_best.npz   z_dev
ev wins_only   $R/wins_only/model_best.npz   z_dev2
ev lw025       $R/lw025/model_best.npz       z_dev
ev lw025       $R/lw025/model_best.npz       z_dev2
echo "b2 evals done $(date +%T), failures: $fail"
exit $fail
