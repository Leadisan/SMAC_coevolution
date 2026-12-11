#!/bin/bash
# Work order #L-7, task 2: three hybrid (frozen G + ppo_s3_f/g22) configurations on sh1 games 1..600, one after the other.
cd "$(dirname "$0")/.."
PY=/home/ubuntu/yunpan/RSI-STAR/SMAC_skills/sc2_skill_adapter/.venv/bin/python
export PYTHONPATH=/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125:/home/ubuntu/yunpan/RSI-STAR
export TMPDIR=/home/ubuntu/yunpan/RSI-STAR/.tmp_rlv3 PYTHONDONTWRITEBYTECODE=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
W=rl_v3/runs/ppo_s3_f/g22/model.npz
TM="-m rl_v3.rollout --output {output} --weights $W --mode hybrid --hybrid-cfg '{cfg}' --manifest trials/manifests/sh1.json --start {first} --count {count} --group-size 1 --sample-seed 172"
for spec in "$@"; do
  name=${spec%%|*}; cfg=${spec#*|}
  echo "=== $name start $(date +%T) SC2=$(ls -l /proc/[0-9]*/exe 2>/dev/null | grep -c 'SC2_x64') free=$(df -BG /home/ubuntu/yunpan | awk 'NR==2{print $4}')"
  $PY trials/l7_slices.py run --root rl_v3/runs/hybrid_g22/$name --first 0 --count 600 --workers 15 --python $PY \
      --template "$(echo "$TM" | sed "s/{cfg}/$cfg/")" --manifest trials/manifests/sh1.json --reference trials/games/sh1/k_kiteafter > trials/logs/l7_$name.log 2>&1
  echo "=== $name exit=$? $(date +%T): $(grep -E 'slices complete|PROBLEM' trials/logs/l7_$name.log | tr '\n' ' ' | cut -c1-200)"
done
echo "chain done $(date +%T)"
