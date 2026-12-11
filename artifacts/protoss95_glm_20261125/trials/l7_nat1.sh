#!/bin/bash
# Work order #L-7, task 2: the two pre-registered arms on nat1 games 1..1000, one after the other, each once.
cd "$(dirname "$0")/.."
PY=/home/ubuntu/yunpan/RSI-STAR/SMAC_skills/sc2_skill_adapter/.venv/bin/python
export PYTHONPATH=/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125:/home/ubuntu/yunpan/RSI-STAR
export TMPDIR=/home/ubuntu/yunpan/RSI-STAR/.tmp_rlv3 PYTHONDONTWRITEBYTECODE=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
W=rl_v3/runs/ppo_s3_f/g22/model.npz
M=/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/trials/manifests/nat1.json
NEURAL="-m rl_v3.rollout --output {output} --weights $W --mode combat_after_muster --greedy --manifest $M --start {first} --count {count} --group-size 1 --sample-seed 172"
HYBRID="-m rl_v3.rollout --output {output} --weights $W --mode hybrid --hybrid-cfg '{cfg}' --manifest $M --start {first} --count {count} --group-size 1 --sample-seed 172"
$PY trials/l7_slices.py run --root rl_v3/runs/hybrid_g22/nat1_g22_neural --first 0 --count 1000 --workers 15 --python $PY --template "$NEURAL" --manifest "$M" --reference trials/games/nat1/k_kiteafter > trials/logs/l7_nat1_g22_neural.log 2>&1
echo "=== nat1_g22_neural exit=$? $(date '+%T'): $(grep -E 'slices complete|PROBLEM' trials/logs/l7_nat1_g22_neural.log | tr '\n' ' ' | cut -c1-200)"
$PY trials/l7_slices.py run --root rl_v3/runs/hybrid_g22/nat1_H1 --first 0 --count 1000 --workers 15 --python $PY --template "$(echo "$HYBRID" | sed "s/{cfg}/hybrid_mode=search,length=64,moves=0,joint=0,threshold=0,nn_bias=0,top2=off/")" --manifest "$M" --reference trials/games/nat1/k_kiteafter > trials/logs/l7_nat1_H1.log 2>&1
echo "=== nat1_H1 exit=$? $(date '+%T'): $(grep -E 'slices complete|PROBLEM' trials/logs/l7_nat1_H1.log | tr '\n' ' ' | cut -c1-200)"
echo "chain done $(date +%T)"
