#!/bin/bash
# Work order #L-7, task 3: Zerg Schema-3 behaviour cloning of BEST_Z_EXPERT on GPU 1, then its two z_dev evaluations.
# Started only after zerg_rl/runs/demo_4k is complete (4,000 verified expert games).
TZ=/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129
S=/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125
SC2PY=/home/ubuntu/yunpan/RSI-STAR/SMAC_skills/sc2_skill_adapter/.venv/bin/python
TRAINPY=/home/ubuntu/yunpan/RSI-STAR/.venv-coevolution/bin/python
EXPERT='z_v1:base=clean,fm=on,fm_len=48,fm_moves=1,fm_thr=10.0'
export PYTHONPATH=/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125:/home/ubuntu/yunpan/RSI-STAR
export TMPDIR=/home/ubuntu/yunpan/RSI-STAR/.tmp_rlv3 PYTHONDONTWRITEBYTECODE=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
cd "$TZ"

# Wait for the expert collection: its chain must be done and its report must show all 4,000 games without problems.
DEMO=$TZ/zerg_rl/runs/demo_4k/summary.json
until grep -q 'chain done' "$S/trials/logs/l7_zerg_demo_chain.out" 2>/dev/null; do sleep 10; done
games=$(grep -o '"games": [0-9]*' "$DEMO" | grep -o '[0-9]*')
if [ "$games" != 4000 ] || grep -q '"position\|PROBLEM' "$DEMO"; then echo "collection incomplete ($games games): training not started"; exit 1; fi
echo "collection verified: $games games $(date +%T)"

mkdir -p zerg_rl/runs/bc_s3_h128

echo "=== bc_train start $(date +%T)"
CUDA_VISIBLE_DEVICES=1 "$TRAINPY" -m artifacts.tz90_20261129.zerg_rl.bc_train --shards zerg_rl/runs/demo_4k --hidden-dim 128 --epochs 24 \
    --batch-size 8 --lr 3e-4 --cosine-lr --value-coef 0.5 --move-weight 1.2 --device cuda --output zerg_rl/runs/bc_s3_h128/model.pt \
    > logs/l7_zerg_bc_train.log 2>&1
echo "=== bc_train exit=$? $(date +%T): $(ls zerg_rl/runs/bc_s3_h128/ | tr '\n' ' ')"
[ -f zerg_rl/runs/bc_s3_h128/model_best.npz ] || { echo "no model_best.npz: evaluations not started"; exit 1; }

W=$TZ/zerg_rl/runs/bc_s3_h128/model_best.npz
M=$TZ/manifests/z_dev.json
COMMON="--manifest $M --weights $W --greedy --purpose evaluation --start {first} --count {count} --output {output}"
echo "=== eval full_team start $(date +%T)"
"$SC2PY" "$S/trials/l7_slices.py" run --root $TZ/zerg_rl/runs/bc_s3_h128/eval_zdev_full_team --first 0 --count 300 --workers 15 --python "$SC2PY" \
    --episode-format '%05d_0' --manifest "$M" --template "-m artifacts.tz90_20261129.zerg_rl.rollout $COMMON --mode full_team" \
    > "$S/trials/logs/l7_zerg_eval_full_team.log" 2>&1
echo "=== eval full_team exit=$? $(date +%T): $(grep -E 'slices complete|PROBLEM' "$S/trials/logs/l7_zerg_eval_full_team.log" | tr '\n' ' ' | cut -c1-200)"
echo "=== eval hybrid start $(date +%T)"
"$SC2PY" "$S/trials/l7_slices.py" run --root $TZ/zerg_rl/runs/bc_s3_h128/eval_zdev_hybrid --first 0 --count 300 --workers 15 --python "$SC2PY" \
    --episode-format '%05d_0' --manifest "$M" --template "-m artifacts.tz90_20261129.zerg_rl.rollout $COMMON --mode hybrid --expert '$EXPERT' --hybrid-cfg 'hybrid_mode=search,length=64,moves=2,joint=1,threshold=8,beam=3'" \
    > "$S/trials/logs/l7_zerg_eval_hybrid.log" 2>&1
echo "=== eval hybrid exit=$? $(date +%T): $(grep -E 'slices complete|PROBLEM' "$S/trials/logs/l7_zerg_eval_hybrid.log" | tr '\n' ' ' | cut -c1-200)"
echo "chain done $(date +%T)"
