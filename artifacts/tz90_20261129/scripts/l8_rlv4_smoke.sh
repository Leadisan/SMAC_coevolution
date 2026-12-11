#!/bin/bash
# Work order #L-8, phase B pre-flight: rl_v4 (G-7) on real SC2 before Round 1 is entrusted to it.
# One SC2 process at a time, serial; outputs stay inside rl_v4/runs/l8_smoke (rl_v4's own path rule).
#  1. K=0, rnd=0, greedy, z_dev games 1..10 through rl_v4.rollout, compared with the stored zerg_rl greedy records.
#  2. K=0 training path: 2 openings x 2 members (stochastic) -> one epoch of PPO, plain and with RND 0.05.
#  3. K=4 path: initialisation from the BC base -> 2 openings x 4 members round_robin -> one epoch of Latent-PPO
#     -> greedy evaluation of the updated model with fixed z=0..3.
# SKIP_ZERODIFF=1 reuses the evidence of step 1 that an earlier run left under rl_v4/runs/l8_smoke_zerodiff.
# Training-purpose collection goes through scripts/l8_rlv4_collect.py: the SC2 interpreter has no torch, and
# rl_v4.rollout --purpose training imports rl_v4.data -> rl_v3.data -> torch (see that file).
set -u
L8=/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129/scripts
source $L8/l8_env.sh
S=$L8_RS/artifacts/protoss95_glm_20261125
TZ90=$L8_RS/artifacts/tz90_20261129
OUT=$S/rl_v4/runs/l8_smoke
KEEP=$S/rl_v4/runs/l8_smoke_zerodiff
BC=$TZ90/zerg_rl/runs/bc_s3_h128
M=$TZ90/manifests/z_ppo_train_12k.json
cd $S
COLLECT="$SC2PY $L8/l8_rlv4_collect.py --race zerg"
TRAIN="$TRAINPY -m rl_v4.ppo_train --race zerg"
TRAIN_K0="$TRAINPY $L8/l8_rlv4_train.py --race zerg"     # K=0 only: replay tolerance 2e-5 instead of the delivered 1e-6 (see that file)
COMMON="--epochs 1 --batch-size 2 --lr 5e-5 --entropy-coef 0.005 --device cuda --seed 101"
step() { echo "=== $1 $(date +%T) SC2=$(l8_sc2)"; }
present() { [ -f "$1" ] && echo checkpoint=ok || echo checkpoint=MISSING; }

rm -rf $OUT; mkdir -p $OUT
if [ "${SKIP_ZERODIFF:-0}" = 1 ] && [ -d $KEEP/zerodiff_zdev10 ]; then
  cp -rp $KEEP/zerodiff_zdev10 $OUT/; cp -p $KEEP.log $OUT/zerodiff.log 2>/dev/null
  echo "=== 1 K=0 greedy z_dev 1..10: kept from the earlier run"
else
  step "1 K=0 greedy z_dev 1..10"
  env CUDA_VISIBLE_DEVICES= $SC2PY -m rl_v4.rollout --race zerg --weights $BC/model_best.npz --manifest $TZ90/manifests/z_dev.json --start 0 --count 10 \
      --group-size 1 --greedy --purpose evaluation --output $OUT/zerodiff_zdev10 > $OUT/zerodiff.log 2>&1
  echo "exit=$?"
  rm -rf $KEEP; mkdir -p $KEEP; cp -rp $OUT/zerodiff_zdev10 $KEEP/; cp -p $OUT/zerodiff.log $KEEP.log
fi
$SC2PY - <<EOF
import json
from pathlib import Path
new, old = Path('$OUT/zerodiff_zdev10'), Path('$TZ90/zerg_rl/runs/bc_s3_h128/eval_zdev_full_team/w00')
same = diff = 0
for position in range(10):
    a = next(new.glob('%05d_*/result.json' % position)); b = old / ('%05d_0' % position) / 'result.json'
    x, y = json.loads(a.read_text()), json.loads(b.read_text())
    ok = x['actions_sha256'] == y['actions_sha256'] and x['sc2_seed'] == y['sc2_seed'] and x['initial_state_sha256'] == y['initial_state_sha256']
    same += ok; diff += not ok
    print('  game %d: %s (rl_v4 %s, zerg_rl %s)' % (position + 1, 'IDENTICAL' if ok else 'DIFFERENT', x['outcome'], y['outcome']))
print('zero-diff smoke: %d identical, %d different of 10' % (same, diff))
EOF

step "2a K=0 collect 2 openings x 2"
env CUDA_VISIBLE_DEVICES= $COLLECT --weights $BC/model_best.npz --manifest $M --start 11990 --count 2 \
    --group-size 2 --sample-seed 801 --purpose training --output $OUT/k0_collect > $OUT/k0_collect.log 2>&1
echo "exit=$? games=$(ls -d $OUT/k0_collect/[0-9]* 2>/dev/null | wc -l)"

step "2b K=0 PPO one epoch (group baseline 0.5)"
env CUDA_VISIBLE_DEVICES=0 $TRAIN_K0 --checkpoint $BC/model_best.pt --shards $OUT/k0_collect --output $OUT/k0_plain.pt \
    $COMMON --group-baseline 0.5 > $OUT/k0_plain.log 2>&1
echo "exit=$? $(grep -c '"epoch"' $OUT/k0_plain.log) epoch row(s) $(present $OUT/k0_plain.npz)"

step "2c K=0 PPO+RND one epoch (rnd 0.05, group baseline 0.5)"
env CUDA_VISIBLE_DEVICES=0 $TRAIN_K0 --checkpoint $BC/model_best.pt --shards $OUT/k0_collect --output $OUT/k0_rnd.pt \
    $COMMON --group-baseline 0.5 --rnd-coef 0.05 > $OUT/k0_rnd.log 2>&1
echo "exit=$? $(grep -c '"epoch"' $OUT/k0_rnd.log) epoch row(s) $(present $OUT/k0_rnd.npz)"

step "3a K=4 initialisation from the BC base"
env CUDA_VISIBLE_DEVICES=0 $TRAIN --init-checkpoint $BC/model_best.pt --num-latents 4 --latent-init-scale 0.05 --seed 101 \
    --output $OUT/k4_init.pt --device cuda > $OUT/k4_init.log 2>&1
echo "exit=$? $(present $OUT/k4_init.npz)"

step "3b K=4 collect 2 openings x 4 round_robin"
env CUDA_VISIBLE_DEVICES= $COLLECT --weights $OUT/k4_init.npz --manifest $M --start 11992 --count 2 \
    --group-size 4 --latent-policy round_robin --sample-seed 801 --purpose training --output $OUT/k4_collect > $OUT/k4_collect.log 2>&1
echo "exit=$? games=$(ls -d $OUT/k4_collect/[0-9]* 2>/dev/null | wc -l) z=[$(grep -ho '"initial_latent_z": [0-9]*' $OUT/k4_collect/[0-9]*/result.json 2>/dev/null | grep -o '[0-9]*' | tr '\n' ' ')]"

step "3c K=4 Latent-PPO one epoch (group baseline 0.5)"
env CUDA_VISIBLE_DEVICES=0 $TRAIN --checkpoint $OUT/k4_init.pt --shards $OUT/k4_collect --output $OUT/k4_next.pt \
    $COMMON --group-baseline 0.5 > $OUT/k4_next.log 2>&1
echo "exit=$? $(grep -c '"epoch"' $OUT/k4_next.log) epoch row(s) $(present $OUT/k4_next.npz)"

step "3d K=4 greedy evaluation of the updated model, fixed z=0..3, z_dev games 1..2"
for z in 0 1 2 3; do
  env CUDA_VISIBLE_DEVICES= $SC2PY -m rl_v4.rollout --race zerg --weights $OUT/k4_next.npz --manifest $TZ90/manifests/z_dev.json --start 0 --count 2 \
      --group-size 1 --greedy --purpose evaluation --latent-policy fixed:$z --output $OUT/k4_eval_z$z > $OUT/k4_eval_z$z.log 2>&1
  echo "  z=$z exit=$? outcomes=[$(grep -ho '"outcome": "[a-z]*"' $OUT/k4_eval_z$z/[0-9]*/result.json 2>/dev/null | cut -d'"' -f4 | tr '\n' ' ')]"
done
echo "smoke chain done $(date +%T) SC2=$(l8_sc2)"
