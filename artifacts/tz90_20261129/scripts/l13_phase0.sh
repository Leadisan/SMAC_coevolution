#!/bin/bash
# Work order #L-13, phase 0: 8-game Protoss smoke from g22 on the real engine (kept under rl_v4/runs/l13_push/_smoke).
set -u
L13=/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129/scripts
source $L13/l13_env.sh
cd $L13_S
O=rl_v4/runs/l13_push; G22=rl_v3/runs/ppo_s3_f/g22/model
[ -e $O/_smoke ] && { echo "smoke already there"; exit 0; }
mkdir -p $O/_smoke
run() { name=$1; shift; echo "=== $name $(date +%T)"; "$@" > $L13_TZ/logs/l13_smoke_$name.log 2>&1; code=$?; echo "=== $name exit=$code"; [ $code -eq 0 ] || exit $code; }
run collect  $SC2PY -m rl_v4.rollout --race protoss --mode combat_after_muster --weights $G22.npz --manifest trials/manifests/ppo_train_nat.json --start 5600 --count 2 --group-size 2 --sample-seed 10101 --purpose training --require-ctde-state --output $O/_smoke/cam
run ppo      $TRAINPY -m rl_v4.ppo_train --race protoss --checkpoint $G22.pt --shards $O/_smoke/cam --critic-mode ctde_state --ctde-warmup-epochs 3 --ctde-lr 3e-4 --ctde-hidden 128 --value-clip 0.2 --ratio-mode per_agent --group-baseline 0.5 --native-reward-coef 1.0 --native-reward-end-coef 0.0 --native-anneal-generations 12 --generation 0 --native-step-only --seed 101 --epochs 1 --batch-size 4 --device cuda:0 --output $O/_smoke/g01/model.pt
run evaluate $SC2PY -m rl_v4.evaluate --race protoss --mode combat_after_muster --weights $O/_smoke/g01/model.npz --manifest trials/manifests/nat1.json --start 0 --count 4 --purpose evaluation --greedy --output $O/_smoke/eval
$SC2PY - "$L13_S/$O" "$L13_TZ/logs/l13_smoke_ppo.log" <<'PY'
import glob, json, sys
import numpy as np
O, log = sys.argv[1], sys.argv[2]
for p in sorted(glob.glob(O + '/_smoke/cam/*/*/result.json')):
    r = json.load(open(p)); d = np.load(p.replace('result.json', 'episode.npz'), allow_pickle=False)
    print('episode', p.split('/')[-2], r['outcome'], 'ctde_state_dim', r.get('ctde_state_dim'), 'has_native_rewards', r.get('has_native_rewards'), '| npz ctde/native keys', [k for k in d.files if 'ctde' in k or 'native' in k])
rep = json.load(open(glob.glob(O + '/_smoke/g01/*.training.json')[0]))
print('replay:', rep.get('replay'))
for l in open(log):
    if l.startswith('{') and '"value_loss"' in l:
        e = json.loads(l); print('epoch ctde:', e.get('ctde_value_metrics'), '| native coef', e.get('native_reward_coef'), '| approx_kl', round(e.get('approx_kl', 0), 4))
PY
