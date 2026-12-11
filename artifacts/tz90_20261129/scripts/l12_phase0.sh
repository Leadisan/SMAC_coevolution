#!/bin/bash
# Work order #L-12, phase 0: real-engine interface smoke (<= 12 games, kept under l12_g11_stageA/_smoke) and the fixed
# combat BC start zerg_cam_bc (window-masked BC of the full BEST_Z_EXPERT demonstrations, 12 epochs).
set -u
L12=/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129/scripts
source $L12/l12_env.sh
cd $L12_S
O=rl_v4/runs/l12_g11_stageA
BC=../tz90_20261129/zerg_rl/runs/bc_s3_h128/model_best
M=$L12_TZ/manifests
case "$1" in
smoke)
  [ -e $O/_smoke ] && { echo "smoke already there"; exit 0; }
  run() { name=$1; shift; echo "=== $name $(date +%T)"; "$@" > $L12_TZ/logs/l12_smoke_$name.log 2>&1; code=$?; echo "=== $name exit=$code"; [ $code -eq 0 ] || exit $code; }
  mkdir -p $O/_smoke
  run collect  $SC2PY -m rl_v4.rollout --race zerg --mode expert_combat_collect --weights $BC.npz --manifest $M/z_train_8k.json --start 0 --count 4 --purpose training --output $O/_smoke/expert_demo
  run cam      $SC2PY -m rl_v4.rollout --race zerg --mode combat_after_muster --weights $BC.npz --manifest $M/z_ppo_train_12k.json --start 0 --count 2 --group-size 2 --sample-seed 101 --purpose training --require-ctde-state --output $O/_smoke/cam
  run ppo      $TRAINPY -m rl_v4.ppo_train --race zerg --checkpoint $BC.pt --shards $O/_smoke/cam --critic-mode ctde_state --ctde-warmup-epochs 3 --ctde-lr 3e-4 --ctde-hidden 128 --value-clip 0.2 --ratio-mode per_agent --group-baseline 0.5 --native-reward-coef 0.5 --native-reward-end-coef 0.0 --native-anneal-generations 12 --generation 0 --native-step-only --seed 101 --epochs 1 --batch-size 4 --device cuda:0 --output $O/_smoke/g01/model.pt
  run evaluate $SC2PY -m rl_v4.evaluate --race zerg --mode combat_after_muster --weights $O/_smoke/g01/model.npz --manifest $M/z_dev12.json --start 0 --count 4 --purpose evaluation --greedy --output $O/_smoke/eval
  $SC2PY - "$L12_S/$O" "$L12_TZ/logs/l12_smoke_ppo.log" <<'PY'
import glob, json, sys
import numpy as np
O = sys.argv[1]
for name in ('expert_demo', 'cam', 'eval'):
    for p in sorted(glob.glob('%s/_smoke/%s/*/*/result.json' % (O, name))):
        r = json.load(open(p)); d = np.load(p.replace('result.json', 'episode.npz'), allow_pickle=False)
        extra = {k: (r.get(k) if not isinstance(r.get(k), (list, dict)) else type(r.get(k)).__name__) for k in ('mode', 'outcome', 'has_native_rewards', 'ctde_state_dim', 'collection_mode') if k in r}
        print(name, p.split('/')[-2], extra, 'npz keys with ctde/native/window:', [k for k in d.files if any(x in k for x in ('ctde', 'native', 'window', 'control'))])
rep = json.load(open(glob.glob('%s/_smoke/g01/*.training.json' % O)[0]))
print('training report keys:', sorted(k for k in rep if any(x in k for x in ('ctde', 'native', 'replay'))))
for l in open(sys.argv[2]):
    if l.startswith('{') and '"value_loss"' in l:
        e = json.loads(l); print('epoch row ctde/native keys:', {k: (round(v, 5) if isinstance(v, float) else v) for k, v in e.items() if k.startswith(('ctde_', 'native_'))}, '| approx_kl', round(e.get('approx_kl', 0), 4), 'entropy', round(e.get('entropy', 0), 3))
PY
  ;;
bc)
  [ -e $O/zerg_cam_bc/model_best.pt ] && { echo "zerg_cam_bc already there"; exit 0; }
  mkdir -p $O/zerg_cam_bc
  $TRAINPY -m rl_v4.bc_filtered --race zerg --init-checkpoint $BC.pt --shards $O/zerg_demo --control-mask-only --epochs 12 --batch-size 8 --lr 1e-4 --seed 101 --device cuda:0 --output $O/zerg_cam_bc/model_best.pt > $L12_TZ/logs/l12_bc_zerg_cam_bc.log 2>&1
  code=$?; echo "=== bc exit=$code $(date +%T)"
  [ $code -eq 0 ] || exit $code
  $SC2PY - "$L12_S/$O" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1]); rep = json.loads((out / 'zerg_cam_bc/model_best.bc_report.json').read_text())
rows = [json.loads(l) for l in Path(sys.argv[1].replace('rl_v4/runs/l12_g11_stageA', 'logs')).parent.joinpath().as_posix()] if False else []
(out / 'zerg_cam_bc/summary.json').write_text(json.dumps(dict(best_epoch=rep.get('best_epoch'), sources=rep.get('sources', {}).get('episodes'), train=rep.get('train_before_filter', {}).get('episodes'), validation=rep.get('validation', {}).get('episodes'), parent=rep.get('parent_checkpoint_sha256'), epochs=[(r['epoch'], round(r['train']['nll'], 4), round(r['train']['alive_action_accuracy'], 4), round(r['validation']['nll'], 4), round(r['validation']['alive_action_accuracy'], 4)) for r in rep.get('history', [])]), indent=1) + '\n')
print(json.dumps(dict(best_epoch=rep.get('best_epoch'), epochs=[(r['epoch'], round(r['validation']['nll'], 4), round(r['validation']['alive_action_accuracy'], 4)) for r in rep.get('history', [])])))
PY
  ;;
esac
