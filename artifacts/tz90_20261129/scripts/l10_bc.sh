#!/bin/bash
# Work order #L-10, phase 1: window-only behaviour cloning of the expert into S_bane_init (the anchor every RL arm starts from).
# rl_v4.bc_filtered --control-mask-only: the whole episode is forwarded, the action loss falls only on the option-window slots
# of the window_bc_demo expert trajectories; 12 epochs, batch 8, lr 1e-4, seed 101; the best epoch is the lowest validation NLL.
# The checkpoint is written as s_bane_init/model_best.pt / model_best.npz (the names phases 1-3 refer to; bc_filtered always
# exports its best-validation snapshot). A checkpoint that is already there is never overwritten. Exits non-zero on failure.
set -u
L10=/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129/scripts
source $L10/l10_env.sh
cd $L10_S
O=rl_v4/runs/l10_bane_loop
LOG=$L10_TZ/logs/l10_bc_s_bane_init.log
code=0
if [ -e $O/s_bane_init/model_best.pt ] || [ -e $O/s_bane_init/model_best.npz ]; then
  echo "checkpoint already there, nothing is overwritten: $O/s_bane_init/model_best.pt"
else
  mkdir -p $O/s_bane_init
  echo "=== bc start $(date +%T)"
  $TRAINPY -m rl_v4.bc_filtered --race zerg --shards $O/window_bc_demo \
    --init-checkpoint ../tz90_20261129/zerg_rl/runs/bc_s3_h128/model_best.pt \
    --control-mask-only --epochs 12 --batch-size 8 --lr 1e-4 --seed 101 --device cuda:0 \
    --output $O/s_bane_init/model_best.pt > $LOG 2>&1
  code=$?
  echo "=== bc exit=$code $(date +%T)"
fi
[ $code -eq 0 ] || exit $code
$SC2PY - "$L10_S/$O" "$LOG" <<'PY'
import json, sys
from pathlib import Path
out, log = Path(sys.argv[1]), Path(sys.argv[2])
report = json.loads((out / 's_bane_init/model_best.bc_report.json').read_text())
rows = []
if log.is_file():
    for line in log.read_text().splitlines():
        if line.startswith('{') and '"epoch"' in line:
            rows.append(json.loads(line))
summary = dict(method='rl_v4.bc_filtered --control-mask-only', checkpoint='rl_v4/runs/l10_bane_loop/s_bane_init/model_best.pt', weights='model_best.npz',
               options=report.get('options'), sources=report.get('sources', {}).get('episodes'), train_before_filter=report.get('train_before_filter', {}).get('episodes'),
               validation_episodes=report.get('validation', {}).get('episodes'), train_outcomes=report.get('train_outcomes'), validation_outcomes=report.get('validation_outcomes'),
               parent=report.get('parent_checkpoint_sha256'), best_epoch=report.get('best_epoch'), snapshot=report.get('snapshot'),
               epochs=[dict(epoch=r['epoch'], train_nll=r['train']['nll'], train_accuracy=r['train']['alive_action_accuracy'], train_supervised_unit_beats=r['train']['alive_unit_beats'],
                            validation_nll=r['validation']['nll'], validation_accuracy=r['validation']['alive_action_accuracy'], validation_joint=r['validation']['joint_action_accuracy'],
                            validation_supervised_unit_beats=r['validation']['alive_unit_beats']) for r in rows])
(out / 's_bane_init/summary.json').write_text(json.dumps(summary, indent=1) + '\n')
print(json.dumps(dict(best_epoch=summary['best_epoch'], sources=summary['sources'], train=summary['train_before_filter'], validation=summary['validation_episodes'],
                      epochs=[(r['epoch'], round(r['validation_nll'], 4), round(r['validation_accuracy'], 4)) for r in summary['epochs']]), ensure_ascii=False))
PY
