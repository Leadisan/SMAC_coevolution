#!/bin/bash
# Work order #L-10: first real-engine smoke test of the whole G-9 option chain (it had never run on SC2 before).
#   K0 eval 4 games -> K1 eval 4 games -> capability card -> window BC demo 2 games -> bc_filtered dry run
#   -> option_train 2 openings x 2 -> option PPO (sparse and with the problem reward) -> prompt packs (stale, grounded)
# Outputs only under rl_v4/runs/l10_bane_loop/_smoke/ (removed at the start of the script; it is this work order's own).
set -u
L10=/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129/scripts
source $L10/l10_env.sh
cd $L10_S
O=rl_v4/runs/l10_bane_loop/_smoke
[ -e $O ] && { echo "$O already exists: remove it by hand first"; exit 2; }
mkdir -p $O
P0=rl_v4/schedules/p0_legacy_zerg.json
BC=../tz90_20261129/zerg_rl/runs/bc_s3_h128/model_best
DEV=$L10_TZ/manifests/z_dev.json
BCMAN=$L10_TZ/manifests/z_bc_train_bane.json
PPOMAN=$L10_TZ/manifests/z_ppo_train_bane.json
run() { name=$1; shift; echo "=== $name $(date +%T) SC2=$(l10_sc2)"; "$@"; echo "=== $name exit $? $(date +%T)"; }
OR="$SC2PY -m rl_v4.option_rollout"
run "dry-run new manifests" bash -c "$OR --mode window_bc_collect --library K0 --schedule $P0 --manifest $BCMAN --start 0 --count 20 --output $O/dry_bc --dry-run && $OR --mode option_train --library K1 --weights $BC.npz --schedule $P0 --manifest $PPOMAN --start 0 --count 20 --group-size 2 --sample-seed 101 --training-seed 101 --output $O/dry_train --dry-run"
run "K0 eval 4" $SC2PY -m rl_v4.option_rollout --mode option_eval --library K0 --schedule $P0 --manifest $DEV --start 0 --count 4 --training-seed 101 --output $O/k0/w00
run "K1 eval 4" $SC2PY -m rl_v4.option_rollout --mode option_eval --library K1 --weights $BC.npz --schedule $P0 --manifest $DEV --start 0 --count 4 --training-seed 101 --output $O/k1/w00
run "capability card (smoke)" $TRAINPY -m rl_v4.capability_card --k0 $O/k0 --k1 $O/k1 --output $O/card
run "window BC demo 2" $SC2PY -m rl_v4.option_rollout --mode window_bc_collect --library K0 --schedule $P0 --manifest $BCMAN --start 0 --count 2 --output $O/bc_demo/w00
run "bc dry-run" $TRAINPY -m rl_v4.bc_filtered --race zerg --shards $O/bc_demo --init-checkpoint $BC.pt --control-mask-only --epochs 1 --batch-size 8 --lr 1e-4 --seed 101 --device cuda:0 --output $O/s_bane_smoke/model.pt --dry-run
run "bc 1 epoch (smoke)" $TRAINPY -m rl_v4.bc_filtered --race zerg --shards $O/bc_demo --init-checkpoint $BC.pt --control-mask-only --epochs 1 --batch-size 8 --lr 1e-4 --seed 101 --device cuda:0 --output $O/s_bane_smoke/model.pt
run "option_train 2x2" $SC2PY -m rl_v4.option_rollout --mode option_train --library K1 --weights $O/s_bane_smoke/model.npz --schedule $P0 --manifest $PPOMAN --start 0 --count 2 --group-size 2 --sample-seed 101 --training-seed 101 --output $O/train/w00
run "option PPO sparse (smoke)" $TRAINPY -m rl_v4.ppo_train --race zerg --checkpoint $O/s_bane_smoke/model.pt --shards $O/train --ratio-mode per_agent --group-baseline 0.5 --kl-coef 0.0 --entropy-coef 0.01 --lr 1e-4 --epochs 1 --batch-size 8 --device cuda:0 --seed 101 --output $O/g01_sparse/model.pt
run "option PPO problem reward (smoke)" $TRAINPY -m rl_v4.ppo_train --race zerg --checkpoint $O/s_bane_smoke/model.pt --shards $O/train --ratio-mode per_agent --group-baseline 0.5 --kl-coef 0.0 --entropy-coef 0.01 --lr 1e-4 --epochs 1 --batch-size 8 --device cuda:0 --seed 101 --reward-schema unit_relational_v1 --reward-hook rl_v4/rewards/bane_problem_example.py:reward --reward-cap 0.25 --output $O/g01_prob/model.pt
echo '{"source":"K0 development","problem":"smoke"}' > $O/gap_smoke.json
run "prompt stale (smoke)" $TRAINPY -m rl_v4.upper_prompt_contract --mode stale --gap $O/gap_smoke.json --p0 $P0 --proposal-budget 3 --output $O/prompt_stale
run "prompt grounded (smoke)" $TRAINPY -m rl_v4.upper_prompt_contract --mode grounded --gap $O/gap_smoke.json --card $O/card/capability_card.json --p0 $P0 --proposal-budget 3 --output $O/prompt_grounded
$SC2PY - "$L10_S/$O" "$L10_TZ" <<'PY'
import glob, json, sys
import numpy as np
from pathlib import Path
O, TZ = Path(sys.argv[1]), Path(sys.argv[2])
for name in ('k0', 'k1', 'bc_demo', 'train'):
    for p in sorted(glob.glob('%s/%s/w*/[0-9]*_[0-9]*/result.json' % (O, name))):
        r = json.loads(open(p).read())
        d = np.load(p.replace('result.json', 'episode.npz'), allow_pickle=False)
        extra = ''
        if name == 'bc_demo':
            extra = ' control %d window %d keys(has window_mask %s)' % (int(d['control_mask'].sum()), int(d['window_mask'].sum()) if 'window_mask' in d.files else -1, 'window_mask' in d.files)
        if name == 'train':
            extra = ' control %d window_mask %d option_active %d' % (int(d['control_mask'].sum()), int(d['window_mask'].sum()), int(d['option_active'].sum()))
        print(name, p.split('/')[-2], r['outcome'], 'steps', r['episode_steps'], 'cell', r['opening_cell'], 'windows', r['active_windows'], 'lib', r['library'], 'tseed', r['training_seed'], extra)
        if name == 'k0' and r['sc2_seed'] in (314000000, 314000001, 314000002, 314000003):
            idx = r['sc2_seed'] - 314000000
            h = json.loads((TZ / 'runs/z_dev/z_v1_clean_fm48/%04d/result.json' % idx).read_text())
            print('   history', h['outcome'], 'steps', h['steps'], '| match', (h['outcome'] == r['outcome'] and h['steps'] == r['episode_steps']))
for name in ('s_bane_smoke', 'g01_sparse', 'g01_prob'):
    for f in ('model.pt', 'model.npz', 'model.bc_report.json', 'model.training.json'):
        if (O / name / f).is_file(): print(name, f, (O / name / f).stat().st_size)
for f in sorted(O.rglob('*')):
    if f.is_file() and f.parent == O: print('file', f.name)
print('card dir:', sorted(x.name for x in (O / 'card').iterdir()) if (O / 'card').is_dir() else 'none')
print('prompt dirs:', sorted(x.name for x in (O / 'prompt_stale').iterdir()) if (O / 'prompt_stale').is_dir() else 'none', sorted(x.name for x in (O / 'prompt_grounded').iterdir()) if (O / 'prompt_grounded').is_dir() else 'none')
PY
echo "smoke done $(date +%T) SC2=$(l10_sc2)"
