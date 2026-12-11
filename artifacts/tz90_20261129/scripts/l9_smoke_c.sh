#!/bin/bash
# Work order #L-9: a few-minute smoke test of every command phase C uses, on the real engine, before the stage starts.
#   K=4 initialisation from the BC base, K=4 round-robin training collection (1 opening x 4), K=0 collection (1 opening x 2),
#   one tiny PPO update per arm with the RND / MI flags of the stage. Outputs go to rl_v4/runs/l9_smoke/ only (never overwritten).
set -u
L9=/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129/scripts
source $L9/l9_env.sh
cd $L9_S
OUT=rl_v4/runs/l9_smoke
[ -e $OUT ] && { echo "$OUT already exists: not overwritten"; exit 2; }
mkdir -p $OUT
INIT=$L9_TZ/zerg_rl/runs/bc_s3_h128/model_best.pt
INIT_NPZ=$L9_TZ/zerg_rl/runs/bc_s3_h128/model_best.npz
M=$L9_TZ/manifests/z_ppo_train_12k.json
run() { name=$1; shift; echo "=== $name $(date +%T) SC2=$(l9_sc2)"; "$@"; echo "=== $name exit $? $(date +%T)"; }
COMMON=(--epochs 1 --batch-size 8 --lr 5e-5 --entropy-coef 0.005 --device cuda:0 --group-baseline 0.5)
run "init K=4" $TRAINPY -m rl_v4.ppo_train --race zerg --init-checkpoint $INIT --num-latents 4 --latent-init-scale 0.25 --seed 101 --output $OUT/latent_g00/model.pt --device cuda:0
run "collect K=4 round_robin (1 opening x 4)" $SC2PY -m rl_v4.rollout --race zerg --group-size 4 --sample-seed 10101 --purpose training --latent-policy round_robin \
    --manifest $M --start 4000 --count 1 --weights $OUT/latent_g00/model.npz --output $OUT/latent_sample/w00
run "collect K=0 (1 opening x 2) from the BC base" $SC2PY -m rl_v4.rollout --race zerg --group-size 2 --sample-seed 10101 --purpose training \
    --manifest $M --start 4000 --count 1 --weights $INIT_NPZ --output $OUT/rnd_sample/w00
run "train K=4 + MI" $TRAINPY -m rl_v4.ppo_train --race zerg --checkpoint $OUT/latent_g00/model.pt --shards $OUT/latent_sample --output $OUT/latent_g01/model.pt --seed 101 \
    "${COMMON[@]}" --mi-coef 0.05 --mi-lr 0.001 --mi-steps 8
run "train K=0 + RND rms" $TRAINPY -m rl_v4.ppo_train --race zerg --checkpoint $INIT --shards $OUT/rnd_sample --output $OUT/rnd_g01/model.pt --seed 101 \
    "${COMMON[@]}" --rnd-coef 0.05 --rnd-normalizer-mode rms --rnd-decay 0.8 --rnd-lr 5e-5
$SC2PY - "$L9_S/$OUT" <<'PY'
import glob, json, sys
import numpy as np
out = sys.argv[1]
for name in ('latent_sample', 'rnd_sample'):
    for path in sorted(glob.glob('%s/%s/w00/*/result.json' % (out, name))):
        r = json.loads(open(path).read())
        d = np.load(path.replace('result.json', 'episode.npz'), allow_pickle=False)
        print(name, path.split('/')[-2], 'outcome', r.get('outcome'), 'z', r.get('initial_latent_z'), 'member', r.get('group_member'), 'seed', r.get('sample_seed'),
              'steps', int(d['valid'].sum()), 'controlled', int(d['control_mask'].sum()), 'combat', bool(d['combat_started'].any()))
for name in ('latent_g01', 'rnd_g01'):
    try:
        rep = json.load(open('%s/%s/model.training.json' % (out, name)))
    except OSError:
        print(name, 'NO TRAINING REPORT'); continue
    print(name, {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if not isinstance(vv, (list, dict))}) for k, v in rep.items()
                 if any(t in k for t in ('mi_', 'rnd', 'latent_embed', 'replay', 'auxiliary'))})
PY
echo "smoke done $(date +%T) SC2=$(l9_sc2)"
