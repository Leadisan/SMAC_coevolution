#!/bin/bash
# Work order #L-10, phase 0: G-9's own --dry-run on every manifest and schedule this work order uses (writes nothing).
set -u
L10=/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129/scripts
source $L10/l10_env.sh
cd $L10_S
O=rl_v4/runs/l10_bane_loop
BC=../tz90_20261129/zerg_rl/runs/bc_s3_h128/model_best.npz
M=$L10_TZ/manifests
ok=0
dry() { name=$1; shift; echo "=== dry-run: $name"; $SC2PY -m rl_v4.option_rollout "$@" --output $O/_dryrun/$name --dry-run 2>&1 | python3 -c "
import json,sys
for l in sys.stdin:
    l = l.strip()
    if l.startswith('{'):
        d = json.loads(l); print({k: d[k] for k in d if k in ('collection_mode', 'library', 'dry_run', 'greedy', 'gpu_updates')}, '| manifest', d['manifest']['manifest_sha256'][:12], 'count', d['manifest']['count'], '| schedule', d.get('schedule_sha256', '')[:12], '| model', (d.get('model_sha256') or '')[:12])
    else: print(l[:300])" ; [ ${PIPESTATUS[0]} -eq 0 ] || ok=1; }
dry window_bc_manifest   --mode window_bc_collect --library K0 --schedule rl_v4/schedules/p0_legacy_zerg.json --manifest $M/z_bc_train_bane.json --start 0 --count 2400 --training-seed 101
dry ppo_manifest         --mode option_train --library K1 --weights $BC --schedule rl_v4/schedules/p0_legacy_zerg.json --manifest $M/z_ppo_train_bane.json --start 1760 --count 160 --group-size 2 --sample-seed 202 --training-seed 202
dry dev_manifest_K0      --mode option_eval --library K0 --schedule rl_v4/schedules/p0_legacy_zerg.json --manifest $M/z_dev12.json --start 0 --count 600 --training-seed 202
dry dev_manifest_K1      --mode option_eval --library K1 --weights $BC --schedule rl_v4/schedules/p0_legacy_zerg.json --manifest $M/z_dev12.json --start 0 --count 600 --training-seed 101
dry schedule_nofm        --mode option_eval --library K0 --schedule $O/schedules/p0_cond_nofm_in_window.json --manifest $M/z_dev12.json --start 0 --count 600 --training-seed 101
dry schedule_fm          --mode option_eval --library K0 --schedule $O/schedules/p0_cond_fm_in_window.json --manifest $M/z_dev12.json --start 0 --count 600 --training-seed 101
[ -e $O/_dryrun ] && { echo "dry-run left files behind: $O/_dryrun"; ok=1; }
echo "dry-runs done $(date +%T), problems: $ok"
exit $ok
