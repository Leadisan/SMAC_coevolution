#!/bin/bash
# Work order #L-9, phase B2 (optional): 4,000 more BEST_Z_EXPERT demonstrations on z_train_8k positions 4000..7999
# (seeds 318004000..318007999; demo_4k used 0..3999), through the existing zerg_rl.rollout --mode expert and the
# existing slice scheduler trials/l7_slices.py (20 processes, retried slices, verified seeds). Zero overlap with
# demo_4k and with every evaluation manifest is checked afterwards from the seeds actually played.
set -u
L9=/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129/scripts
source $L9/l9_env.sh
M=$L9_TZ/manifests/z_train_8k.json
OUT=$L9_TZ/zerg_rl/runs/demo_4k_part2
echo "=== demo_4k_part2 start $(date +%T) SC2=$(l9_sc2) free_data_MB=$(l9_free_data_mb)"
$SC2PY $L9_S/trials/l7_slices.py run --root $OUT --first 4000 --count 4000 --workers 20 --python $SC2PY \
   --template "-m artifacts.tz90_20261129.zerg_rl.rollout --manifest $M --start {first} --count {count} --mode expert --expert 'z_v1:base=clean,fm=on,fm_len=48,fm_moves=1,fm_thr=10.0' --purpose training --output {output}" \
   --episode-format '%05d_0' --manifest $M > $L9_TZ/logs/l9_demo_part2.log 2>&1
code=$?
echo "=== demo_4k_part2 exit=$code $(date +%T): $(grep -E 'slices complete|PROBLEM' $L9_TZ/logs/l9_demo_part2.log | tr '\n' ' ' | cut -c1-300)"
[ $code -eq 0 ] || exit $code
$SC2PY - "$OUT" "$L9_TZ" <<'PY'
import json, sys
from pathlib import Path
out, tz = Path(sys.argv[1]), Path(sys.argv[2])
seeds = {int(json.loads(p.read_text())['sc2_seed']) for p in out.glob('w*/[0-9][0-9][0-9][0-9][0-9]_0/result.json')}
first = {int(json.loads(p.read_text())['sc2_seed']) for p in (tz / 'zerg_rl/runs/demo_4k').glob('w*/[0-9][0-9][0-9][0-9][0-9]_0/result.json')}
panels = {}
for name in ('z_dev', 'z_dev2', 'z_val', 'z_train_8k'):
    panels[name] = {ep['sc2_seed'] for ep in json.loads((tz / 'manifests' / (name + '.json')).read_text())['episodes']}
wanted = set(range(318004000, 318008000))
report = dict(games=len(seeds), first_block_games=len(first), overlap_with_demo_4k=len(seeds & first),
              exactly_the_requested_block=seeds == wanted, inside_z_train_8k=len(seeds & panels['z_train_8k']),
              overlap_with_z_dev=len(seeds & panels['z_dev']), overlap_with_z_dev2=len(seeds & panels['z_dev2']), overlap_with_z_val=len(seeds & panels['z_val']))
(out / 'l9_overlap_check.json').write_text(json.dumps(report, indent=1) + '\n')
print(json.dumps(report))
sys.exit(0 if report['games'] == 4000 and report['exactly_the_requested_block'] and not report['overlap_with_demo_4k'] and not report['overlap_with_z_dev'] and not report['overlap_with_z_dev2'] and not report['overlap_with_z_val'] else 1)
PY
