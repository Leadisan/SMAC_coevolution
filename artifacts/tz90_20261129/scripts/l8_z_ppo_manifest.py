"""Work order #L-8, task A3: fresh Zerg PPO training manifest, 12,000 natural openings, seeds 319000000..319011999.

  l8_z_ppo_manifest.py            writes tz90_20261129/manifests/z_ppo_train_12k.json (never overwrites) and checks it
  l8_z_ppo_manifest.py --check    only checks an existing manifest

Generated exactly like L-7's z_train_8k (bridge.config.load_config with the native unit balance,
bridge.scenarios.generate_manifest, validate_manifest). The seeds must be exactly the requested block and must not
occur in any other Zerg manifest. z_dev, z_dev2, z_val and z_train_8k are read and compared seed by seed. The sealed
formal panels z_formal_1..3 are NOT opened: their blocks are taken from manifests/index.json (316000000, 316100000,
316200000, 100 each). The historical block is the documented 260M range (260000000 + 26000000), which contains the
260M-283M named in the work order.
"""
import json
import sys
from pathlib import Path

ROOT = Path('/home/ubuntu/yunpan/RSI-STAR')
sys.path.insert(0, str(ROOT / 'SMAC_skills/sc2_skill_adapter'))
HERE = ROOT / 'artifacts/tz90_20261129'
TARGET = HERE / 'manifests/z_ppo_train_12k.json'
COUNT, SEED = 12000, 319000000
FORMAL = {'z_formal_1': (316000000, 100), 'z_formal_2': (316100000, 100), 'z_formal_3': (316200000, 100)}   # from index.json, files not opened
HISTORICAL = {'historical_260M': (260000000, 26000000)}


def check(manifest):
    seeds = [ep['sc2_seed'] for ep in manifest['episodes']]
    problems = []
    if seeds != list(range(SEED, SEED + COUNT)):
        problems.append('seeds are %d..%d (%d distinct), expected exactly %d..%d' % (min(seeds), max(seeds), len(set(seeds)), SEED, SEED + COUNT - 1))
    if manifest['env_args']['map_name'] != '10gen_zerg':
        problems.append('map %s' % manifest['env_args']['map_name'])
    cap = manifest['env_args']['capability_config']
    if (cap['n_units'], cap['n_enemies']) != (5, 5):
        problems.append('not 5v5')
    if len({ep['sha256'] for ep in manifest['episodes']}) != len(manifest['episodes']):
        problems.append('repeated opening sha256')
    wanted = set(range(SEED, SEED + COUNT))
    index = json.loads((HERE / 'manifests/index.json').read_text())
    for name in ('z_dev', 'z_dev2', 'z_val', 'z_train_8k'):
        path = HERE / 'manifests' / (name + '.json')
        other = {ep['sc2_seed'] for ep in json.loads(path.read_text())['episodes']}
        if other & wanted:
            problems.append('%d seeds shared with %s' % (len(other & wanted), name))
        if name in index and (min(other), max(other)) != (index[name]['min_seed'], index[name]['max_seed']):
            problems.append('%s has seeds %d..%d, not the index %d..%d' % (name, min(other), max(other), index[name]['min_seed'], index[name]['max_seed']))
    for name, (start, count) in {**FORMAL, **HISTORICAL}.items():
        if name in index and (start, count) != (index[name]['min_seed'], index[name]['count']):
            problems.append('%s block %d+%d differs from index.json' % (name, start, count))
        if set(range(start, start + count)) & wanted:
            problems.append('%d seeds inside the documented block of %s' % (len(set(range(start, start + count)) & wanted), name))
    for path in (HERE / 'manifests').glob('z_formal*.json'):
        if path.stem not in FORMAL:
            problems.append('unknown formal panel %s: its block is not covered by the documented list' % path.name)
    return seeds, problems


def main():
    if '--check' in sys.argv:
        manifest = json.loads(TARGET.read_text())
    else:
        if TARGET.exists():
            raise SystemExit('already exists (nothing is overwritten): %s' % TARGET)
        from bridge.config import load_config
        from bridge.scenarios import generate_manifest, validate_manifest
        cfg = load_config(5, 'zerg')
        cfg['unit_balance'] = 'native'
        manifest = generate_manifest(cfg, COUNT, SEED)
        validate_manifest(manifest)
        seeds, problems = check(manifest)
        if problems:
            raise SystemExit('not written: %s' % problems)
        tmp = TARGET.with_suffix('.tmp')
        tmp.write_text(json.dumps(manifest, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
        tmp.replace(TARGET)
    seeds, problems = check(manifest)
    print('%s: %d episodes, seeds %d..%d, map %s, sha256 %s' % (TARGET.name, len(seeds), min(seeds), max(seeds), manifest['env_args']['map_name'], manifest.get('sha256', '')))
    print('compared seed by seed: z_dev, z_dev2, z_val, z_train_8k | documented blocks (not opened): %s | %s' % (
        ', '.join('%s %d+%d' % (k, *v) for k, v in FORMAL.items()), ', '.join('%s %d+%d' % (k, *v) for k, v in HISTORICAL.items())))
    for line in problems:
        print('  PROBLEM: %s' % line)
    print('verdict:', 'OK (0 overlap)' if not problems else 'PROBLEMS')
    return 0 if not problems else 1


if __name__ == '__main__':
    sys.exit(main())
