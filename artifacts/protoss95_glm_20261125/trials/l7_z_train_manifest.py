"""Fresh Zerg training manifest for work order #L-7: 8,000 natural openings, seeds 318000000..318007999.

  l7_z_train_manifest.py            writes tz90_20261129/manifests/z_train_8k.json (never overwrites) and checks it
  l7_z_train_manifest.py --check    only checks an existing manifest

Generated the way tz90_20261129/prepare_manifests.py generates its manifests (bridge.config.load_config with the
native unit balance, bridge.scenarios.generate_manifest, validate_manifest). The seeds must be exactly the requested
block and must not occur in any other Zerg manifest: z_dev, z_dev2 and z_val are read; the formal panels are not
opened, their seed blocks are taken from the table in prepare_manifests.py (316000000, 316100000, 316200000, 100 each);
the historical range is 260M-285M as documented there.
"""
import json
import sys
from pathlib import Path

ROOT = Path('/home/ubuntu/yunpan/RSI-STAR')
sys.path.insert(0, str(ROOT / 'SMAC_skills/sc2_skill_adapter'))
HERE = ROOT / 'artifacts/tz90_20261129'
TARGET = HERE / 'manifests/z_train_8k.json'
COUNT, SEED = 8000, 318000000
DOCUMENTED = {'z_dev': (314000000, 300), 'z_dev2': (314100000, 300), 'z_val': (315000000, 600),
              'z_formal_1': (316000000, 100), 'z_formal_2': (316100000, 100), 'z_formal_3': (316200000, 100),
              'historical': (260000000, 26000000)}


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
    wanted = set(range(SEED, SEED + COUNT))
    for name, (start, count) in DOCUMENTED.items():
        if name.startswith('z_formal'):
            continue                                   # sealed panels are not opened; their blocks are known from the documentation
        path = HERE / 'manifests' / (name + '.json')
        if path.is_file():
            other = {ep['sc2_seed'] for ep in json.loads(path.read_text())['episodes']}
            if other & wanted:
                problems.append('%d seeds shared with %s' % (len(other & wanted), name))
            if (min(other), max(other)) != (start, start + count - 1):
                problems.append('%s has seeds %d..%d, not the documented %d..%d' % (name, min(other), max(other), start, start + count - 1))
        block = set(range(start, start + count))
        if block & wanted:
            problems.append('%d seeds inside the documented block of %s' % (len(block & wanted), name))
    return seeds, problems


def main():
    if '--check' in sys.argv:
        seeds, problems = check(json.loads(TARGET.read_text()))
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
    print('%s: %d episodes, seeds %d..%d, sha256 %s' % (TARGET.name, len(seeds), min(seeds), max(seeds), manifest.get('sha256', '')[:16] if not problems else '-'))
    for line in problems:
        print('  PROBLEM: %s' % line)
    print('verdict:', 'OK' if not problems else 'PROBLEMS')
    return 0 if not problems else 1


if __name__ == '__main__':
    sys.exit(main())
