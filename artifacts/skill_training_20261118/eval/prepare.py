"""Freeze native paired evaluation assignments before running any of its episodes."""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT / 'SMAC_skills/sc2_skill_adapter'), str(ROOT)]
from bridge.config import load_config
from bridge.scenarios import generate_manifest, validate_manifest


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    with Path(path).open('x') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def freeze():
    config = load_config(5, 'protoss')
    config['unit_balance'] = 'native'
    past_seeds, past_hashes, files = set(), set(), {}
    stems = ('smoke', 'development', 'holdout', 'fresh', 'replication', 'confirmation',
             'acceptance', 'screen', 'regression', 'manifest', '_seed')
    for path in sorted((ROOT / 'artifacts').rglob('*.json')):
        if HERE.parent in path.parents or not any(t in path.stem for t in stems):
            continue
        data = read(path)
        if not isinstance(data, dict) or not ('env_args' in data and 'episodes' in data):
            continue
        validate_manifest(data)
        files[str(path.relative_to(ROOT))] = sha(path)
        past_hashes.update(e['sha256'] for e in data['episodes'])
        past_seeds.update(e['sc2_seed'] for e in data['episodes'])
    write(HERE / 'historical_manifests.json', files)
    historic_counts = [len(past_hashes), len(past_seeds)]
    splits = {}
    for split, seed, count in [('development', 910001, 8), ('fresh', 920001, 12)]:
        m = generate_manifest(config, count, seed)
        validate_manifest(m)
        hs = {r['sha256'] for r in m['episodes']}
        ss = {r['sc2_seed'] for r in m['episodes']}
        assert len(hs) == len(ss) == count and not (hs & past_hashes or ss & past_seeds)
        past_hashes.update(hs)
        past_seeds.update(ss)
        path = HERE / f'{split}_manifest.json'
        write(path, m)
        splits[split] = dict(count=count, first_seed=seed, last_seed=seed+count-1,
                              manifest_sha256=m['sha256'], file_sha256=sha(path))
    write(HERE / 'protocol.json', {
        'frozen_utc': datetime.now(timezone.utc).isoformat(),
        'study': 'Native Stalker cooldown option, deterministic final actor evaluation',
        'design': 'Rule-only historical B, and two schedules crossed with two independently trained arms and three paired initialization seeds. One rule run per unique scenario.',
        'splits': splits, 'expected_native_games': 260, 'train_seeds': [171,172,173],
        'library': ['guided', 'control'], 'schedules': {
            'old': 'P0. Default initiation at current cooldown >8 loops and available legal attack for live Stalker. Resolve eligible owner by ascending ID.',
            'injured': 'P1. Same schedule except candidate owner current (HP+shield)/(max HP+max shield) must also be <=0.8 at initiation.',
            'rule': 'Unchanged historical B phase plan, zero actor overrides.'
        },
        'native': 'SMACv2 10gen_protoss 5v5, native unit balance, difficulty 7, 8 loops per decision',
        'historical_manifest_files': len(files), 'historical_distinct_scenarios': historic_counts[0],
        'historical_distinct_sc2_seeds': historic_counts[1],
        'historical_sha256': sha(HERE / 'historical_manifests.json'),
        'active_contract': 'Same fixed role and primitive ABI under P0/P1. Final weights only per seed, deterministic legal argmax. All cases include full rule prefix, handoff and suffix to the episode endpoint.',
        'primary': 'Per initialization P0 guided-minus-control paired final wins, denominator all split scenarios. Report gained/lost wins, ties, no opportunities. Average the three seed-specific differences within each scenario before any scene bootstrap.',
        'secondary': ['Rule comparison with each trained actor at each gate', 'Plan effect P1 minus P0 per actor under each lower library', 'Difference of plan effects (guided minus control) with per-scene paired ownership', 'Plan selected after development-only feedback, measured on fresh scenarios.'],
        'local': ['Native choices, legal/masked action submissions, windows and owner opportunities; local measures are action and geometry proxies.', 'Keep all no-activation/unchanged-action cases and adverse outcomes.', 'Check equal initial digests, full joint action sequences and nonempty valid native replays.'],
        'uncertainty': 'Exact paired binomial test for wins on discordant games within a seed. Descriptive scenario-cluster bootstrap for across-seed means; no model-proposal or training-population variance estimate.',
        'selection': 'Evaluate all frozen arms, no winner selection or checkpoint tuning. External GLM reads only development aggregate evidence and can choose one of the frozen deployment options. Fresh outcome aggregation only after deployment choice receipt or root declaration of exhausted budget.',
        'prepare_sha256': sha(__file__),
    })


if __name__ == '__main__':
    freeze()
