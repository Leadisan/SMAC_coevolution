"""Generate new evaluation scenarios and freeze the arms and outcome definitions."""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREVIOUS = ROOT / 'artifacts/skill_training_20261118'
sys.path[:0] = [str(ROOT / 'SMAC_skills/sc2_skill_adapter'), str(ROOT)]
from bridge.config import load_config
from bridge.scenarios import generate_manifest, validate_manifest

SEEDS = (171, 172, 173)
PLANS = ('injured', 'old')
KINDS = ('parent', 'control', 'revised')
SPLITS = {'development': (1010001, 8), 'fresh': (1020001, 16)}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open('x') as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write('\n')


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
    write(HERE/'historical_manifests.json', files)
    historic_counts = [len(past_hashes), len(past_seeds)]
    splits = {}
    for split, (seed, count) in SPLITS.items():
        manifest = generate_manifest(config, count, seed)
        validate_manifest(manifest)
        hs = {r['sha256'] for r in manifest['episodes']}
        ss = {r['sc2_seed'] for r in manifest['episodes']}
        assert len(hs) == len(ss) == count and not (hs & past_hashes or ss & past_seeds)
        past_hashes.update(hs)
        past_seeds.update(ss)
        path = HERE/f'{split}_manifest.json'
        write(path, manifest)
        splits[split] = dict(count=count, first_seed=seed, last_seed=seed+count-1,
                             manifest_sha256=manifest['sha256'], file_sha256=sha(path))
    write(HERE/'protocol.json', {
        'frozen_utc': datetime.now(timezone.utc).isoformat(),
        'native': 'SC2 4.10 Protoss 5v5, historical B plan, deterministic legal argmax, matched starting state and map, one unique rule trajectory per scene.',
        'schedules': {'injured':'P1 fixed eligibility on owner health/shield ratio <=0.8','old':'P0, previous eligibility without injury filter'},
        'seeds': SEEDS, 'lower_arms': KINDS,
        'arms': 'parent: frozen prior guided actor v8; control and revised: equal P0 continuation from matched v8 to v16',
        'splits': splits,'number_of_full_games': (1+2*3*3)*sum(c for _,c in SPLITS.values()),
        'primary': 'P1 revised vs matched continued control and parent on all fresh scenes. Full-game win and gained/lost/tied. Seed-specific, then average seed delta within each independent scene; fixed-seed scenario-cluster percentile 95% bootstrap.',
        'mechanism': 'An invocation is anchored to its first own cooldown>8 move command; subsequent same-owner decisions with cooldown<=8 and bound-target attack legal are eligible. Report all and first such decisions, STOP/move/bound attack/other attack, submitted own bound attack plus observed own cooldown reset, and windows lacking eligibility including those that end on the original move. Exit-step choice is eligible and reported separately from earlier choices. Death-censored resets and native acceptance status are tracked.',
        'diagnostics': 'Compare P0 vs P1 in each actor. Also report rule, no-invocation episodes, no post-move opportunity, lost wins, greedy action collapse (move/STOP/attack; direction distribution; wins with/without activation).',
        'decision_blinding': 'Development only for plan selection; fresh execution and summaries released only after new choice receipt is frozen.',
        'historical_count':historic_counts,'historical_manifests':len(files),'historical_sha256':sha(HERE/'historical_manifests.json'),
        'source_sha256':sha(__file__)
    })


if __name__ == '__main__':
    freeze()
