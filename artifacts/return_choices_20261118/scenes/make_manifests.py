"""Freeze one historical development split and one new prospective development split."""
import datetime
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PRIOR = ROOT / 'artifacts/phase_return_20261118'
sys.path.insert(0, str(ROOT/'SMAC_skills/sc2_skill_adapter'))
from bridge.scenarios import generate_manifest, validate_manifest

def read(path):
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(path, data):
    content = (json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode()
    immutable_write(path, content)

def immutable_write(path, content):
    if path.is_file():
        assert path.read_bytes() == content, path
    else:
        with path.open('xb') as stream:
            stream.write(content)

def main():
    reference = PRIOR/'evaluation/development_manifest.json'
    prior_index = read(PRIOR/'evaluation/historical_manifests.json')
    supplement = read(PRIOR/'evaluation/historical_supplement.json')
    assert supplement['status'] == 'passed'
    # This structural historical audit (5,299 checked files) indexed all genuine SMAC
    # scenario manifests before phase_return. Read those manifest files only.
    prior_index.update(supplement['extra_files_sha256'])
    for path in sorted((PRIOR/'learning').glob('manifest-*.json')) + sorted((PRIOR/'evaluation').glob('*_manifest.json')):
        prior_index[str(path.relative_to(ROOT))] = sha(path)
    historical_seeds = set()
    historical_hashes = set()
    for name, expected in prior_index.items():
        path = ROOT/name
        assert sha(path) == expected
        src = read(path)
        validate_manifest(src)
        historical_seeds.update(e['sc2_seed'] for e in src['episodes'])
        historical_hashes.update(e['sha256'] for e in src['episodes'])
    original = read(reference)
    validate_manifest(original)
    assert len(original['episodes']) == 8
    validation = generate_manifest(original['env_args'], 16, 1211001)
    validate_manifest(validation)
    new_seeds = {e['sc2_seed'] for e in validation['episodes']}
    new_hashes = {e['sha256'] for e in validation['episodes']}
    assert len(new_seeds) == len(new_hashes) == 16
    assert not (new_seeds & historical_seeds or new_hashes & historical_hashes)
    copied = HERE/'discovery_manifest.json'
    fresh = HERE/'validation_manifest.json'
    immutable_write(copied, reference.read_bytes())
    write(fresh, validation)
    write(HERE/'prior_manifest_index.json', prior_index)
    write(HERE/'freeze.json', dict(
        discovery_source=str(reference.relative_to(ROOT)), discovery_count=8, discovery_sha256=sha(copied),
        validation_count=16, validation_seed_range=[min(new_seeds), max(new_seeds)],
        validation_file_sha256=sha(fresh), validation_manifest_sha256=validation['sha256'],
        prior_manifest_count=len(prior_index), prior_unique_seeds=len(historical_seeds), prior_unique_episode_hashes=len(historical_hashes),
        prior_manifest_index_sha256=sha(HERE/'prior_manifest_index.json'),
        previous_manifest_inventory_attestation_sha256=sha(PRIOR/'evaluation/historical_supplement.json'),
        overlap_sc2_seed=0, overlap_episode_hash=0, env_args_identical=(original['env_args']==validation['env_args']),
        source_sha256=sha(Path(__file__)), scene_generator_sha256=sha(ROOT/'SMAC_skills/sc2_skill_adapter/bridge/scenarios.py'),
        partition='The 16 new scenarios are a prospective development replication of a frozen trigger. Never use output from earlier holdout/test games in this study.'))
    print((HERE/'freeze.json').read_text())

if __name__ == '__main__':
    main()
