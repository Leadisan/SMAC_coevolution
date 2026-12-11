"""Freeze a separate 24-case confirmation split without using outcome data."""
import hashlib
import json
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
ROOT=STUDY.parents[1]
sys.path.insert(0,str(ROOT/'SMAC_skills/sc2_skill_adapter'))
from bridge.scenarios import generate_manifest,validate_manifest

def read(p):
    return json.loads(p.read_text())
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def seal(path,doc):
    out=(json.dumps(doc,ensure_ascii=False,indent=2)+'\n').encode()
    if path.exists(): assert path.read_bytes()==out
    else:
        with path.open('xb') as stream:stream.write(out)

def main():
    scenes=STUDY/'scenes'
    index=read(scenes/'prior_manifest_index.json')
    for p in [scenes/'discovery_manifest.json',scenes/'validation_manifest.json']:
        index[str(p.relative_to(ROOT))]=digest(p)
    seeds,hashes=set(),set()
    for name,h in index.items():
        p=ROOT/name
        assert digest(p)==h
        manifest=read(p)
        validate_manifest(manifest)
        seeds.update(e['sc2_seed'] for e in manifest['episodes'])
        hashes.update(e['sha256'] for e in manifest['episodes'])
    reference=read(scenes/'validation_manifest.json')
    config=reference['env_args']
    fresh=generate_manifest(config,24,1382001)
    validate_manifest(fresh)
    new_seeds={e['sc2_seed'] for e in fresh['episodes']}
    new_hashes={e['sha256'] for e in fresh['episodes']}
    assert len(new_seeds)==len(new_hashes)==24 and seeds.isdisjoint(new_seeds) and hashes.isdisjoint(new_hashes)
    seal(HERE/'confirmation_manifest.json',fresh)
    seal(HERE/'split_freeze.json',dict(confirmation_count=24,seed_range=[min(new_seeds),max(new_seeds)],
        confirmation_file_sha256=digest(HERE/'confirmation_manifest.json'),manifest_sha256=fresh['sha256'],
        historical_manifest_files=len(index),historical_unique_seeds=len(seeds),historical_unique_scenario_hashes=len(hashes),
        sc2_seed_overlap=0,episode_configuration_hash_overlap=0,previous_index_sha256=digest(scenes/'prior_manifest_index.json'),
        previous_discovery_sha256=digest(scenes/'discovery_manifest.json'),previous_validation_sha256=digest(scenes/'validation_manifest.json'),
        study='Prospective confirmation after second development-only review on 8+16 development cases; earlier held-out outcome data excluded.'))
if __name__=='__main__': main()
