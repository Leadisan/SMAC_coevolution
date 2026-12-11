"""Paired 2x2 timing experiment. All coefficients and scenario ranges are frozen before evaluation."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = HERE.parents[2]
DIR = ROOT / 'artifacts/direction_only_20261119'
OLD = ROOT / 'artifacts/route_return_v2_20261119'
NATIVE = ROOT/'SMAC_skills/sc2_skill_adapter/.venv/bin/python'
CONTRACT = ROOT/'artifacts/skill_training_20261118/model/contract.json'
BASE = ROOT/'artifacts/skill_training_20261118/learning/guided/seed-172/checkpoints/v8.json'
K1 = DIR/'learning/round_002/revised/seed-172/policy.json'
ARMS = ('K0_P0','K1_P0','K0_Pr','K1_Pr')

def now(): return datetime.now(timezone.utc).isoformat()
def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('x') as stream:
        json.dump(obj,stream,ensure_ascii=False,indent=2,allow_nan=False); stream.write('\n')

def rnd(r): return HERE/'rounds'/f'{int(r):03d}'
def manifest(split): return HERE/'manifests'/f'{split}.json'
def lock(r,arm): return HERE/'baseline_lock.json' if arm.endswith('_P0') else rnd(r)/'models.json'
def game(r,split,arm,idx):
    home=HERE/'reference' if arm.endswith('_P0') else rnd(r)
    return home/'games'/split/arm/f'{idx:03d}'

def histories():
    history=read(DIR/'evaluation/protocol.json')['historical_keys'].copy()
    history.update(read(DIR/'evaluation/rounds/002/fresh_001_seal.json')['independent_training_and_evaluation_manifests'])
    for name,ref in history.items(): assert sha(ROOT/name)==ref,name
    return history

def prepare(split):
    sys.path.insert(0,str(ROOT/'SMAC_skills/sc2_skill_adapter'))
    from bridge.scenarios import generate_manifest,validate_manifest
    env=read(DIR/'evaluation/manifests/development.json')['env_args']
    seeds,configs=set(),set(); src=histories()
    for name in src:
        for e in read(ROOT/name)['episodes']:
            seeds.add(e['sc2_seed']); configs.add(e['sha256'])
    for p in sorted((HERE/'manifests').glob('*.json')):
        for e in read(p)['episodes']:
            assert e['sc2_seed'] not in seeds and e['sha256'] not in configs
            seeds.add(e['sc2_seed']);configs.add(e['sha256'])
    idx=0 if split=='development' else int(split.removeprefix('fresh_'))
    assert split=='development' or split==f'fresh_{idx:03d}' and idx>0
    m=generate_manifest(env,64 if idx==0 else 300,93020001 if not idx else 94000000+1000*idx)
    validate_manifest(m)
    for e in m['episodes']:
        assert e['sc2_seed'] not in seeds and not 87110000<=e['sc2_seed']<87120000 and e['sha256'] not in configs
        seeds.add(e['sc2_seed']);configs.add(e['sha256'])
    write(manifest(split),m)
    if not idx:
        write(HERE/'history.json',src)
        write(HERE/'protocol.json',dict(utc=now(),environment='native protoss_5_vs_5',development=64,confirmation_per_release=300, historical_manifest_count=len(src),arms=ARMS,
            policy='P0 is the frozen original injured Stalker initiation. Pr postpones one native decision when its fitted pre-action condition holds, executes all five original rule actions, and reassesses the same owner and enemy on the next observation. Same lower policies and return rule under P0 and Pr. A fixed Stop action is a separate diagnostic.',
            libraries={'K0':'Frozen minimum projected coverage; ties retain original attack range; same v8/172 Stalker option.', 'K1':'Previously validated R002 seed 172, chosen as the prespecified central seed, no seed ranking. Same initiation and action mask.'},
            primary='Complete win indicator in every scene, including no invocations. Delta1=(K1_Pr−K1_P0). Gate: positive net gained wins and one-sided exact conditional binomial McNemar p<=alpha_k; alpha_k=.025/(k*(k+1)) across disjoint fresh confirmations. No success claims made on development.',
            interaction='Delta0=(K0_Pr−K0_P0). Interaction=Delta1−Delta0. Support for larger new-library benefit requires primary success plus positive interaction lower one-sided paired scene-bootstrap bound at the same alpha_k (fixed sequential gate). Attribute conditional compatibility only. Report full per-library paired discordance and differences between libraries under fixed timing.',
            uncertainty='Per comparison 50,000 scene-paired nonparametric bootstrap replicates of the mean, central 95% and alpha-spent one-sided lower bound. Exact conditional McNemar for paired binary differences with alternatives Pr wins more. Interaction uncertainty comes from resampling the entire 4-arm scene.',
            release='Never open confirmation trajectories during fitting. Root releases each prospectively budgeted confirmation once after hash-freezing code, fitted parameters and complete development comparison. Each additional confirmation uses a disjoint 300-scene manifest.',
            diagnostics='Preserve opportunities, frozen start decisions, actual five-rule-action postponement, same-target re-evaluation, path to first real action divergence, fixed four-decision owner health and observed target-bound submission/reset, games with no trigger or indistinguishable action prefix. Favorable/unfavorable and tied first-gate trajectories go to GLM only on development.'))

def base_sources():
    lock=read(DIR/'evaluation/rounds/002/models.json')
    sources=lock['source'].copy()
    for n,h in read(DIR/'learning/round_002/freeze.json')['sources'].items():
        if n.startswith('learning/') and (DIR/n).is_file():sources[str((DIR/n).relative_to(ROOT))]=h
    assert all(sha(ROOT/n)==h for n,h in sources.items())
    assert sha(K1)==lock['policies']['revised_172']
    return sources

def overlap():
    sets=[set(),set()]
    tracked={}
    for name,digest in read(HERE/'history.json').items():
        assert sha(ROOT/name)==digest
        for e in read(ROOT/name)['episodes']:
            sets[0].add(e['sc2_seed']);sets[1].add(e['sha256'])
    train_files=sorted((STUDY/'data').rglob('*manifest*.json'))
    for path in [*sorted((HERE/'manifests').glob('*.json')),*train_files]:
        m=read(path)
        if not isinstance(m,dict) or not m.get('episodes') or 'episode_config' not in m['episodes'][0]:continue
        for e in m['episodes']:
            assert e['sc2_seed'] not in sets[0] and e['sha256'] not in sets[1],path
            sets[0].add(e['sc2_seed']);sets[1].add(e['sha256'])
        tracked[str(path.relative_to(ROOT))]=sha(path)
    return tracked

if __name__=='__main__':prepare(sys.argv[1])
