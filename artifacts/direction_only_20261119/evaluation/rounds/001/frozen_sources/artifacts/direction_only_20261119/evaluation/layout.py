"""Immutable scenario splits and versioned model locks for direction-only evaluation."""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = HERE.parents[2]
OLD = ROOT/'artifacts/route_return_v2_20261119'
LEARN = STUDY/'learning'
NATIVE = ROOT/'SMAC_skills/sc2_skill_adapter/.venv/bin/python'
CONTRACT = ROOT/'artifacts/skill_training_20261118/model/contract.json'
BASE = ROOT/'artifacts/skill_training_20261118/learning/guided/seed-172/checkpoints/v8.json'
SEEDS = (171,172,173)
BASELINES = ('strong','parent')
TRAINED = tuple(f'{k}_{s}' for k in ('revised','control') for s in SEEDS)
DEV_ARMS = BASELINES + TRAINED
FRESH_ARMS = BASELINES + TRAINED[:3]

def now():
    return datetime.now(timezone.utc).isoformat()

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')

def scene_manifest(split):
    return HERE/'manifests'/f'{split}.json'

def run(round_id):
    return HERE/'rounds'/f'{int(round_id):03d}'

def checkpoint(round_id, arm):
    if arm in BASELINES:
        return BASE
    kind, seed = arm.split('_')
    return LEARN/f'round_{int(round_id):03d}'/kind/f'seed-{seed}'/'policy.json'

def lock_path(round_id, arm):
    return HERE/'baseline_lock.json' if arm in BASELINES else run(round_id)/'models.json'

def game_path(round_id, split, arm, scene):
    directory = HERE/'reference' if arm in BASELINES else run(round_id)
    return directory/'games'/split/arm/f'{scene:03d}'

def arms(split):
    return DEV_ARMS if split=='development' else FRESH_ARMS

def source_hashes(paths):
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}

def disjoint_add(manifest, seeds, configurations):
    from bridge.scenarios import validate_manifest
    validate_manifest(manifest)
    eps = manifest['episodes']
    a = {e['sc2_seed'] for e in eps}; b = {e['sha256'] for e in eps}
    assert len(a)==len(b)==len(eps) and not (a & seeds or b & configurations), manifest['seed']
    seeds.update(a); configurations.update(b)

def prepare(split):
    sys.path[:0] = [str(ROOT/'SMAC_skills/sc2_skill_adapter'),str(ROOT)]
    from bridge.scenarios import generate_manifest
    historical = read(OLD/'evaluation/prior_manifests.json')
    for p in [OLD/'evaluation/development_manifest.json',OLD/'evaluation/fresh_manifest.json',*(OLD/'learning'/f'manifest-{s}.json' for s in SEEDS)]:
        historical[str(p.relative_to(ROOT))]=sha(p)
    seeds,configs=set(),set()
    for key,digest in historical.items():
        p=ROOT/key
        assert sha(p)==digest
        for e in read(p)['episodes']:
            seeds.add(e['sc2_seed']); configs.add(e['sha256'])
    env=read(OLD/'evaluation/development_manifest.json')['env_args']
    for p in (HERE/'manifests').glob('*.json'):
        disjoint_add(read(p), seeds, configs)
    planned_train=generate_manifest(env,144,86110000)
    disjoint_add(planned_train,seeds,configs)
    idx = 0 if split=='development' else int(split.removeprefix('fresh_'))
    assert split=='development' or (idx>=1 and split==f'fresh_{idx:03d}')
    start=85100000 if idx==0 else 85200000 + 2048*idx
    last_used=max(seeds)
    count=64 if idx==0 else 300
    manifest=generate_manifest(env,count,start)
    disjoint_add(manifest,seeds,configs)
    write(scene_manifest(split),manifest)
    if split=='development':
        write(HERE/'protocol.json',dict(utc=now(),env='protoss_5_vs_5',development=64,fresh_per_confirmation=300,
             development_manifest_sha=sha(scene_manifest(split)), historical_keys=historical, train_144_hash=planned_train['sha256'],
             repeated='Each new confirmation k starts fresh 300 unseen scene configurations and SC2 seeds; alpha upper one-sided = 0.025/(k*(k+1)). Gate bounds are scene-paired nonparametric bootstrap percentiles at alpha_k or 1-alpha_k (nominal approximate); ordinary 95% also reported. All four conjunctive outcomes must pass, no single favorable seed or metric may substitute.',
             gate={'joint_lower_gt':0,'actual_lower_gte':-.05,'death_upper_lte':.03,'loss_upper_lte':.03,'win_lower_gt':0},
             candidates='All three fixed training seeds on one frozen direction architecture; aggregate all via pooled windows with scene clusters, wins weight seeds equally. Strong direction rule and original v8/172 returned. No trained actor may change move/no-move on any encountered state. Three ordinary direction learner seeds reported on the reusable dev set only.',
             primary='J = accepted move, observed displacement and actual coverage decrease under identical visible-enemy roster, and a later legal return to originally bound enemy with accepted attack and observed weapon-cooldown reset in same invocation. All first route opportunities incl unknowns; also multiple-direction subgroup, individual seeds and first divergences. Shooter reset is not a hit identification.',
             safety='Fixed +4 decision horizon starting at first route opportunity, clipped to terminal. Death if owner hp+shield fraction 0, loss=max(0, fraction_at_start - fraction_at_horizon). Includes cases with early option exit, changed roster or zero target opportunity.',
             victory='All complete paired games incl no activation. Library promotion requires local competence and lower bounds `candidate - strong`, `candidate - parent` for wins strictly positive. Distinguish previous clinical-type margins from whole-game threshold.',
             authorization='Holdout is released by root after dev, GLM contract and fixed model/code hashes. Only binary primary admission returned to training process on failure; mechanistic diagnosis fed to GLM comes from development.'))
        known=read(OLD/'evaluation/sources.json'); assert all(sha(ROOT/name)==v for name,v in known.items())
        known.update(source_hashes([Path(__file__),HERE/'engine.py',HERE/'protocol.json']))
        write(HERE/'baseline_lock.json',dict(utc=now(),source=known,policies={k:sha(BASE) for k in BASELINES}))

def freeze(round_id,contract_path):
    sources=read(HERE/'baseline_lock.json')['source'].copy()
    sources.update(source_hashes(list(LEARN.glob('*.py'))+[HERE/'judge.py']))
    files={arm:sha(checkpoint(round_id,arm)) for arm in TRAINED}
    assert len(files)==6
    cp=Path(contract_path).resolve()
    write(run(round_id)/'models.json',dict(utc=now(),round=int(round_id),source=sources,policies=files,contract=str(cp.relative_to(ROOT)),contract_sha=sha(cp)))

def authorize(round_id,split):
    idx=int(split.removeprefix('fresh_'))
    assert split==f'fresh_{idx:03d}' and idx>=1
    previous=list((HERE/'releases').glob('*.json'))
    assert len(previous)==idx-1 and not any(read(p)['round']==int(round_id) for p in previous)
    path=run(round_id)/'development_results.json'; stats=read(path)
    assert stats['scenes']==64
    lock=run(round_id)/'models.json'; assert read(lock)['utc'] <= now()
    write(HERE/'releases'/f'{split}.json',dict(utc=now(),round=int(round_id),alpha=.025/(idx*(idx+1)),models=sha(lock),baselines=sha(HERE/'baseline_lock.json'),development=sha(path),manifest=sha(scene_manifest(split))))

if __name__=='__main__':
    op,*args=sys.argv[1:]
    {'prepare':prepare,'freeze':freeze,'authorize':authorize}[op](*args)
