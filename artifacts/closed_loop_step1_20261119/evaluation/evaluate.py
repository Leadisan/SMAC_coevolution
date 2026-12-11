"""Run frozen policies in native SC2 and retain every scored full-game trajectory."""
import concurrent.futures
import gzip
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from prepare import HERE, ROOT, STUDY, SEEDS, arms, actor_seeds, read, sha, write, now

LEARN=STUDY/'learning'
PHASE=ROOT/'artifacts/phase_return_20261118'
ORIGINAL=ROOT/'artifacts/skill_training_20261118'
NATIVE=ROOT/'SMAC_skills/sc2_skill_adapter/.venv/bin/python'
CONTRACT=ORIGINAL/'model/contract.json'
PARENT=ORIGINAL/'learning/guided/seed-172/checkpoints/v8.json'

def prior_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
prior=prior_module('phase_eval_helpers',PHASE/'evaluation/evaluate.py')

def source_digest():
    from hierarchical_coevolution.study import execution_sources
    checks=execution_sources()
    inputs=[Path(__file__),HERE/'protocol.json',HERE/'prepare.py',PHASE/'evaluation/evaluate.py',PHASE/'learning/phase_runtime.py',
        PHASE/'routes/route_metric.py',ROOT/'artifacts/cover_feedback_v2_20261118/analysis/audit.py',
        ORIGINAL/'learning/policy.py',ORIGINAL/'learning/runtime.py',LEARN/'route_runtime.py',CONTRACT,PARENT,
        ROOT/'SMAC_skills/skills/current/skills/movement_scoring.py',
        ROOT/'artifacts/coevolution_start_v2_20261116/plans/initial.json',
        ROOT/'smacv2/smacv2/env/starcraft2/maps/smac_maps.py',
        ROOT/'smacv2/smacv2/env/starcraft2/maps/SMAC_Maps/32x32_flat.SC2Map']
    checks.update({str(p.relative_to(ROOT)):sha(p) for p in inputs})
    return checks

def policy_path(kind,seed):
    if kind in ('parent','human'):return PARENT
    return LEARN/kind/f'seed-{seed}'/'policy.json'

def clean(manager):
    if isinstance(manager,dict):
        return {str(k):clean(v) for k,v in manager.items() if k!='unit_value_evaluation_ms'}
    if isinstance(manager,(list,tuple)):return [clean(v) for v in manager]
    if isinstance(manager,set):return sorted(clean(v) for v in manager)
    return manager
def memory_key(manager):
    public={k:v for k,v in vars(manager).items() if k!='manager'}
    raw=json.dumps(clean([public,vars(manager.manager)]),sort_keys=True,separators=(',',':'),allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()
def trial(split,arm,scene):
    return HERE/'games'/split/arm/f'scene-{scene:03d}'
def run_one(split,arm,scene,folder):
    sys.path.insert(0,str(LEARN))
    from route_runtime import RouteMatch,RoutePolicy
    from bridge.scenarios import validate_manifest
    assert arm in arms() and split in ('development','fresh')
    freeze=read(HERE/'execution_freeze.json')
    for k,v in freeze.items():
        assert sha(ROOT/k)==v,k
    manifest=HERE/f'{split}_manifest.json'
    assert sha(manifest)==read(HERE/'protocol.json')['splits'][split]['file_sha256']
    data=read(manifest)
    validate_manifest(data)
    if split=='fresh':assert read(STUDY/'model/deploy/frozen.json')['status']=='frozen'
    scenario=data['episodes'][scene-1]
    plan=arm;policy=None;checkpoint=None
    if arm!='rule':
        plan,kind,num=arm.split('_');seed=int(num)
        checkpoint=policy_path(kind,seed)
        assert sha(checkpoint)==read(HERE/f'checkpoints_{kind}.json')[num]
        policy=RoutePolicy.parent() if kind=='parent' else RoutePolicy.heuristic() if kind=='human' else RoutePolicy.load(checkpoint)
    match=RouteMatch(scenario,data['env_args'],folder,read(CONTRACT),policy,plan=plan,rng_seed=scenario['sc2_seed'])
    try:
        trace=folder/'trajectory.jsonl.gz'
        with gzip.open(trace,'xt') as stream:
            while not match.done:
                mem=memory_key(match.manager)
                pre=match.payload
                row,_=match.step()
                row['manager_sha256']=mem
                row['ally_hp_after']=[u['effective_health']/(u['max_health']+u['max_shield']) if u['alive'] else 0. for _,u in sorted(match.payload['state']['allies'].items())]
                if row['owner'] is not None:
                    agent=f"u{row['owner']}"
                    row['owner_tag']=pre['state']['allies'][agent]['tag']
                    row['owner_position']=pre['state']['allies'][agent]['position']
                stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        replay=folder/'episode.SC2Replay'
        episode=match.finish(replay)
        archive=prior.verify_replay(replay,episode['steps'])
        write(folder/'result.json',dict(status='complete',split=split,arm=arm,scene=scene,steps=episode['steps'],episode=episode,archive=archive,
              source_freeze_sha256=sha(HERE/'execution_freeze.json'),manifest_sha256=sha(manifest),trajectory_sha256=sha(trace),
              policy_sha256=sha(checkpoint) if checkpoint else None,finish_time=now()))
    finally:match.close()

def dispatch(job):
    split,arm,scene=job
    location=trial(split,arm,scene)
    if (location/'completed.json').is_file():return
    location.mkdir(parents=True,exist_ok=True)
    for retry in range(2):
        num=1
        while (location/f'attempt-{num}').exists():num+=1
        folder=location/f'attempt-{num}'
        folder.mkdir()
        stamp=now()
        with (folder/'process.log').open('x') as out:
            proc=subprocess.run([str(NATIVE),str(Path(__file__).resolve()),'one',split,arm,str(scene),str(folder)],
                     cwd=ROOT,env=dict(os.environ,SC2PATH=str(ROOT/'StarCraftII'),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'),stdout=out,stderr=subprocess.STDOUT)
        write(folder/'exit.json',dict(exit=proc.returncode,started_utc=stamp,finished_utc=now()))
        if proc.returncode==0:
            write(location/'completed.json',dict(attempt=num,result_sha256=sha(folder/'result.json')))
            return
        err=(folder/'process.log').read_text(errors='replace')[-3500:]
        if retry or not any(t in err.lower() for t in ('connectionreset','websocket','port already','timed out')):
            raise RuntimeError(f'{location}: {err}')
def batch(split,requested):
    n=read(HERE/'protocol.json')['splits'][split]['scenes']
    chosen=arms() if requested=='all' else [a for a in arms() if (a=='rule' or a.split('_')[1] in ('human','parent'))==(requested=='baselines')]
    assert requested in ('all','baselines','learned')
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(os.environ.get('EVAL_WORKERS','18'))) as pool:
        for _ in pool.map(dispatch,[(split,a,s) for s in range(1,n+1) for a in chosen]):pass
    print('complete',split,chosen,n*len(chosen))
if __name__=='__main__':
    op=sys.argv[1]
    if op=='sources':write(HERE/'execution_freeze.json',source_digest())
    elif op=='checkpoint':
        kind=sys.argv[2]
        write(HERE/f'checkpoints_{kind}.json',{str(seed):sha(policy_path(kind,seed)) for seed in actor_seeds(kind)})
    elif op=='one':run_one(sys.argv[2],sys.argv[3],int(sys.argv[4]),Path(sys.argv[5]))
    else:
        assert op=='batch'
        batch(sys.argv[2],sys.argv[3])
