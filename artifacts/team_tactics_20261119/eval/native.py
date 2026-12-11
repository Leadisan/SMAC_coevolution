"""A native replay per (controller, scene); deploy the team on public observations."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import subprocess
import sys

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
ROOT=STUDY.parents[1]
BASE=ROOT/'artifacts/timing_cycle_20261119'
ADAPTER=ROOT/'SMAC_skills/sc2_skill_adapter'
NATIVE=ADAPTER/'.venv/bin/python'
SIZES={'dev':64,'A':150,'B':150}
SEEDS={'dev':102100000,'A':102200000,'B':102300000}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def utc():return datetime.now(timezone.utc).isoformat()
def write(path, value):
    if path.is_file():
        assert read(path)==value, path
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as f:json.dump(value,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def manifest(split):return HERE/'manifests'/f'{split}.json'
def arm_path(arm):return HERE/'arms'/f'{arm}.json'
def home(split,arm,scene):return HERE/'games'/split/arm/f'{scene:03d}'
def frozen(path):return {str(path.relative_to(ROOT)):sha(path)}
def verify(files):
    for name,value in files.items():assert sha(ROOT/name)==value,name

def prepare():
    sys.path.insert(0,str(ADAPTER))
    from bridge.scenarios import generate_manifest,validate_manifest
    reference=read(BASE/'evaluation/manifests/development.json')['env_args']
    history=read(BASE/'evaluation/history.json')
    for p in [*(BASE/'data').rglob('*manifest*.json'),*(BASE/'evaluation/manifests').glob('*.json')]:
        if read(p).get('episodes'):history.update(frozen(p))
    seeds,configs=set(),set()
    for name in history:
        for ep in read(ROOT/name)['episodes']:
            seeds.add(ep['sc2_seed']);configs.add(ep['sha256'])
    for split,n in SIZES.items():
        m=generate_manifest(reference,n,SEEDS[split]);validate_manifest(m)
        for ep in m['episodes']:
            assert ep['sc2_seed'] not in seeds and ep['sha256'] not in configs
            seeds.add(ep['sc2_seed']);configs.add(ep['sha256'])
        write(manifest(split),m)
    refs=read(BASE/'evaluation/baseline_lock.json')['source']
    verify(refs)
    sources={**refs,**frozen(BASE/'runtime/timing_runtime.py'),**frozen(HERE/'native.py')}
    write(arm_path('incumbent'),dict(module=None,variant='incumbent',sources=sources))
    write(HERE/'protocol.json',dict(freeze_utc=utc(),env=reference,split_sizes=SIZES,manifests={s:sha(manifest(s)) for s in SIZES},prior_manifest_count=len(history),native_order='incumbent P0+K1 proposes five orders; candidate sees public payload and proposed orders; actual committed orders update manager and recurrent option state.',outcome='Native SC2 win / loss / draw, including time limit. Paired gains and losses from all complete scenes. One chosen candidate for two blind batches.'))

def register(arm,filename,variant):
    src=STUDY/filename
    files={**read(arm_path('incumbent'))['sources'],**frozen(src),**frozen(HERE/'team_match.py')}
    write(arm_path(arm),dict(module=str(src.relative_to(ROOT)),variant=variant,sources=files))

def release(arm):
    assert all((home('dev',arm,i)/'completion.json').exists() for i in range(1,65))
    write(HERE/'selected.json',dict(arm=arm,arm_sha=sha(arm_path(arm)),manifests={s:sha(manifest(s)) for s in SIZES},released_utc=utc()))

def one(split,arm,scene,folder):
    lock=read(arm_path(arm));verify(lock['sources'])
    m=read(manifest(split));s=m['episodes'][scene-1]
    sys.path.insert(0,str(ROOT/'artifacts/route_return_v2_20261119/evaluation'))
    from evaluate import previous_helpers
    prior=previous_helpers().prior
    sys.path.insert(0,str(BASE/'runtime'))
    from timing_runtime import CONTRACT,TimingMatch,make_policy
    if lock['module']:
        from team_match import TeamMatch
        spec=importlib.util.spec_from_file_location('in_game_tactic',ROOT/lock['module'])
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        match=TeamMatch(s,m['env_args'],folder,read(CONTRACT),make_policy('K1'),plan='injured',rng_seed=s['sc2_seed'])
        match.team=module.TeamPolicy(lock['variant'])
    else:
        match=TimingMatch(s,m['env_args'],folder,read(CONTRACT),make_policy('K1'),plan='injured',rng_seed=s['sc2_seed'])
    try:
        trace=folder/'trace.jsonl.gz'
        with gzip.open(trace,'xt') as f:
            while not match.done:
                obs=match.payload['state']
                row,_=match.step();a=row['actions'];masks=row['masks']
                assert len(a)==5 and all(mask[x] for mask,x in zip(masks,a))
                zero_errors=row['observation_errors']==0
                assert zero_errors,(s,match.steps,row['observation_errors'])
                def unit(u):return [u.get(k) for k in ('unit_type_id','position','health','shield','weapon_cooldown_loops')]
                allies={k:unit(u) for k,u in obs['allies'].items() if u['alive']}
                foes={k:unit(u) for k,u in obs['visible_enemies'].items()}
                slim={'step':match.steps,'allies':allies,'visible_enemies':foes,'masks':masks,'actions':a,'p0':row.get('p0',a),'before':row['before_sha256'],'skill':row['base_skill'],'owner':row['owner'],'target':row['target'],'changed':a!=row.get('p0',a),'native':row['native_submissions'],'done':match.done}
                if getattr(match,'team',None) is not None and hasattr(match.team,'telemetry'):slim['tactic']=match.team.telemetry
                f.write(json.dumps(slim,separators=(',',':'))+'\n')
        replay=folder/'episode.SC2Replay';ep=match.finish(replay);archive=prior.verify_replay(replay,ep['steps'])
        assert ep['complete'] and ep['scenario_sha256']==s['sha256'] and ep['sc2_seed']==s['sc2_seed'] and ep['balance_audit']['passed'] and archive['replay_sha256']==sha(replay)
        write(folder/'result.json',dict(split=split,arm=arm,scene=scene,episode=ep,archive=archive,arm_sha=sha(arm_path(arm)),manifest_sha=sha(manifest(split)),trace_sha=sha(trace)))
    finally:match.close()

def dispatch(job):
    split,arm,i=job;root=home(split,arm,i)
    if (root/'completion.json').is_file():return
    for _ in range(5):
        attempt=1
        while (root/str(attempt)).exists():attempt+=1
        folder=root/str(attempt);folder.mkdir(parents=True);start=utc()
        env=dict(os.environ,SC2PATH=str(ROOT/'StarCraftII'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        with (folder/'log.txt').open('x') as log:
            child=subprocess.run([NATIVE,__file__,'one',split,arm,str(i),folder],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        write(folder/'exit.json',dict(code=child.returncode,started=start,finished=utc()))
        if not child.returncode:
            write(root/'completion.json',dict(attempt=attempt,sha=sha(folder/'result.json')));return
        tail=(folder/'log.txt').read_text(errors='replace')[-3500:]
        if not any(w in tail.lower() for w in ('timed out','socket','connection','port','sc2 instance already exited')):raise RuntimeError(tail)
    raise RuntimeError(tail)

def batch(splits,arms,n_workers):
    jobs=[]
    for split in splits.split(','):
        assert sha(manifest(split))==read(HERE/'protocol.json')['manifests'][split]
        for arm in arms.split(','):
            verify(read(arm_path(arm))['sources'])
            if split!='dev' and arm!='incumbent':
                selection=read(HERE/'selected.json')
                assert selection['arm']==arm and selection['arm_sha']==sha(arm_path(arm))
        jobs.extend((split,a,i) for i in range(1,SIZES[split]+1) for a in arms.split(','))
    with ThreadPoolExecutor(max_workers=int(n_workers)) as pool:
        for _ in pool.map(dispatch,jobs):pass
    print(len(jobs),'complete',flush=True)

if __name__=='__main__':
    op,*a=sys.argv[1:]
    if op=='one':one(a[0],a[1],int(a[2]),Path(a[3]))
    else:{'batch':batch,'prepare':prepare,'register':register,'release':release}[op](*a)
