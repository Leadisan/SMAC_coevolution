"""On development win flips, repeat only the first scheduled one-frame deferral."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
STUDY=HERE.parent
ROOT=STUDY.parents[1]
NATIVE=ROOT/'SMAC_skills/sc2_skill_adapter/.venv/bin/python'
EVAL=STUDY/'evaluation'
def read(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def loc(r,i): return HERE/'first-call'/f'r{r:03d}'/f'{i:03d}'
def ref(r,i,arm):
    base=EVAL/('reference' if arm=='K1_P0' else f'rounds/{r:03d}')
    path=base/'games/development'/arm/f'{i:03d}'
    receipt=read(path/'completed.json')
    source=path/f"attempt-{receipt['attempt']}"
    assert receipt['result_sha256']==sha(source/'result.json')
    info=read(source/'result.json')
    assert info['split']=='development' and info['scene']==i and info['arm']==arm
    return source,info
def trajectory(source,info):
    path=source/'trajectory.jsonl.gz'
    assert sha(path)==info['trajectory_sha256']
    with gzip.open(path,'rt') as stream: return [json.loads(x) for x in stream]

def one(r,i):
    folder=loc(r,i); result=folder/'result.json'
    if result.exists(): return
    folder.mkdir(parents=True,exist_ok=True)
    base,bi=ref(r,i,'K1_P0')
    novel,ni=ref(r,i,'K1_Pr')
    a,b=trajectory(base,bi),trajectory(novel,ni)
    calls=[x['step'] for x in b if x['timing_deferred']]
    assert calls and (bi['episode']['outcome']=='win')!=(ni['episode']['outcome']=='win')
    m=read(EVAL/'manifests/development.json'); s=m['episodes'][i-1]
    audit=read(EVAL/'rounds'/f'{r:03d}'/'models.json')
    assert all(sha(ROOT/k)==v for k,v in audit['source'].items())
    from timing_runtime import TimingMatch,make_policy,CONTRACT
    sys.path.insert(0,str(ROOT/'artifacts/route_return_v2_20261119/evaluation'))
    from evaluate import previous_helpers
    helpers=previous_helpers()
    match=TimingMatch(s,m['env_args'],folder,read(CONTRACT),make_policy('K1'),plan='injured',rng_seed=s['sc2_seed'],force_at=calls[0])
    first,second=calls[0],calls[1] if len(calls)>1 else None
    assert match.initial_state_sha256==bi['episode']['initial_state_sha256']==ni['episode']['initial_state_sha256']
    later_divergence=None
    try:
        path=folder/'trajectory.jsonl.gz'
        with gzip.open(path,'xt') as stream:
            while not match.done:
                row,_=match.step(); t=row['step']
                if t<=first:
                    ar=a[t-1]
                    assert row['timing_state_before']==ar['timing_state_before'] and row['masks']==ar['masks']
                    if t<first:assert row['actions']==ar['actions']
                if second is None or t<=second:
                    br=b[t-1]
                    assert row['timing_state_before']==br['timing_state_before'] and row['masks']==br['masks']
                    if t!=second:
                        assert row['actions']==br['actions'] and row['timing_state_after']==br['timing_state_after']
                if t==second:
                    assert row['started'] and b[t-1]['timing_deferred']
                if t<=len(b) and later_divergence is None and row['actions']!=b[t-1]['actions']:
                    later_divergence=t
                assert row['timing_deferred']==(t==first) and not row['observation_errors']
                stream.write(json.dumps(row,separators=(',',':'))+'\n')
        replay=folder/'episode.SC2Replay'
        epi=match.finish(replay)
        validate=helpers.prior.verify_replay(replay,epi['steps'])
        assert validate['replay_sha256']==sha(replay) and epi['complete']
    finally:match.close()
    if second is None:
        assert epi['outcome']==ni['episode']['outcome']
    obj=dict(scene=i,seed=s['sc2_seed'],p0=bi['episode']['outcome'],repeated=ni['episode']['outcome'],
             first_only=epi['outcome'],first_defer=first,second_defer=second,n_defer=len(calls),
             joint_first_divergence_from_repeated=later_divergence,episode=epi,archive=validate,
             source_p0=bi['trajectory_sha256'],source_repeated=ni['trajectory_sha256'],trajectory_sha256=sha(path))
    result.write_text(json.dumps(obj,indent=2)+'\n')

def dispatch(r,i):
    home=loc(r,i); home.mkdir(parents=True,exist_ok=True)
    if (home/'result.json').exists():return
    with (home/'native.log').open('a') as log:
        child=subprocess.run([sys.executable,__file__,'one',str(r),str(i)],stdout=log,stderr=subprocess.STDOUT,
                             env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
    if child.returncode:raise RuntimeError((home/'native.log').read_text()[-1400:])

def batch(r):
    report=read(EVAL/'rounds'/f'{r:03d}'/'development_report.json')
    assert report['scenes']==64 and report['native_games']==256
    selected=[i for i in range(1,65) if (ref(r,i,'K1_P0')[1]['episode']['outcome']=='win')!=(ref(r,i,'K1_Pr')[1]['episode']['outcome']=='win')]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda i:dispatch(r,i),selected))
    fields=('scene','seed','p0','repeated','first_only','first_defer','second_defer','n_defer','joint_first_divergence_from_repeated')
    data=[{k:read(loc(r,i)/'result.json')[k] for k in fields} for i in selected]
    result=dict(round=r,split='development',selected='All P0 vs repeated K1 outcome flips; diagnostic only',
                k1_flip_scenes=selected,first_only_same_as_p0=[x['scene'] for x in data if (x['first_only']=='win')==(x['p0']=='win')],
                first_only_same_as_repeated=[x['scene'] for x in data if (x['first_only']=='win')==(x['repeated']=='win')],examples=data)
    out=HERE/'first-call'/f'r{r:03d}'
    out.mkdir(parents=True,exist_ok=True)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))

if __name__=='__main__':
    cmd,n,*rest=sys.argv[1:]
    if cmd=='batch':batch(int(n))
    else:one(int(n),int(rest[0]))
