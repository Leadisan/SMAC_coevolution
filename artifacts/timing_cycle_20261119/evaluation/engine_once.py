"""R004 execution with the original four-arm layout and a per-game timing cap."""
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import engine
from layout import ARMS, CONTRACT, HERE, NATIVE, OLD, ROOT, STUDY, game, lock, manifest, now, read, sha, write

ROUND = 4


def freeze(round_id):
    r=int(round_id); assert r==ROUND
    policy=STUDY/f'learning/round_{r:03d}/policy.json'
    doc=read(policy)
    assert isinstance(doc['clauses'],list) and doc['clauses'] and all(k in doc for k in ('family','provenance'))
    assert type(doc.get('max_deferrals_per_game')) is int and doc['max_deferrals_per_game']==1
    src=read(lock(0,'K1_P0'))['source'].copy()
    for path in (policy,HERE/'judge.py',HERE/'judge_once.py',Path(__file__).resolve(),STUDY/'runtime/timing_once.py'):
        src[str(path.relative_to(ROOT))]=sha(path)
    assert all(sha(ROOT/p)==h for p,h in src.items())
    write(lock(r,'K1_Pr'),dict(utc=now(),round=r,policy=str(policy.relative_to(ROOT)),policy_sha256=sha(policy),
        baseline_lock=sha(lock(0,'K1_P0')),source=src,clauses=doc['clauses'],dev_scene_manifest=sha(manifest('development')),
        max_deferrals_per_game=1))


def one(round_id,split,arm,scene,attempt):
    r,i=int(round_id),int(scene);assert r==ROUND
    if arm.endswith('_P0'):
        return engine.one(r,split,arm,i,attempt)
    p=engine.guard(r,split,arm); frozen=read(p)
    assert frozen['max_deferrals_per_game']==1
    folder=game(r,split,arm,i)/f'attempt-{attempt}'
    sys.path.insert(0,str(OLD/'evaluation'))
    from evaluate import previous_helpers
    helpers=previous_helpers()
    sys.path.insert(0,str(STUDY/'runtime'))
    from timing_runtime import make_policy
    from timing_once import TimingOnceMatch
    m=read(manifest(split)); cfg=m['episodes'][i-1]
    match=TimingOnceMatch(cfg,m['env_args'],folder,read(CONTRACT),make_policy(arm.split('_')[0]),
        plan='injured',rng_seed=cfg['sc2_seed'],timing={'clauses':frozen['clauses']})
    try:
        trace=folder/'trajectory.jsonl.gz'
        with gzip.open(trace,'xt') as stream:
            while not match.done:
                row,_=match.step()
                state=match.payload['state']
                row['ally_hp_after']=[u['effective_health']/(u['max_health']+u['max_shield']) if u['alive'] else 0.
                                      for _,u in sorted(state['allies'].items())]
                stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        replay=folder/'episode.SC2Replay'; epi=match.finish(replay);archive=helpers.prior.verify_replay(replay,epi['steps'])
        assert epi['complete'] and epi['timing_once_deferrals'] in (0,1)
        assert (epi['scenario_sha256'],epi['sc2_seed'])==(cfg['sha256'],cfg['sc2_seed'])
        write(folder/'result.json',dict(arm=arm,split=split,scene=i,episode=epi,archive=archive,manifest_sha256=sha(manifest(split)),
            trajectory_sha256=sha(trace),lock_sha256=sha(p),finished=now()))
    finally:
        match.close()


def dispatch(job):
    r,split,arm,i=job
    if arm.endswith('_P0'):
        return engine.dispatch(job)
    home=game(r,split,arm,i)
    if (home/'completed.json').exists():
        return
    home.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,SC2PATH=str(ROOT/'StarCraftII'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
             MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    for retry in range(4):
        attempt=1
        while (home/f'attempt-{attempt}').exists():attempt+=1
        where=home/f'attempt-{attempt}'; where.mkdir();started=now()
        with (where/'process.log').open('x') as log:
            proc=subprocess.run([NATIVE,Path(__file__).resolve(),'one',str(r),split,arm,str(i),str(attempt)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        write(where/'exit.json',dict(started=started,finished=now(),code=proc.returncode))
        if proc.returncode==0:
            write(home/'completed.json',dict(attempt=attempt,result_sha256=sha(where/'result.json')))
            return
        tail=(where/'process.log').read_text(errors='replace')[-3000:]
        if retry==3 or not any(v in tail.lower() for v in ('nofreeport','timed out','timeout','websocket','connectionreset','connection refused','connection unexpectedly closed','port already','no valid port')):
            raise RuntimeError(f'{where}: {tail}')


def batch(round_id,split,group,workers='10',count=None):
    r=int(round_id);assert r==ROUND
    arms={'all':ARMS,'baseline':ARMS[:2],'fitted':ARMS[2:]}[group]
    for arm in arms:engine.guard(r,split,arm)
    n=len(read(manifest(split))['episodes'])
    if count is not None:
        assert split=='development';n=min(n,int(count))
    with ThreadPoolExecutor(max_workers=int(workers)) as pool:
        list(pool.map(dispatch,[(r,split,arm,i) for i in range(1,n+1) for arm in arms]))
    print('Complete:',n*len(arms),'native games',split,group,flush=True)


if __name__=='__main__':
    op,*args=sys.argv[1:]
    {'freeze':freeze,'one':one,'batch':batch,'release':engine.release}[op](*args)
