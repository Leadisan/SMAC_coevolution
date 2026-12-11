"""Execute complete versioned native StarCraft II games and preserve their receipts."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import importlib.util
import json
import os
import subprocess
import sys

from layout import BASELINES, CONTRACT, HERE, LEARN, NATIVE, OLD, ROOT, arms, checkpoint, game_path, lock_path, now, read, run, scene_manifest, sha, write


def guard(round_id,split,arm):
    assert arm in arms(split)
    lockfile=lock_path(round_id,arm); lock=read(lockfile)
    assert all(sha(ROOT/k)==v for k,v in lock['source'].items()),'frozen code drift'
    assert lock['policies'][arm]==sha(checkpoint(round_id,arm))
    if arm not in BASELINES:
        assert sha(ROOT/lock['contract'])==lock['contract_sha']
    if split!='development':
        gate=read(HERE/'releases'/f'{split}.json')
        assert gate['round']==int(round_id) and gate['manifest']==sha(scene_manifest(split))
        assert gate['models']==sha(run(round_id)/'models.json') and gate['baselines']==sha(HERE/'baseline_lock.json')
    return lockfile


def one(round_id,split,arm,index,attempt):
    idx,attempt=int(index),int(attempt)
    loc=game_path(round_id,split,arm,idx)/f'attempt-{attempt}'
    lock=guard(round_id,split,arm)
    sys.path.insert(0,str(OLD/'evaluation'))
    from evaluate import previous_helpers
    helpers=previous_helpers()
    if arm in BASELINES:
        sys.path.insert(0,str(OLD/'learning'))
        from route_runtime import RouteMatch,RoutePolicy
        policy=getattr(RoutePolicy,arm)()
    else:
        sys.path.insert(0,str(LEARN))
        from direction_runtime import RouteMatch,RoutePolicy
        policy=RoutePolicy.load(checkpoint(round_id,arm))
    m=read(scene_manifest(split)); scenario=m['episodes'][idx-1]
    match=RouteMatch(scenario,m['env_args'],loc,read(CONTRACT),policy,plan='injured',rng_seed=scenario['sc2_seed'])
    try:
        path=loc/'trajectory.jsonl.gz'
        with gzip.open(path,'xt') as stream:
            while not match.done:
                memory=helpers.memory_key(match.manager); before=match.payload; row,_=match.step()
                row['manager_sha256']=memory
                row['ally_hp_after']=[u['effective_health']/(u['max_health']+u['max_shield']) if u['alive'] else 0. for _,u in sorted(match.payload['state']['allies'].items())]
                if row['owner'] is not None:
                    unit=before['state']['allies'][f"u{row['owner']}"]; row['owner_tag']=unit['tag']; row['owner_position']=unit['position']
                stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        replay=loc/'episode.SC2Replay'; episode=match.finish(replay); archive=helpers.prior.verify_replay(replay,episode['steps'])
        assert episode['complete'] and episode['scenario_sha256']==scenario['sha256'] and episode['sc2_seed']==scenario['sc2_seed']
        write(loc/'result.json',dict(arm=arm,split=split,scene=idx,episode=episode,archive=archive,trajectory_sha256=sha(path),policy_sha256=sha(checkpoint(round_id,arm)),manifest_sha256=sha(scene_manifest(split)),lock_sha256=sha(lock),finished=now()))
    finally:
        match.close()


def dispatch(job):
    r,split,a,i=job; loc=game_path(r,split,a,i)
    if (loc/'completed.json').exists(): return
    loc.mkdir(parents=True,exist_ok=True)
    for retry in range(3):
        attempt=1
        while (loc/f'attempt-{attempt}').exists(): attempt+=1
        p=loc/f'attempt-{attempt}'; p.mkdir()
        started=now()
        with (p/'process.log').open('x') as f:
            result=subprocess.run([NATIVE,__file__,'one',str(r),split,a,str(i),str(attempt)],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,SC2PATH=str(ROOT/'StarCraftII'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'))
        write(p/'exit.json',dict(started=started,finished=now(),code=result.returncode))
        if result.returncode==0:
            write(loc/'completed.json',dict(attempt=attempt,result_sha256=sha(p/'result.json'))); return
        msg=(p/'process.log').read_text(errors='replace')[-2600:]
        if retry==2 or not any(w in msg.lower() for w in ('timed out','connectionreset','websocket','port already','connection refused','connection unexpectedly closed','no valid port')):
            raise RuntimeError(f'{p}: {msg}')


def batch(round_id,split,group,workers='12',count=None):
    chosen=BASELINES if group=='baseline' else [a for a in arms(split) if a not in BASELINES] if group=='learned' else arms(split) if group=='all' else group.split(',')
    for a in chosen: guard(round_id,split,a)
    n=len(read(scene_manifest(split))['episodes']); assert count is None or split=='development'; n=n if count is None else min(n,int(count))
    jobs=[(round_id,split,a,i) for i in range(1,n+1) for a in chosen]
    with ThreadPoolExecutor(max_workers=int(workers)) as pool:
        for _ in pool.map(dispatch,jobs): pass
    print('complete',split,len(jobs), 'native games')

if __name__=='__main__':
    op,*args=sys.argv[1:]; {'one':one,'batch':batch}[op](*args)
