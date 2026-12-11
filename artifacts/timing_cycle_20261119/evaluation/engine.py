"""Hash-bound execution of four timing and direction combinations in native SC2."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

from layout import ARMS, BASE, CONTRACT, HERE, K1, NATIVE, OLD, ROOT, STUDY, base_sources, game, lock, manifest, now, overlap, read, rnd, sha, write


def freeze(round_id='0'):
    r=int(round_id)
    if r==0:
        source=base_sources()
        for p in [K1, BASE, CONTRACT, HERE/'protocol.json', HERE/'history.json', HERE/'layout.py', HERE/'engine.py', STUDY/'runtime/timing_runtime.py']:
            source[str(p.relative_to(ROOT))]=sha(p)
        write(lock(0,'K1_P0'),dict(utc=now(),source=source,holdout_manifest=sha(manifest('development')),p0={'clauses':[]}))
        return
    path=STUDY/f'learning/round_{r:03d}/policy.json'
    document=read(path)
    assert document.get('clauses') and isinstance(document['clauses'],list) and 'provenance' in document
    source=read(lock(0,'K1_P0'))['source'].copy()
    for p in (path,HERE/'judge.py'):
        source[str(p.relative_to(ROOT))]=sha(p)
    assert all(sha(ROOT/p)==h for p,h in source.items())
    write(lock(r,'K1_Pr'),dict(utc=now(),round=r,policy=str(path.relative_to(ROOT)),policy_sha256=sha(path),baseline_lock=sha(lock(0,'K1_P0')),source=source,clauses=document['clauses'],dev_scene_manifest=sha(manifest('development'))))


def release(round_id,split):
    r=int(round_id); k=int(split.removeprefix('fresh_')); assert split==f'fresh_{k:03d}' and k>0
    dev_path=rnd(r)/'development_report.json'; d=read(dev_path); assert d['scenes']==64 and d['native_games']==256 and d['round']==r
    for j in range(1,k): assert (HERE/'releases'/f'fresh_{j:03d}.json').exists()
    write(HERE/'releases'/f'{split}.json',dict(utc=now(),authorized_by='parent explicit fresh release',round=r,alpha=.025/(k*(k+1)),baselines=sha(lock(r,'K1_P0')),candidate=sha(lock(r,'K1_Pr')),manifest=sha(manifest(split)),dev_report=sha(dev_path),disjoint=overlap()))


def guard(r,split,arm):
    assert arm in ARMS
    p=lock(r,arm); frozen=read(p)
    assert all(sha(ROOT/n)==h for n,h in frozen['source'].items()),'changed source in model freeze'
    if split=='development':assert read(lock(0,'K1_P0'))['holdout_manifest']==sha(manifest(split))
    else:
        release=read(HERE/'releases'/f'{split}.json'); assert (release['round'],release['manifest'],release['candidate'],release['baselines'])==(int(r),sha(manifest(split)),sha(lock(r,'K1_Pr')),sha(lock(r,'K1_P0')))
    return p


def one(r,split,arm,index,attempt):
    i=int(index); where=game(r,split,arm,i)/f'attempt-{attempt}'; p=guard(r,split,arm)
    sys.path.insert(0,str(OLD/'evaluation'))
    from evaluate import previous_helpers
    helpers=previous_helpers()
    sys.path.insert(0,str(STUDY/'runtime'))
    from timing_runtime import TimingMatch, make_policy
    m=read(manifest(split)); scenario=m['episodes'][i-1]; library,plan=arm.split('_')
    timing={'clauses':read(p)['clauses']} if plan=='Pr' else None
    match=TimingMatch(scenario,m['env_args'],where,read(CONTRACT),make_policy(library),plan='injured',rng_seed=scenario['sc2_seed'],timing=timing)
    try:
        traj=where/'trajectory.jsonl.gz'
        with gzip.open(traj,'xt') as stream:
            while not match.done:
                row,_=match.step(); state=match.payload['state']; row['ally_hp_after']=[u['effective_health']/(u['max_health']+u['max_shield']) if u['alive'] else 0. for _,u in sorted(state['allies'].items())]
                stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        replay=where/'episode.SC2Replay'; episode=match.finish(replay); archive=helpers.prior.verify_replay(replay,episode['steps'])
        assert episode['complete'] and (episode['scenario_sha256'],episode['sc2_seed'])==(scenario['sha256'],scenario['sc2_seed'])
        write(where/'result.json',dict(arm=arm,split=split,scene=i,episode=episode,archive=archive,manifest_sha256=sha(manifest(split)),trajectory_sha256=sha(traj),lock_sha256=sha(p),finished=now()))
    finally:
        match.close()


def dispatch(job):
    r,split,arm,i=job; home=game(r,split,arm,i)
    if (home/'completed.json').exists():return
    home.mkdir(parents=True,exist_ok=True)
    for retry in range(4):
        attempt=1
        while (home/f'attempt-{attempt}').exists():attempt+=1
        folder=home/f'attempt-{attempt}';folder.mkdir(); started=now()
        with (folder/'process.log').open('x') as logfile:
            child=subprocess.run([NATIVE,Path(__file__).resolve(),'one',str(r),split,arm,str(i),str(attempt)],cwd=ROOT,env=dict(os.environ,SC2PATH=str(ROOT/'StarCraftII'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'),stdout=logfile,stderr=subprocess.STDOUT)
        write(folder/'exit.json',dict(started=started,finished=now(),code=child.returncode))
        if child.returncode==0:
            write(home/'completed.json',dict(attempt=attempt,result_sha256=sha(folder/'result.json')));return
        tail=(folder/'process.log').read_text(errors='replace')[-3000:]
        if not any(t in tail.lower() for t in ('nofreeport','timed out','timeout','websocket','connectionreset','connection refused','connection unexpectedly closed','port already','no valid port')) or retry==3: raise RuntimeError(f'{folder}: {tail}')


def batch(r,split,group,workers='10',count=None):
    chosen={'baseline':ARMS[:2],'fitted':ARMS[2:],'all':ARMS}[group]
    for a in chosen:guard(r,split,a)
    n=len(read(manifest(split))['episodes']); assert count is None or split=='development'; n=n if count is None else min(n,int(count))
    with ThreadPoolExecutor(max_workers=int(workers)) as pool:
        for _ in pool.map(dispatch,[(r,split,a,i) for i in range(1,n+1) for a in chosen]):pass
    print('Complete:',n*len(chosen),'native games',split,group)

if __name__=='__main__':
    op,*args=sys.argv[1:]; {'one':one,'batch':batch,'freeze':freeze,'release':release}[op](*args)
