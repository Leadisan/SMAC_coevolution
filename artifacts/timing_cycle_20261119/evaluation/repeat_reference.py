"""Prospective exploratory direct contrast of once vs repeated narrow-band timing on fresh_003."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from layout import CONTRACT, HERE, NATIVE, OLD, ROOT, STUDY, game, lock, manifest, now, read, rnd, sha, write
from engine import guard as check_primary

SPLIT='fresh_003'
ARM='K1_R003_repeat'
DEST=rnd(4)/'repeat_reference'
SEAL=DEST/'protocol.json'
SELF=Path(__file__).resolve()


def freeze():
    p3=read(lock(3,'K1_Pr'));p4=read(lock(4,'K1_Pr'))
    assert p3['clauses']==p4['clauses'] and p4['max_deferrals_per_game']==1
    refs={str(p.relative_to(ROOT)): sha(p) for p in (SELF,lock(3,'K1_Pr'),lock(4,'K1_Pr'),manifest(SPLIT))}
    assert all(sha(ROOT/p)==h for p,h in p3['source'].items())
    assert len(read(manifest(SPLIT))['episodes'])==300
    if SEAL.exists():
        assert read(SEAL)['source']==refs
        return
    write(SEAL,dict(utc=now(),split=SPLIT,role='Extra exploratory comparator, external to the four primary arms and admission gates.',
        arm=ARM,primary_candidate='K1_Pr R004 once',source=refs,frozen_r003=sha(lock(3,'K1_Pr')),clauses=p3['clauses'],
        study='Same 300 paired scenarios, original frozen K1-172/R003 repeated timing vs K1-172/R004 once. Preserve all untriggered scenes.',
        statistics='R004 once minus R003 repeated: paired win gain/loss counts, net as percentage-point difference; percentile 95% paired whole-scene bootstrap with seed 20965503 and 50,000 replicates; exploratory exact two-sided conditional McNemar p (no adjustment). No release or baseline changes.',
        blocking='Start only after fresh_003 is explicitly released for R004. Never open individual held-out trajectories for feedback.',
        manifest=sha(manifest(SPLIT))))


def guard():
    proto=read(SEAL)
    assert all(sha(ROOT/key)==val for key,val in proto['source'].items())
    r3=read(lock(3,'K1_Pr')); assert all(sha(ROOT/key)==val for key,val in r3['source'].items())
    check_primary(4,SPLIT,'K1_Pr')
    return proto


def one(i,attempt):
    proto=guard();m=read(manifest(SPLIT));cfg=m['episodes'][i-1]
    sys.path.insert(0,str(OLD/'evaluation'))
    from evaluate import previous_helpers
    helpers=previous_helpers()
    sys.path.insert(0,str(STUDY/'runtime'))
    from timing_runtime import TimingMatch, make_policy,compile_timing,matches_timing
    folder=DEST/'games'/f'{i:03d}'/f'attempt-{attempt}'
    cond={'clauses':proto['clauses']};compiled=compile_timing(cond)
    match=TimingMatch(cfg,m['env_args'],folder,read(CONTRACT),make_policy('K1'),plan='injured',
                      rng_seed=cfg['sc2_seed'],timing=cond)
    deferrals=0;first=None
    try:
        trace=folder/'trajectory.jsonl.gz'
        with gzip.open(trace,'xt') as out:
            while not match.done:
                row,_=match.step()
                assert not row['observation_errors'] and all(mask[a] for mask,a in zip(row['masks'],row['actions']))
                assert row['timing_deferred']==bool(row['timing_choice_eligible'] and matches_timing(row['timing_features'],compiled))
                if row['timing_deferred']:
                    assert row['actions']==row['base_actions']
                    deferrals+=1
                    if first is None:first=row['step']
                out.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        replay=folder/'episode.SC2Replay';epi=match.finish(replay);archive=helpers.prior.verify_replay(replay,epi['steps'])
        assert epi['complete'] and epi['sc2_seed']==cfg['sc2_seed'] and epi['scenario_sha256']==cfg['sha256']
        assert sha(replay)==epi['replay_sha256']==archive['replay_sha256']
        write(folder/'result.json',dict(arm=ARM,scene=i,split=SPLIT,episode=epi,archive=archive,deferrals=deferrals,
            first_deferred=first,manifest_sha256=sha(manifest(SPLIT)),trajectory_sha256=sha(trace),lock_sha256=sha(SEAL),finished=now()))
    finally:match.close()


def dispatch(i):
    home=DEST/'games'/f'{i:03d}'
    if (home/'completed.json').exists():return
    home.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,SC2PATH=str(ROOT/'StarCraftII'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
             MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    for retry in range(4):
        attempt=1
        while (home/f'attempt-{attempt}').exists():attempt+=1
        folder=home/f'attempt-{attempt}';folder.mkdir();started=now()
        log=folder/'process.log'
        with log.open('x') as out:
            child=subprocess.run([NATIVE,SELF,'one',str(i),str(attempt)],cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
        write(folder/'exit.json',dict(started=started,finished=now(),code=child.returncode))
        if not child.returncode:
            write(home/'completed.json',dict(attempt=attempt,result_sha256=sha(folder/'result.json')));return
        tail=log.read_text(errors='replace')[-3000:]
        if retry==3 or not any(v in tail.lower() for v in ('connection','free port','websocket','portfinder','timed out')):
            raise RuntimeError(f'{folder}: {tail}')


def batch(workers):
    assert 1<=int(workers)<=8;guard()
    with ThreadPoolExecutor(max_workers=int(workers)) as pool:
        for i,_ in enumerate(pool.map(dispatch,range(1,301)),1):
            if i%50==0:print(i,'of 300',flush=True)


def checked(folder):
    complete=read(folder/'completed.json');attempt=folder/f"attempt-{complete['attempt']}"
    assert read(attempt/'exit.json')['code']==0 and sha(attempt/'result.json')==complete['result_sha256']
    rec=read(attempt/'result.json');epi=rec['episode']
    assert epi['complete'] and epi['replay_sha256']==rec['archive']['replay_sha256']==sha(attempt/'episode.SC2Replay')
    assert rec['trajectory_sha256']==sha(attempt/'trajectory.jsonl.gz') and rec['manifest_sha256']==sha(manifest(SPLIT))
    return rec


def report():
    import numpy as np
    guard(); confirmed=read(rnd(4)/f'{SPLIT}_report.json')
    assert confirmed['scenes']==300 and confirmed['round']==4
    pairs=[];Win=lambda ep:int(ep['outcome']=='win')
    m=read(manifest(SPLIT))
    for idx,cfg in enumerate(m['episodes'],1):
        ordinary=checked(DEST/'games'/f'{idx:03d}');once=checked(game(4,SPLIT,'K1_Pr',idx))
        a,b=ordinary['episode'],once['episode']
        assert ordinary['arm']==ARM and once['arm']=='K1_Pr' and ordinary['split']==once['split']==SPLIT
        assert ordinary['lock_sha256']==sha(SEAL) and once['lock_sha256']==sha(lock(4,'K1_Pr'))
        assert a['initial_state_sha256']==b['initial_state_sha256'] and a['scenario_sha256']==b['scenario_sha256']==cfg['sha256']
        assert a['sc2_seed']==b['sc2_seed']==cfg['sc2_seed']
        assert ordinary['first_deferred']==b['timing_once_first_step']
        assert int(ordinary['deferrals']>0)==b['timing_once_deferrals']
        if ordinary['deferrals']<=1:
            assert a['outcome']==b['outcome'] and a['steps']==b['steps']
        pairs.append((Win(a),Win(b),ordinary['deferrals'],b['timing_once_deferrals']))
    x=np.asarray(pairs);d=x[:,1]-x[:,0];c=Counter(map(int,d));g,l=c[1],c[-1];n=g+l
    p=min(1.,2*sum(math.comb(n,i) for i in range(min(g,l)+1))/2**n) if n else 1.
    rng=np.random.default_rng(20965503);boots=[]
    for _ in range(500):
        boots.extend(d[rng.integers(0,len(d),(100,len(d)))].mean(axis=1))
    interval=list(map(float,np.quantile(boots,[.025,.975])))
    assert confirmed['wins_by_arm']['K1_Pr']==int(x[:,1].sum())
    report=dict(split=SPLIT,analysis='Exploratory direct contrast, once minus repeated.',scenes=len(pairs),additional_native_games=300,
        wins={'R003_repeated':int(x[:,0].sum()),'R004_once':int(x[:,1].sum())},gained_wins=g,lost_wins=l,
        unchanged=c[0],net_wins=g-l,mean_win_difference=float(d.mean()),paired_bootstrap_95pct=interval,exact_two_sided_p=p,
        triggered_scenes=int(np.sum(x[:,2]>0)),repeat_more_than_once_scenes=int(np.sum(x[:,2]>1)),
        total_deferrals={'R003_repeated':int(x[:,2].sum()),'R004_once':int(x[:,3].sum())},protocol_sha256=sha(SEAL),
        primary_four_arm_report_sha256=sha(rnd(4)/f'{SPLIT}_report.json'),finished_utc=now())
    write(DEST/'report.json',report);print(report,flush=True)


if __name__=='__main__':
    op,*args=sys.argv[1:]
    if op=='freeze':freeze()
    if op=='one':one(*map(int,args))
    if op=='batch':batch(*args)
    if op=='report':report()
