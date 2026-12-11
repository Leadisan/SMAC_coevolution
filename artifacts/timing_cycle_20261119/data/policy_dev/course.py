"""Fresh whole-game development curriculum with four predefined deployment thresholds."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from collect import ROOT, ADAPTER, RUNTIME, NATIVE, read, sha, write, visible_summary
STUDY=HERE.parent.parent
EVAL=STUDY/'evaluation'
MASTER=89560000
COUNT=64


def utc():
    return datetime.now(timezone.utc).isoformat()


def condition(key,op,val):
    return dict(feature=key,op=op,threshold=val)


def init():
    sys.path.insert(0,str(ADAPTER))
    from bridge.scenarios import generate_manifest, validate_manifest
    env=read(HERE.parent/'manifest.json')['env_args']
    m=generate_manifest(env,COUNT,MASTER);validate_manifest(m)
    prior=dict(read(EVAL/'history.json'))
    for p in sorted((EVAL/'manifests').glob('*.json'))+[HERE.parent/'manifest.json']:
        prior[str(p.relative_to(ROOT))]=sha(p)
    duplicate_seeds=set();duplicate_configs=set()
    for name,digest in prior.items():
        p=ROOT/name; assert sha(p)==digest
        for e in read(p)['episodes']:
            duplicate_seeds.add(e['sc2_seed']); duplicate_configs.add(e['sha256'])
    assert len({e['sha256'] for e in m['episodes']})==COUNT
    for e in m['episodes']:
        assert e['sc2_seed'] not in duplicate_seeds and e['sha256'] not in duplicate_configs
    plans={'P0':[], 'fit_distance':[condition('target_distance','ge',1.15),condition('target_distance','le',4.89)],
           'glm_distance':[condition('target_distance','ge',3.3),condition('target_distance','le',4.3)],
           'ally_ready':[condition('ally_ready_on_target','ge',1)],'no_lower':[condition('n_lower_routes','le',0)]}
    assert plans['fit_distance']==read(STUDY/'learning/round_002/policy.json')['clauses']
    manifest_path=HERE/'manifest.json'; plan_path=HERE/'plans.json'; lock=HERE/'freeze.json'
    if lock.exists():
        guard(); assert m==read(manifest_path) and plans==read(plan_path)
        return
    write(manifest_path,m); write(plan_path,plans)
    sources=dict(read(EVAL/'baseline_lock.json')['source'])
    for p in (Path(__file__).resolve(),HERE.parent/'collect.py',plan_path,manifest_path,STUDY/'learning/round_002/policy.json'):
        sources[str(p.relative_to(ROOT))]=sha(p)
    assert all(sha(ROOT/k)==h for k,h in sources.items())
    write(lock,dict(created_utc=utc(),study='Development whole-game curriculum, no confirmation use',master_seed=MASTER,
        library='K1 frozen direction model seed 172',n=COUNT,arms=list(plans),threads_limit=10,
        ranking='All four fixed plans compared against P0 via complete per-scene paired win differences; arm selection exploratory.',
        triggers='All subsequent eligible starts evaluated under the same condition, at most one consecutive deferred decision.',
        source=sources,exclusion_manifests=prior,unique_prior_configs=len(duplicate_configs),unique_prior_seeds=len(duplicate_seeds)))


def guard():
    lock=read(HERE/'freeze.json')
    assert all(sha(ROOT/p)==h for p,h in lock['source'].items()),'frozen code or schedule changed'


def one(scene,arm):
    guard(); m=read(HERE/'manifest.json'); cfg=m['episodes'][scene-1]
    clauses=read(HERE/'plans.json')[arm]
    folder=HERE/'games'/f'{scene:03d}'/arm;path=folder/'receipt.json'
    trace=folder/'trace.json.gz'; replay=folder/'episode.SC2Replay'
    if path.exists():
        rec=read(path); assert sha(trace)==rec['trace_sha256'] and sha(replay)==rec['episode']['replay_sha256']
        return
    folder.mkdir(parents=True,exist_ok=True)
    if replay.exists():
        replay.rename(folder/f'incomplete-{time.time_ns()}.SC2Replay')
    sys.path.insert(0,str(RUNTIME))
    from timing_runtime import TimingMatch, make_policy, CONTRACT, matches_timing, compile_timing
    sys.path.insert(0,str(ROOT/'artifacts/route_return_v2_20261119/evaluation'))
    from evaluate import previous_helpers
    helpers=previous_helpers()
    gate={'clauses':clauses};compiled=compile_timing(gate)
    match=TimingMatch(cfg,m['env_args'],folder,read(CONTRACT),make_policy('K1',seed=172),plan='injured',rng_seed=cfg['sc2_seed'],timing=gate)
    rows=[]
    try:
        while not match.done:
            before=visible_summary(match.payload);row,_=match.step()
            row.update(public_before=before,public_after=visible_summary(match.payload))
            assert not row['observation_errors'] and all(mask[a] for mask,a in zip(row['masks'],row['actions']))
            assert row['timing_deferred']==(row['timing_choice_eligible'] and matches_timing(row['timing_features'],compiled))
            if row['timing_deferred']:
                assert row['actions']==row['base_actions'] and not row['started']
                assert not rows or not rows[-1]['timing_deferred']
            rows.append(row)
        epi=match.finish(replay); archive=helpers.prior.verify_replay(replay,epi['steps'])
        assert epi['complete'] and epi['sc2_seed']==cfg['sc2_seed'] and epi['scenario_sha256']==cfg['sha256']
        assert epi['steps']==len(rows) and rows[-1]['terminated'] and sha(replay)==archive['replay_sha256']==epi['replay_sha256']
    finally:
        match.close()
    write(trace,rows)
    write(path,dict(scene=scene,arm=arm,episode=epi,archive=archive,trace_sha256=sha(trace),freeze_sha256=sha(HERE/'freeze.json'),
                    choices=sum(r['timing_choice_eligible'] for r in rows),deferred_steps=[r['step'] for r in rows if r['timing_deferred']],
                    finished_utc=utc()))


def dispatch(job):
    scene,arm=job; log=HERE/'logs'/f'{scene:03d}-{arm}.log';log.parent.mkdir(exist_ok=True)
    env=dict(os.environ,SC2PATH=str(ROOT/'StarCraftII'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    for k in range(4):
        with log.open('a') as out:
            proc=subprocess.run([str(NATIVE),str(Path(__file__).resolve()),'one',str(scene),arm],cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT)
        if not proc.returncode:return
        tail=log.read_text(errors='replace')[-3000:]
        if not any(v in tail.lower() for v in ('connection','free port','websocket','portfinder','timed out')):
            raise RuntimeError(f'{scene} {arm}: {tail}')
        time.sleep(k+1)
    raise RuntimeError(tail)


if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='init':init()
    elif cmd=='one':one(int(sys.argv[2]),sys.argv[3])
    elif cmd=='batch':
        guard();workers=int(sys.argv[2]);assert 1<=workers<=10
        arms=list(read(HERE/'plans.json'));tasks=[(i,k) for i in range(1,COUNT+1) for k in arms]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i,_ in enumerate(pool.map(dispatch,tasks),1):
                if i%40==0:print(i,'/320',flush=True)
