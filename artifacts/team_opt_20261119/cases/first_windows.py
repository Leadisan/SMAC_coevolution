"""Counterfactual native one-step attacks at five prior development anchors."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OLD=ROOT/'artifacts/team_tactics_20261119'
EVAL=OLD/'eval'
sys.path.insert(0,str(EVAL))
import native
sys.path.insert(0,str(HERE.parent))
from first_shot import TeamPolicy

CASES=[(102100018,6,'u0'),(102100034,7,'u0'),(102100044,1,'u1'),
       (102100044,9,'u0'),(102100054,5,'u0')]


def folder(seed,step,owner):
    return HERE/str(seed)/(f'{step:03d}_{owner}' if step else 'reference')


def rows(path):
    with gzip.open(path,'rt') as stream:
        return [json.loads(v) for v in stream]


def native_game(seed,anchor,owner,where):
    sys.path.insert(0,str(ROOT/'artifacts/route_return_v2_20261119/evaluation'))
    from evaluate import previous_helpers
    helpers=previous_helpers()
    sys.path.insert(0,str(native.BASE/'runtime'))
    from timing_runtime import CONTRACT,make_policy,checksum,clean,digest
    from team_match import TeamMatch
    data=native.read(native.manifest('dev'))
    scene=next(s for s in data['episodes'] if s['sc2_seed']==seed)
    native.verify(native.read(native.arm_path('split_muster'))['sources'])
    ref_root=native.home('dev','split_muster',scene['index']+1)
    status=native.read(ref_root/'completion.json');ref=ref_root/str(status['attempt'])
    ref_game=native.read(ref/'result.json')
    assert native.sha(ref/'result.json')==status['sha']
    assert native.sha(ref/'trace.jsonl.gz')==ref_game['trace_sha']
    historic=rows(ref/'trace.jsonl.gz')
    match=TeamMatch(scene,data['env_args'],where,native.read(CONTRACT),make_policy('K1'),
                    plan='injured',rng_seed=seed)
    match.team=TeamPolicy('forced_case')
    match.team.forced=(anchor,owner) if anchor else None
    def memory():
        manager=match.manager
        outer={k:v for k,v in vars(manager).items() if k not in ('manager','commit_final_actions')}
        team=match.team.original.controller
        if team is None: plan=None
        else: plan=[vars(team.muster),vars(team.combat)]
        return checksum(clean([outer,vars(manager.manager),digest(match.policy.base.hidden),match.option,
                  match.accepted_move,match.previous,match.previous_public,plan,sorted(match.team.seen),match.rng.bit_generator.state]))
    try:
        assert match.initial_state_sha256==ref_game['episode']['initial_state_sha256']
        out=[]
        while not match.done:
            step=match.steps+1
            state=match.payload['state']
            before=memory()
            r,_=match.step()
            after=match.payload['state']
            def ally_info(actor):
                u=state['allies'][actor];v=after['allies'][actor]
                return dict(cd=u['weapon_cooldown_loops'],next_cd=v['weapon_cooldown_loops'],
                            hp=u['effective_health'],next_hp=v['effective_health'],next_alive=v['alive'])
            line=dict(step=step,before=r['before_sha256'],internal=before,actions=r['actions'],p0=r['p0'],
                   masks=r['masks'],native=r['native_submissions'],done=match.done,
                   tactic=dict(match.team.telemetry),allies={k:ally_info(k) for k in state['allies']},
                   limb=[sum(u['effective_health'] for u in after['allies'].values() if u['alive']),
                         sum(u['alive'] for u in after['allies'].values())])
            if not anchor or step<=anchor:
                old=historic[step-1]
                for k in ('step','before','p0','masks'):
                    assert line[k]==old[k],(seed,anchor,step,k)
                if step!=anchor: assert line['actions']==old['actions']
                else:
                    i=int(owner[1:]);assert line['tactic']['changed_owner']==owner
                    assert line['actions'][i]>=6 and old['actions'][i]<6
                    assert all(line['actions'][j]==old['actions'][j] for j in range(5) if j!=i)
            assert not r['observation_errors'] and all(mask[a] for mask,a in zip(r['masks'],r['actions']))
            out.append(line)
        assert match.team.changes==(1 if anchor else 0)
        replay=where/'episode.SC2Replay'
        result=match.finish(replay);audit=helpers.prior.verify_replay(replay,result['steps'])
        assert result['complete'] and native.sha(replay)==result['replay_sha256']==audit['replay_sha256']
        if not anchor:
            assert ref_game['episode']['outcome']==result['outcome'] and len(out)==len(historic)
        trace=where/'trace.json.gz'
        with gzip.open(trace,'wt') as stream:
            for r in out:stream.write(json.dumps(r,separators=(',',':'))+'\n')
        native.write(where/'result.json',dict(native=result,trace_sha256=native.sha(trace),archive=audit,
              history=ref_game['trace_sha'],implementation=native.sha(HERE.parent/'first_shot.py'),total_changed=match.team.changes))
    finally:match.close()


def dispatch(case):
    seed,step,actor=case
    parent=folder(seed,step,actor)
    if (parent/'completion.json').exists():return
    parent.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,SC2PATH=str(ROOT/'StarCraftII'),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',
             OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    for attempt in range(1,7):
        where=parent/f'attempt-{attempt}'
        if where.exists():continue
        where.mkdir()
        with (where/'sc2.log').open('x') as f:
            p=subprocess.run([native.NATIVE,__file__,'one',str(seed),str(step),actor,str(where)],stdout=f,stderr=subprocess.STDOUT,env=env)
        native.write(where/'exit.json',dict(returncode=p.returncode))
        if p.returncode==0:
            native.write(parent/'completion.json',dict(folder=where.name,result_sha=native.sha(where/'result.json')))
            return
        tail=(where/'sc2.log').read_text()[-2400:]
        if not any(s in tail.lower() for s in ('port','connection','websocket','timed out')):raise RuntimeError(tail)
    raise RuntimeError(f'No successful run: {case}')


def load(case):
    home=folder(*case); completion=native.read(home/'completion.json');dest=home/completion['folder']
    assert not native.read(dest/'exit.json')['returncode'] and native.sha(dest/'result.json')==completion['result_sha']
    result=native.read(dest/'result.json');assert native.sha(dest/'trace.json.gz')==result['trace_sha256']
    return rows(dest/'trace.json.gz'),result['native']


def report():
    cases=[]
    for seed,anchor,owner in CASES:
        base,old=load((seed,0,'_')); branch,new=load((seed,anchor,owner));i=int(owner[1:])
        assert all(a['internal']==b['internal'] and a['before']==b['before'] for a,b in zip(base[:anchor],branch[:anchor]))
        def local(trace):
            first=trace[anchor-1]
            stamps=[]
            for row in trace[anchor-1:anchor+3]:
                unit=row['allies'].get(owner)
                if unit and unit['next_alive'] and row['actions'][i]>=6 and row['native'][i]=='accepted' and unit['next_cd']>max(0,unit['cd']-8)+.5:
                    stamps.append(row['step'])
            return dict(action=first['actions'][i],owner=first['allies'][owner],
                        reset_after_attack_steps=stamps,
                        hp4=trace[min(anchor+2,len(trace)-1)]['allies'][owner]['next_hp'],
                        team_hp_alive4=trace[min(anchor+2,len(trace)-1)]['limb'])
        cases.append(dict(seed=seed,anchor=anchor,owner=owner,legal=base[anchor-1]['masks'][i],
               same_prefix_state_memory=True,extra_changes=0,front_support=branch[anchor-1]['tactic']['front_support'],
               move=local(base),attack=local(branch),old=old['outcome'],new=new['outcome']))
    native.write(HERE/'report.json',cases)
    for r in cases:print(r['seed'],r['anchor'],r['owner'],r['move']['action'],r['attack']['action'],
                          r['attack']['owner']['next_cd'],r['old'],r['new'])
if __name__=='__main__':
    if sys.argv[1]=='one':native_game(int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],Path(sys.argv[5]))
    elif sys.argv[1]=='run':
        unique=sorted({s for s,t,u in CASES})
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(dispatch,[(s,0,'_') for s in unique]+CASES))
        report()
    else:report()
