"""One-action native forks from development trajectories, with one identical continuation rule."""
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from prior import HERE, ROOT, OLD, EVAL, META, load, read, sha, write
sys.path[:0]=[str(EVAL), str(OLD/'learning')]
from evaluate import CONTRACT, NATIVE, memory_key, prior as archive
from route_runtime import RouteMatch, RoutePolicy, prior as geom

class Intervention(RoutePolicy):
    def act(self, obs, mask, rng, deterministic):
        a, lp, h=super().act(obs, mask, rng, deterministic)
        if self.force is not None:
            assert self.last['route_eligible'] and mask[self.force]
            self.last['route_used']=True
            return self.force, 0., h
        return a, lp, h

def destination(folder, n, action):
    return folder/f'{n:02d}'/f'action-{action}'

def one(n, action, out):
    out.mkdir(parents=True, exist_ok=True)
    if (out/'result.json').exists():
        return
    case=read(HERE/'anchors.json')[n]
    spec=read(EVAL/'development_manifest.json')
    scene,step,arm=case['scene'],case['step'],case['arm']
    reference,source,sourcepath=load(arm,scene)
    config=spec['episodes'][scene-1]
    policy=Intervention()
    match=RouteMatch(config,spec['env_args'],out,read(CONTRACT),policy,plan='injured',rng_seed=config['sc2_seed'])
    assert source['episode']['initial_state_sha256']==match.initial_state_sha256
    episode=None
    rows=[]
    anchor=None
    health=[]
    try:
        while not match.done:
            index=match.steps+1
            ref=reference[index-1] if index<=step else None
            policy.force=action if index==step else None
            policy.mode='parent' if index<=step and arm=='injured_parent_172' else 'heuristic'
            manager=memory_key(match.manager) if index<=step else None
            before=match.payload
            row,_=match.step()
            if index<=step:
                row['manager_sha256']=manager
                for key in META:
                    assert row.get(key)==ref.get(key),(index,key)
                if index<step:
                    assert row['actions']==ref['actions'] and row['option_end']==ref['option_end']
                else:
                    assert row['route_eligible'] and row['owner_action']==action
                    assert all(x==ref['actions'][i] for i,x in enumerate(row['actions']) if i!=row['owner'])
                    aid=f"u{row['owner']}"; eid=f"e{row['target']}"
                    state=before['state']; enemy=state['visible_enemies'][eid]; unit=state['allies'][aid]
                    locs={a:geom.predicted_move(state,aid,a)['destination'] for a in case['directions']}
                    dist={a:math.dist(pos,enemy['position']) for a,pos in locs.items()}
                    anchor=dict(owner=row['owner'],target=row['target'],id=row['invocation'],
                       owner_tag=unit['tag'],target_tag=enemy['tag'],owner_position=unit['position'],target_position=enemy['position'],
                       relation=state['relations'][aid][eid],projected_distance=dist,cd=row['owner_cd'],
                       before_sha256=row['before_sha256'],hidden=row['parent_hidden_before_sha256'],manager=manager,
                       rule=ref['owner_action'])
            if anchor is not None and index<step+4:
                u=match.payload['state']['allies'][f"u{anchor['owner']}"]
                assert u['tag']==anchor['owner_tag']
                health.append(dict(step=index,alive=u['alive'],ratio=u['effective_health']/(u['max_shield']+u['max_health'])))
            rows.append(row)
        replay=out/'episode.SC2Replay'
        episode=match.finish(replay)
        receipt=archive.verify_replay(replay,episode['steps'])
    finally:
        match.close()
    path=out/'trajectory.jsonl.gz'
    with gzip.open(path,'wt') as f:
        for r in rows:
            f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    selected=rows[step-1]
    after=[r for r in rows[step:] if r['invocation']==anchor['id']]
    w=[selected]+after
    stats=dict(action=action,position_changed=selected['route']['displaced'], accepted=selected['native_submissions'][anchor['owner']],
            projected=selected['route']['projected_exposure'],start=selected['route']['standing_exposure'],
            observed=selected['route']['same_roster_observed_exposure'],same_roster=selected['route']['same_visible_roster'],
            safer=selected['route']['move_accepted'] and selected['route']['displaced'] and selected['route']['same_roster_observed_lower'] is True,
            hp0=selected['owner_hp_before'],hp1=selected['owner_hp_after'],exit_hp=w[-1]['owner_hp_after'],fixed_window_hp=health,
            bound_legal_steps=[r['step'] for r in after if r['masks'][anchor['owner']][6+anchor['target']]],
            bound_ready_steps=[r['step'] for r in after if r['owner_cd']<=8 and r['masks'][anchor['owner']][6+anchor['target']]],
            bound_reset_steps=[r['step'] for r in after if r['return_eligible'] and r['bound_attack_reset']],
            end=w[-1]['option_end'],exit_step=w[-1]['step'],outcome=episode['outcome'])
    write(out/'result.json',dict(case=case,anchor=anchor,stats=stats,verified_prefix=step-1,other_four_unchanged=True,
          policy_after='injured_human_172',development_source=sourcepath,manifest=sha(EVAL/'development_manifest.json'),episode=episode,
          replay=receipt,trajectory_sha256=sha(path)))

def dispatch(job):
    n,a=job
    folder=destination(HERE/'games',n,a)
    if (folder/'result.json').exists():
        return
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/'process.log').open('w') as f:
        p=subprocess.run([str(NATIVE),str(Path(__file__).resolve()),'one',str(n),str(a)],
            cwd=ROOT,env=dict(os.environ,SC2PATH=str(ROOT/'StarCraftII'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
                 MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'),stdout=f,stderr=subprocess.STDOUT)
    if p.returncode:
        raise RuntimeError(f'{folder} exit {p.returncode}: '+(folder/'process.log').read_text(errors='replace')[-1800:])

if __name__=='__main__':
    op=sys.argv[1]
    if op=='one':
        n,a=map(int,sys.argv[2:])
        one(n,a,destination(HERE/'games',n,a))
    elif op=='all':
        cases=read(HERE/'anchors.json')
        jobs=[(i,a) for i in [len(cases)-1,*range(len(cases)-1)] for a in [*cases[i]['directions'],1]]
        with ThreadPoolExecutor(max_workers=9) as pool:
            for _ in pool.map(dispatch,jobs):pass
