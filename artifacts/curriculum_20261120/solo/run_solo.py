"""Exact native 5v5 prefixes and paired persistent single-agent SMACv2 interventions."""
import hashlib
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from solo_skill import SoloSkill

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = ROOT/'artifacts'
HIST = ART/'vision_advance_20261120/eval'
sys.path[:0] = [str(ART/'vision_advance_20261120/audit'), str(ART/'team_tactics_20261119'),
                str(ART/'team_tactics_20261119/eval'), str(ART/'route_return_v2_20261119/evaluation')]
from behavior import read_game
from evaluate import previous_helpers
from split_muster import TeamPolicy


def read(p):
    return json.loads(p.read_text())


def write(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(p)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare():
    from bridge.scenarios import generate_manifest, validate_manifest
    end = read(ART/'opponent_skill_audit_20261120/local/endgame.json')['cases']
    cases = [dict(split=c['split'],scene=c['scene'],step=c['first_decision'],seed=c['seed'],
              own=c['friendly'],enemy=c['enemy']) for c in end if c.get('one_vs_one_at_decision') and c['split'] in ('D1','D2')]
    fresh = generate_manifest(read(HIST/'manifests/D1.json')['env_args'], 96, 140620000)
    validate_manifest(fresh)
    write(HERE/'fresh.json', fresh)
    write(HERE/'protocol.json',dict(dev=cases, fresh_seed=140620000,fresh_n=96,
        sources={str(p.relative_to(ROOT)):sha(p) for p in (HIST/'arms/split_muster.json',HIST/'manifests/D1.json',
            HIST/'manifests/D2.json',HERE/'fresh.json',HERE/'solo_skill.py')},
        gates='Select per own-enemy type on D1+D2 only; require at least 3 true endgames and positive net paired wins or at least 2 cases with improved net exchange at 4 steps and no worse wins or local exchanges. Compare immediate whole-game deployment on independent fresh scenes including near-duels with unseen enemies. Preserve baseline in cells lacking support; no upgrade without independent replication and no held-out whole-game net loss.'))
    print(len(cases), 'dev natural duels, 96 fresh scenes',flush=True)


def snapshot(match):
    # Offline label only. The public action policy never receives either native roster.
    def side(units):
        return {i:(float(u.health+u.shield) if u.health>0 else 0,
                   float(u.weapon_cooldown)) for i,u in units.items()}
    return side(match.env.agents),side(match.env.enemies)


def hp(pair):
    return [round(sum(v[0] for v in side.values()),3) for side in pair]


def shots(a,b):
    return [sum(now[i][0]>0 and now[i][1]>max(0,old[i][1]-8)+.25 for i in old if old[i][0]>0)
            for old,now in zip(a,b)]


def run_game(stage, idx, arm, folder):
    prior = previous_helpers().prior
    sys.path.insert(0,str(ART/'timing_cycle_20261119/runtime'))
    from timing_runtime import CONTRACT, make_policy, checksum, clean
    from team_match import TeamMatch
    proto = read(HERE/'protocol.json')
    for name,digest in {**proto['sources'],**read(HIST/'arms/split_muster.json')['sources']}.items():
        assert sha(ROOT/name)==digest, name
    ref=None
    if stage=='dev':
        c=proto['dev'][idx]
        man=read(HIST/'manifests'/f"{c['split']}.json")
        scene=man['episodes'][c['scene']-1]
        ep,ref=read_game(c['split'],'split_muster',c['scene'])
        start=c['step']
    else:
        man=read(HERE/({'extra':'extra.json','confirm2':'fresh2.json','target2':'target2.json','coverage3':'coverage3.json'}.get(stage,'fresh.json')))
        scene=man['episodes'][idx]
        start=1
    seed=scene['sc2_seed']
    selection=read(HERE/'frozen.json')['policy'] if arm=='frozen' else {'*':arm}
    from glm_duel import GlmDuel
    skill=GlmDuel(selection)
    class Team(TeamPolicy):
        def __init__(self):
            super().__init__('split_muster')
        def act(self,payload,base_actions):
            incumbent=super().act(payload,base_actions)
            return skill.act(payload,incumbent) if t>=start else incumbent
    match=TeamMatch(scene,man['env_args'],folder,read(CONTRACT),make_policy('K1'),plan='injured',rng_seed=seed)
    match.team=Team()
    windows=[]
    eligible_count=0
    changed_count=0
    first_change=None
    window_start=None
    memory=None
    branch_memory=None
    branch_at=int(os.environ['SOLO_BRANCH_AT']) if stage=='coverage3' and 'SOLO_BRANCH_AT' in os.environ else None
    branch_prefix=hashlib.sha256()
    prefix=hashlib.sha256()
    try:
        if ref: assert match.initial_state_sha256==ep['initial_state_sha256']
        while not match.done:
            t=match.steps+1
            before=snapshot(match)
            if (t==start and ref) or t==branch_at:
                manager=match.manager
                outer={k:v for k,v in vars(manager).items() if k not in ('manager','commit_final_actions')}
                ctl=match.team.controller
                team_memory=([vars(ctl.muster),vars(ctl.combat)] if hasattr(ctl,'muster') else vars(ctl)) if ctl else None
                memory_now=checksum(clean([outer,vars(manager.manager),match.policy.base.hidden.tolist(),match.option,
                     match.accepted_move,match.previous,match.previous_public,team_memory,match.rng.bit_generator.state]))
                if t==branch_at:branch_memory=memory_now
                else:memory=memory_now
            row,_=match.step()
            if branch_at and t<=branch_at:
                branch_prefix.update(json.dumps([row['before_sha256'],row['p0'],row['masks']],separators=(',',':')).encode())
                if t<branch_at:branch_prefix.update(bytes(row['actions']))
            entry=skill.observation
            if ref and (t<=start or arm=='baseline'):
                r=ref[t-1]
                assert (row['before_sha256'],row['p0'],row['masks'])==(r['before'],r['p0'],r['masks']),t
                if t<start or arm=='baseline':
                    assert row['actions']==r['actions'],t
            assert not row['observation_errors'] and all(mask[a] for mask,a in zip(row['masks'],row['actions']))
            after=snapshot(match)
            if entry:
                eligible_count+=1
                if entry['old']!=entry['new']:
                    changed_count+=1
                    if first_change is None:
                        first_change=t
            if window_start is None and (t==start and ref or entry):
                window_start=t
            if window_start is None or t<=window_start:
                prefix.update(json.dumps([row['before_sha256'],row['p0'],row['masks']],separators=(',',':')).encode())
                if t!=window_start:prefix.update(bytes(row['actions']))
            if window_start is not None:
                windows.append(dict(t=t,obs=entry,hp0=hp(before),hp1=hp(after),shots=shots(before,after),
                    actual_living=[sum(v[0]>0 for v in side.values()) for side in before],orders=row['actions']))
        result=match.finish(folder/'episode.SC2Replay')
        assert result['complete'] and result['balance_audit']['passed']
        assert prior.verify_replay(folder/'episode.SC2Replay',result['steps'])['replay_sha256']==result['replay_sha256']
        if ref and arm=='baseline':
            assert (result['outcome'],result['steps'])==(ep['outcome'],ep['steps'])
        write(folder/'result.json',dict(stage=stage,index=idx,seed=seed,mode=arm,start=window_start,first_change=first_change,
             eligible_count=eligible_count,changed=changed_count,initial=match.initial_state_sha256,
             prefix=prefix.hexdigest(),memory=memory,branch_step=branch_at,branch_memory=branch_memory,
             branch_prefix=branch_prefix.hexdigest() if branch_at else None,steps=result['steps'],outcome=result['outcome'],
             replay=result['replay_sha256'],windows=windows))
    finally:
        match.close()


def job(task):
    stage,idx,arm=task
    folder=HERE/'games'/stage/f'{idx:03}'/arm
    if (folder/'result.json').exists():return
    folder.mkdir(parents=True, exist_ok=True)
    # SC2/protobuf emit large logs on stdout and stderr; preserve per-game logs.
    stdout,stderr=os.dup(1),os.dup(2)
    try:
        with (folder/'native.log').open('a') as log:
            os.dup2(log.fileno(),1);os.dup2(log.fileno(),2)
            for attempt in range(4):
                try:
                    run_game(stage,idx,arm,folder)
                    return
                except Exception as exc:
                    traceback.print_exc(file=log);log.flush()
                    if not any(x in str(exc).lower() for x in ('connection','socket','port','timeout','timed out')) or attempt==3:raise
    finally:
        os.dup2(stdout,1);os.dup2(stderr,2);os.close(stdout);os.close(stderr)


def batch(stage,arms,n,workers,offset=0):
    jobs=[(stage,i,arm) for i in range(int(offset),int(offset)+int(n)) for arm in arms.split(',')]
    with ProcessPoolExecutor(max_workers=int(workers)) as pool:
        futures=[pool.submit(job,task) for task in jobs]
        for i,done in enumerate(as_completed(futures),1):
            done.result()
            if i%20==0 or i==len(jobs):print(stage,i,'/',len(jobs),flush=True)


if __name__=='__main__':
    os.environ.update(SC2PATH=str(ROOT/'StarCraftII'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    if sys.argv[1]=='prepare':
        sys.path.insert(0,str(ROOT/'SMAC_skills/sc2_skill_adapter'))
        prepare()
    elif sys.argv[1]=='batch':
        batch(*sys.argv[2:])
