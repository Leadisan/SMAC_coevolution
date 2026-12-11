"""Native reset-and-prefix replay of return choices in SMACv2."""
import gzip
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[1]
PRIOR = ROOT/'artifacts/phase_return_20261118'
sys.path[:0] = [str(PRIOR/'analysis'),str(PRIOR/'evaluation'),str(PRIOR/'learning')]
from return_rule import ReturnRule
from phase_runtime import PhaseMatch
from evaluate import CONTRACT,NATIVE,verify_replay
from bridge.scenarios import validate_manifest


def read(path):
    return json.loads(path.read_text())


def dump(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(data):
    if isinstance(data,dict):
        return {str(k):normalized(v) for k,v in data.items() if k!='unit_value_evaluation_ms'}
    if isinstance(data,(tuple,list)):
        return [normalized(v) for v in data]
    if isinstance(data,set):
        return sorted(normalized(v) for v in data)
    return data


def obj_hash(data):
    encoded=json.dumps(normalized(data),sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def hp_ratio(record):
    return record['effective_health']/(record['max_health']+record['max_shield'])


def outcome_state(match):
    # Access native, potentially non-visible HP solely for post-hoc outcomes.
    def side(units):
        hp = [max(0.,u.health+u.shield) if u.health>0 else 0. for i,u in sorted(units.items())]
        return hp
    return {'ally_hp':side(match.env.agents),'enemy_hp':side(match.env.enemies)}


class ObservedManager:
    """Save the exact proposal from the one original call, before the owner override."""
    def __init__(self,manager,match):
        self.original=manager
        self.match=match

    def __getattr__(self,key):
        return getattr(self.original,key)

    def step(self,payload,count):
        actions,telemetry=self.original.step(payload,count)
        self.match.live_rules=list(map(int,actions))
        return actions,telemetry

    def fingerprint(self):
        upper={k:v for k,v in vars(self.original).items() if k!='manager'}
        return obj_hash([upper,vars(self.original.manager)])


def facts(match,mask):
    owner,target,elapsed=match.option
    s=match.payload['state']
    aid,eid=f'u{owner}',f'e{target}'
    own=s['allies'][aid]
    enemies=s['visible_enemies']
    rel=s['relations'][aid]
    legal=[int(a) for a in range(6,11) if mask[a]]
    assert 6+target in legal
    other=[a for a in legal if a!=6+target]
    rule=match.live_rules[owner]
    alt=rule if rule in other else min(other,key=lambda a:(rel[f'e{a-6}']['distance'],a),default=None)
    threat=[rel.get(e,{}).get('in_enemy_weapon_range') for e in enemies]
    attacking=sum(a==6+target for i,a in enumerate(match.live_rules) if i!=owner)
    capable=sum(bool(s['relations'].get(f'u{i}',{}).get(eid,{}).get('smac_attack_available'))
                for i in range(5) if i!=owner)
    return dict(step=match.steps+1,invocation=match.invocations,owner=owner,target=target,elapsed=elapsed,
        owner_cd=own['weapon_cooldown_loops'],owner_hp_ratio=hp_ratio(own),owner_tag=own['tag'],target_tag=enemies[eid]['tag'],
        exposure=None if None in threat else sum(threat),legal_attacks=legal,bound_hp_ratio=hp_ratio(enemies[eid]),
        rule_action=rule,alternate_action=alt,alternate_hp_ratio=hp_ratio(enemies[f'e{alt-6}']) if alt is not None else None,
        ally_bound_attackers=attacking,other_legal_bound_attackers=capable,
        bound_distance=rel[eid]['distance'],visible_enemies=len(enemies),owner_legal_mask=list(map(int,mask)))


class Intervention(ReturnRule):
    def __init__(self,which='reference',fork=None,selector=None):
        self.which=which
        self.fork=fork
        self.selector=selector
        self.handback_invocation=None
        self.last_eligible_inv=None
        super().__init__()

    def act(self,obs,mask,rng,deterministic):
        a,logp,hidden=super().act(obs,mask,rng,deterministic)
        match=self.match
        self.facts_this_step=None
        self.execution='walker' if not self.last['eligible'] else 'immediate'
        if self.last['eligible'] and self.last_eligible_inv!=match.invocations:
            self.last_eligible_inv=match.invocations
            current=facts(match,mask)
            self.facts_this_step=current
            action=self.selector(current) if self.selector else self.which if current['step']==self.fork else 'reference'
            if action=='wait':
                a=1
                self.execution='wait'
            elif action=='switch':
                a=current['alternate_action']
                assert a is not None
                self.execution='switch'
            elif action=='handoff':
                self.handback_invocation=match.invocations
            else:
                assert action in ('reference','immediate',None)
        if self.handback_invocation==match.invocations:
            a=match.live_rules[match.option[0]]
            self.execution='handoff'
        assert mask[a]
        return a,logp,hidden


class BranchMatch(PhaseMatch):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.manager=ObservedManager(self.manager,self)
        self.policy.match=self
        self.caps={'ally':[u.health_max+u.shield_max for _,u in sorted(self.env.agents.items())],
                   'enemy':[u.health_max+u.shield_max for _,u in sorted(self.env.enemies.items())]}

    def step(self,deterministic=True):
        memory=self.manager.fingerprint()
        native_before=outcome_state(self)
        row,token=super().step(deterministic)
        row.update(manager_before_sha256=memory,native_outcome_before=native_before,native_outcome_after=outcome_state(self))
        row['anchor']=self.policy.facts_this_step if row['owner'] is not None else None
        row['execution']=self.policy.execution if row['owner'] is not None else 'team_rule'
        if row['owner'] is not None:
            assert self.live_rules[row['owner']]==row['owner_rule_action']
        return row,token


def folder(split,scene,which='reference',fork=None):
    p=HERE/split/f'scene-{scene:03}'
    return p/'reference' if which=='reference' else p/f'step-{fork:03}'/which


def read_rows(folder):
    with gzip.open(folder/'trajectory.jsonl.gz','rt') as f:
        return [json.loads(l) for l in f]


CORE=('step','before_sha256','masks','base_actions','actions','base_skill','invocation','owner','target','elapsed','option_end','native_submissions','reward_env','parent_hidden_before_sha256','parent_hidden_after_sha256','phase_prior_accepted_move','phase_eligible','native_response_codes')
BEFORE=('before_sha256','manager_before_sha256','masks','base_actions','base_skill','invocation','owner','target','elapsed','parent_hidden_before_sha256','parent_hidden_after_sha256','phase_prior_accepted_move','phase_eligible','anchor','native_outcome_before')
def verify(row,ref,keys):
    diff=[key for key in keys if row.get(key)!=ref.get(key)]
    assert not diff,(row.get('step'),diff)


def run_game(split,scene,which,fork=None):
    manifest=read(STUDY/'scenes'/f'{split}_manifest.json')
    validate_manifest(manifest)
    scenario=manifest['episodes'][scene-1]
    if split=='validation':
        assert (STUDY/'model/frozen.json').is_file()
    p=folder(split,scene,which,fork)
    p.mkdir(exist_ok=True,parents=True)
    if (p/'result.json').exists():
        assert read(p/'result.json')['source_sha256']==file_hash(Path(__file__))
        return
    ref=None
    if which!='reference':
        ref=read_rows(folder(split,scene))
    elif split=='discovery':
        ref=read_rows(PRIOR/'analysis/return_rule/development'/f'{scene:03}')
    policy=Intervention(which,fork)
    m=BranchMatch(scenario,manifest['env_args'],p,read(CONTRACT),policy,plan='injured',rng_seed=scenario['sc2_seed'])
    rows=[]
    try:
        while not m.done:
            row,_=m.step()
            rows.append(row)
            i=row['step']-1
            if ref is not None:
                if which=='reference':
                    verify(row,ref[i],CORE)
                elif row['step']<fork:
                    verify(row,ref[i],tuple(set(CORE+BEFORE))+('native_outcome_after',))
                elif row['step']==fork:
                    verify(row,ref[i],BEFORE)
                    assert row['anchor'] and row['execution']==which
                    idx=row['owner']
                    assert row['actions'][:idx]+row['actions'][idx+1:]==ref[i]['actions'][:idx]+ref[i]['actions'][idx+1:]
        if which=='reference' and ref is not None:
            assert len(rows)==len(ref)
        replay=p/'episode.SC2Replay'
        if replay.exists():
            # Incomplete previous attempt; never replace an audited episode.
            replay.rename(p/f'partial-{time.time_ns()}.SC2Replay')
        episode=m.finish(replay)
        archive=verify_replay(replay,len(rows))
        with gzip.open(p/'trajectory.jsonl.gz','wt') as out:
            for r in rows:
                out.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
        dump(p/'result.json',dict(episode=episode,archive=archive,caps=m.caps,scene=scene,action=which,fork=fork,
             source_sha256=file_hash(Path(__file__)),trajectory_sha256=file_hash(p/'trajectory.jsonl.gz'),
             replay_verified=True,verified_prefix_steps=fork-1 if fork else (len(ref) if ref is not None else 0),
             verified_fork_state=bool(fork),historical_reference_reproduced=which=='reference' and ref is not None))
    finally:
        m.close()


def run_jobs(jobs):
    env=dict(os.environ,SC2PATH=str(ROOT/'StarCraftII'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
             MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    def one(args):
        split,scene,action,fork=args
        p=folder(*args)
        p.mkdir(parents=True,exist_ok=True)
        for attempt in range(2):
            log=p/f'process-{time.time_ns()}.log'
            with log.open('w') as stream:
                proc=subprocess.run([str(NATIVE),'-u',str(Path(__file__).resolve()),'one',split,str(scene),action,str(fork)],stdout=stream,stderr=subprocess.STDOUT,env=env,cwd=ROOT)
            if proc.returncode==0:
                return
            if attempt or not any(word in log.read_text(errors='replace')[-4500:].lower() for word in ('websocket','connectionreset','port already','timed out')):
                raise RuntimeError(f'{args}: {log}')
    with ThreadPoolExecutor(max_workers=int(os.environ.get('BRANCH_WORKERS',18))) as ex:
        list(ex.map(one,jobs))


def measured(rows,result,anchor):
    i=anchor['step']-1
    owner=anchor['owner']
    target=anchor['target']
    window=rows[i:i+4]
    first,last=window[0],window[-1]
    before=first['native_outcome_before']
    after=last['native_outcome_after']
    caps=result['caps']
    return dict(outcome=result['episode']['outcome'],owner_hp_ratio_t4=after['ally_hp'][owner]/caps['ally'][owner],
        owner_alive_t4=after['ally_hp'][owner]>0,action_at_fork=first['actions'][owner],
        team_hp_ratio_t4=sum(after['ally_hp'])/sum(caps['ally']),enemy_team_hp_ratio_t4=sum(after['enemy_hp'])/sum(caps['enemy']),
        owner_hp_ratio_t0=before['ally_hp'][owner]/caps['ally'][owner],team_hp_ratio_t0=sum(before['ally_hp'])/sum(caps['ally']),
        enemy_team_hp_ratio_t0=sum(before['enemy_hp'])/sum(caps['enemy']),local_steps=len(window),
        bound_hp_ratio_t0=before['enemy_hp'][target]/caps['enemy'][target],bound_hp_ratio_t4=after['enemy_hp'][target]/caps['enemy'][target],
        owner_tag=anchor['owner_tag'],target_tag=anchor['target_tag'],submission=first['native_submissions'][owner],
        cooldown_reset_at_fork=first['cooldown_reset'],owner_cd_after=first['owner_cd_after'],
        local_joint_reward=sum(r['reward_env'] for r in window),option_end_at_fork=first['option_end'],
        local_ends=[dict(step=r['step'],reason=r['option_end']) for r in window if r['invocation']==anchor['invocation'] and r['option_end']],
        steps=result['episode']['steps'],trajectory_sha256=result['trajectory_sha256'],replay_sha256=result['archive']['replay_sha256'])


def pool(split):
    n=len(read(STUDY/'scenes'/f'{split}_manifest.json')['episodes'])
    run_jobs([(split,s,'reference',None) for s in range(1,n+1)])
    anchors=[]
    jobs=[]
    for s in range(1,n+1):
        rows=read_rows(folder(split,s))
        for r in rows:
            if not r['anchor']:
                continue
            anchor=dict(scene=s,**r['anchor'],before_sha256=r['before_sha256'],parent_hidden_after_sha256=r['parent_hidden_after_sha256'],
                        manager_before_sha256=r['manager_before_sha256'])
            anchors.append(anchor)
            for action in ('wait','switch','handoff'):
                if action!='switch' or anchor['alternate_action'] is not None:
                    jobs.append((split,s,action,r['step']))
    dump(HERE/split/'anchors.json',anchors)
    print('reference scenes',n,'anchors',len(anchors),'branches',len(jobs),flush=True)
    run_jobs(jobs)
    out=[]
    for a in anchors:
        s=a['scene']; step=a['step']
        p=folder(split,s)
        ref=measured(read_rows(p),read(p/'result.json'),a)
        for action in ('wait','switch','handoff'):
            available=action!='switch' or a['alternate_action'] is not None
            p=folder(split,s,action,step)
            candidate=measured(read_rows(p),read(p/'result.json'),a) if available else None
            out.append(dict(scene=s,step=step,action=action,available=available,reference=ref,candidate=candidate))
    target=HERE/split/'pairs.jsonl'
    temp=target.with_suffix('.tmp')
    temp.write_text(''.join(json.dumps(o,separators=(',',':'))+'\n' for o in out))
    temp.replace(target)
    print('done',split,len(jobs),len(out),flush=True)

if __name__=='__main__':
    mode,split=sys.argv[1:3]
    assert split in ('discovery','validation')
    if mode=='pool':
        pool(split)
    else:
        assert mode=='one'
        run_game(split,int(sys.argv[3]),sys.argv[4],None if sys.argv[5]=='None' else int(sys.argv[5]))
