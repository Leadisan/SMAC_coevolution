"""Native, one game per branch. Never provision a model credential in these workers."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import os
import sys
import traceback

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ART=ROOT/'artifacts'
HIST=ART/'vision_advance_20261120/eval'
ADAPTER=ROOT/'SMAC_skills/sc2_skill_adapter'
sys.path[:0]=[str(HERE),str(ART/'vision_advance_20261120/audit'),str(ART/'team_tactics_20261119'),
              str(ART/'team_tactics_20261119/eval'),str(ART/'route_return_v2_20261119/evaluation')]
from group_policy import bind,GroupSkill,to_row,HORIZON
from behavior import read_game

def read(p):
    return json.loads(p.read_text())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':'))+'\n')
    tmp.replace(p)
def select_dev():
    sys.path.insert(0,str(ADAPTER))
    from bridge.scenarios import generate_manifest,validate_manifest
    m=generate_manifest(read(HIST/'manifests/D1.json')['env_args'],96,217650000)
    validate_manifest(m)
    history={ep['sc2_seed'] for path in (ART).glob('*/**/manifests/*.json') if path!=HERE/'holdout.json' for ep in read(path).get('episodes',[])}
    assert not history.intersection(ep['sc2_seed'] for ep in m['episodes'])
    write(HERE/'holdout.json',m)
    cases={str(k):[] for k in range(2,6)}
    coverage=Counter()
    for split in ['D1','D2']:
        man=read(HIST/f'manifests/{split}.json')
        for idx in range(1,len(man['episodes'])+1):
            ep,tr=read_game(split,'split_muster',idx)
            for k in range(2,6):
                b=next((s for row in tr if (s:=bind(row,k))),None)
                if b:
                    coverage[f'{split}_{k}']+=1
                    if len(cases[str(k)])<24:
                        cases[str(k)].append({'split':split,'idx':idx,'binding':b,'seed':ep['sc2_seed']})
    write(HERE/'development.json',{'cases':cases,'survey':dict(coverage),'dev_sources':[sha(HIST/f'manifests/{s}.json') for s in ['D1','D2']]})
    write(HERE/'protocol.json',{'horizon_decisions':HORIZON,'group_size':'exact live allies, at least two capable of legally hitting the same visible target, one ready',
      'native_game':'One activation per requested size, stop upon primary loss of vision or either core loss. return all orders to split_muster afterwards.',
      'dev':'First 24 naturally occurring onsets per size (registry D1 then D2), outcomes not used in selection. Each game seed clusters all branches.',
      'confirm':'Fresh pre-generated 96-scene manifest. First 48 series for independent confirmation. Representative diagnostic per-size tests on triggered scenes; deployment weight includes nontriggers. Do not change tree or thresholds after outcomes.',
      'fit':'Compare constant arms, or depth-one decision on one public feature with minimum six training games per leaf. Conservative utility is +100/-100 for win changes plus clip(net-trade change,-50,50), with no benefit if only original orders. Leaf selection penalizes intervention; dev selection is provisional. Admission requires confirmed positive win difference (exact paired one-sided p < .05, Holm over four sizes) and better mean local team exchange; ties/unsupported retained as evidence.',
      'sizes':[2,3,4,5],'arms':{'2':['base','focus','relay'],'3to5':['base','focus','relay','draw']},
      'scenario_digest':sha(HERE/'holdout.json'),'incumbent_digest':sha(HIST/'arms/split_muster.json'),'policy_sha':sha(HERE/'group_policy.py')})
    print('survey',coverage,'selected',{k:len(v) for k,v in cases.items()},flush=True)

def construct_ep(split,index):
    if split=='devhold':
        m=read(HERE/'holdout.json')
    else:
        m=read(HIST/f'manifests/{split}.json')
    return m['episodes'][index-1],m['env_args']
def env_measure(env):
    def extract(d):
        return {str(i):[float(u.health) if u.health>0 else 0.,float(u.shield) if u.health>0 else 0.,
                        float(u.weapon_cooldown),int(u.tag)] for i,u in d.items()}
    return [extract(env.agents),extract(env.enemies)]
def run(job):
    phase,split,idx,k,arm,tree=job
    folder=HERE/'games'/phase/str(k)/f'{split}_{idx:03}'/arm
    if (folder/'result.json').exists():
        return
    folder.mkdir(parents=True,exist_ok=True)
    for attempt in range(1,5):
        out=folder/str(attempt)
        out.mkdir(exist_ok=True)
        try:
            play(split,idx,k,arm,tree,out,folder,phase)
            return
        except Exception as exc:
            (out/'error.txt').write_text(traceback.format_exc())
            if attempt==4 or not any(w in str(exc).lower() for w in ('timed out','socket','port','connection','sc2 instance already exited')):
                raise
def play(split,idx,k,arm,tree,out,folder,phase):
    from evaluate import previous_helpers
    prior=previous_helpers().prior
    sys.path.insert(0,str(ART/'timing_cycle_20261119/runtime'))
    from timing_runtime import CONTRACT,make_policy,checksum,clean
    from team_match import TeamMatch
    from split_muster import TeamPolicy
    scene,args=construct_ep(split,idx)
    match=TeamMatch(scene,args,out,read(CONTRACT),make_policy('K1'),plan='injured',rng_seed=scene['sc2_seed'])
    base=TeamPolicy('split_muster'); skill=GroupSkill(k,tree)
    hist=read_game(split,'split_muster',idx) if split!='devhold' else None
    mref=read(HERE/'development.json')['cases'][str(k)] if hist else None
    reg=next(r['binding'] for r in mref if r['split']==split and r['idx']==idx) if mref else None
    # True-duel postprocessor is configured only by a frozen prior-stage selection.
    solo=None
    pre=HERE/'prior_stages.json'
    if pre.exists() and read(pre).get('solo_module'):
        import importlib.util
        chosen=read(pre); path=ROOT/chosen['solo_module']
        assert sha(path)==chosen['solo_sha']
        spec=importlib.util.spec_from_file_location('curriculum_solo_deployment',path)
        mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        solo=mod.SoloSkill(chosen['solo_selection'])
    class Controller:
        def act(self,payload,orders):
            self.orig=base.act(payload,orders)
            if solo:self.orig=solo.act(payload,self.orig)
            return skill.act(payload,self.orig)
    match.team=Controller(); prefix_rows=[]; measure=[]; start=None; mem=None; pre_hash=None
    try:
        if hist:assert hist[0]['initial_state_sha256']==match.initial_state_sha256
        while not match.done:
            t=match.steps+1
            public=to_row(match.payload)
            opening=not skill.binding and bind(public,k)
            if opening:
                start=t
                if reg:assert reg==opening,(reg,opening)
                manager=match.manager
                outer={name:v for name,v in vars(manager).items() if name not in ('manager','commit_final_actions')}
                c=base.controller
                ctrl=None if c is None else [vars(c.muster),vars(c.combat)] if hasattr(c,'muster') else vars(c)
                mem=checksum(clean([outer,vars(manager.manager),match.policy.base.hidden.tolist(),match.option,
                    match.accepted_move,match.previous,match.previous_public,ctrl,match.rng.bit_generator.state]))
                pre_hash=checksum(prefix_rows)
                measure.append(env_measure(match.env))
            row,_=match.step()
            assert not row['observation_errors'] and all(m[x] for m,x in zip(row['masks'],row['actions']))
            if start is None or t<=start:
                entry=[row['before_sha256'],row['p0'],row['masks'],match.team.orig]
                if hist:
                    ref=hist[1][t-1]
                    assert entry==[ref['before'],ref['p0'],ref['masks'],ref['actions']],(scene['sc2_seed'],t)
                prefix_rows.append(entry)
                if t==start:pre_hash=checksum(prefix_rows)
            if start is not None and start<=t<start+HORIZON:
                measure.append(env_measure(match.env))
        replay=out/'episode.SC2Replay'; ep=match.finish(replay); ar=prior.verify_replay(replay,ep['steps'])
        assert ep['complete'] and ep['balance_audit']['passed'] and ar['replay_sha256']==sha(replay) and ep['scenario_sha256']==scene['sha256']
        if hist and arm=='base' and not solo:
            assert (ep['steps'],ep['outcome'])==(hist[0]['steps'],hist[0]['outcome'])
        write(folder/'result.json',dict(split=split,idx=idx,k=k,arm=arm,seed=scene['sc2_seed'],scenario=scene['sha256'],start=start,
              binding=skill.binding,tree=tree,used=skill.arm,trace=skill.events,exit=skill.ended or ('terminal' if skill.binding else 'never'),
              prefix_sha=pre_hash,memory_sha=mem,measure=measure,outcome=ep['outcome'],steps=ep['steps'],replay=str(replay.relative_to(HERE)),replay_sha=ar['replay_sha256']))
    finally:
        match.close()

def batch(jobs,workers):
    print('queued',len(jobs),'workers',workers,flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fs=[pool.submit(run,j) for j in jobs]
        for i,f in enumerate(as_completed(fs),1):
            f.result()
            if i%25==0:print('complete',i,'/',len(fs),flush=True)
def devjobs(sizes,limit):
    registry=read(HERE/'development.json')['cases']
    return [('dev',c['split'],c['idx'],k,arm,arm) for k in sizes for c in registry[str(k)][:limit]
            for arm in (['base','focus','relay','draw'] if k>=3 else ['base','focus','relay'])]

if __name__=='__main__':
    cmd,*a=sys.argv[1:]
    if cmd=='prepare':select_dev()
    elif cmd=='dev':batch(devjobs([int(x) for x in a[0].split(',')],int(a[1])),int(a[2]))
    elif cmd=='confirm':
        jobs=[]
        for k in map(int,a[0].split(',')):
            model=read(HERE/f'tree_{k}.json')
            for i in range(1,int(a[1])+1):
                for arm,tree in [('base','base'),('tree',model['tree'])]:
                    jobs.append(('confirm','devhold',i,k,arm,tree))
        batch(jobs,int(a[2]))
