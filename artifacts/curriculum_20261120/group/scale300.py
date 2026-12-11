"""Prespecified 300 new full-game pairs; uniform original game records both k=4/5 interfaces."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import sys
import native_groups as ng
from group_policy import GroupSkill,bind,to_row,HORIZON
from fit_groups import comp,summary
from report_groups import interval
H=ng.HERE
def ep(split,index):
    m=ng.read(H/'scale_manifest.json');return m['episodes'][index-1],m['env_args']
def freeze():
    sys.path.insert(0,str(ng.ADAPTER))
    from bridge.scenarios import generate_manifest,validate_manifest
    man=generate_manifest(ng.read(H/'holdout.json')['env_args'],300,218600000);validate_manifest(man)
    seen={e['sc2_seed'] for p in ng.ART.glob('*/**/manifests/*.json') for e in ng.read(p).get('episodes',[])}
    seen.update(e['sc2_seed'] for e in ng.read(H/'holdout.json')['episodes'])
    assert not seen.intersection(e['sc2_seed'] for e in man['episodes'])
    ng.write(H/'scale_manifest.json',man)
    ng.write(H/'scale_lock.json',dict(n=300,reason='four-ally first fresh 48 had 4 wins recovered and 1 lost, but local HP exchange worsened. Independent confirmation at the user requested whole-game target.',arms='unchanged 4-ally tree and original. Precompute k=5 original trace in same games. Run the frozen 5-ally tree on this cohort only if first fresh batch warrants replication before examining new returns.',
       four_tree_sha=ng.sha(H/'tree_4.json'),five_tree_sha=ng.sha(H/'tree_5.json'),skill_sha=ng.sha(H/'group_policy.py'),
       evaluator_sha=ng.sha(Path(__file__)),manifest_sha=ng.sha(H/'scale_manifest.json'),
       gate='Single four-ally planned comparison: directional paired exact p<.05 for whole-game win improvement, report separately. Local triggered exchange must also improve for admission. If another finalist is independently preselected, report multiplicity for two hypotheses.'))
def shared(idx):
    dest=[H/'games/scale'/str(k)/f'devhold_{idx:03}'/'base' for k in [4,5]]
    if all((p/'result.json').exists() for p in dest):return
    from evaluate import previous_helpers
    prior=previous_helpers().prior
    sys.path.insert(0,str(ng.ART/'timing_cycle_20261119/runtime'))
    from timing_runtime import CONTRACT,make_policy,checksum,clean
    from team_match import TeamMatch
    from split_muster import TeamPolicy
    tbase=TeamPolicy('split_muster'); sk={k:GroupSkill(k,'base') for k in (4,5)}
    scene,args=ep('devhold',idx);root=dest[0]/'shared';root.mkdir(parents=True,exist_ok=True)
    match=TeamMatch(scene,args,root,ng.read(CONTRACT),make_policy('K1'),plan='injured',rng_seed=scene['sc2_seed'])
    class Controller:
        def act(self,payload,actions):
            self.orig=tbase.act(payload,actions);public=to_row(payload)
            for skill in sk.values():
                assert skill.act_row(public,self.orig)==self.orig
            return self.orig
    match.team=Controller();prefix=[];mem={};pre={};snap={4:[],5:[]}
    try:
        while not match.done:
            t=match.steps+1;public=to_row(match.payload)
            entering=[k for k,v in sk.items() if not v.binding and bind(public,k)]
            for k in entering:
                manager=match.manager
                outer={name:v for name,v in vars(manager).items() if name not in ('manager','commit_final_actions')}
                c=tbase.controller
                ctrl=None if c is None else [vars(c.muster),vars(c.combat)] if hasattr(c,'muster') else vars(c)
                mem[k]=checksum(clean([outer,vars(manager.manager),match.policy.base.hidden.tolist(),match.option,
                    match.accepted_move,match.previous,match.previous_public,ctrl,match.rng.bit_generator.state]))
                snap[k].append(ng.env_measure(match.env))
            row,_=match.step()
            assert not row['observation_errors'] and all(m[x] for m,x in zip(row['masks'],row['actions']))
            prefix.append([row['before_sha256'],row['p0'],row['masks'],match.team.orig])
            for k in entering:pre[k]=checksum(prefix)
            for k,v in sk.items():
                if v.binding and t<v.binding['step']+HORIZON:snap[k].append(ng.env_measure(match.env))
        replay=root/'episode.SC2Replay';result=match.finish(replay);ar=prior.verify_replay(replay,result['steps'])
        assert result['complete'] and result['balance_audit']['passed'] and ar['replay_sha256']==ng.sha(replay)
        for k,d in zip([4,5],dest):
            s=sk[k];ng.write(d/'result.json',dict(split='devhold',idx=idx,k=k,arm='base',seed=scene['sc2_seed'],scenario=scene['sha256'],
                start=s.binding['step'] if s.binding else None,binding=s.binding,tree='base',used=s.arm,trace=s.events,exit=s.ended or ('terminal' if s.binding else 'never'),
                prefix_sha=pre.get(k),memory_sha=mem.get(k),measure=snap[k],outcome=result['outcome'],steps=result['steps'],replay=str(replay.relative_to(H)),replay_sha=ar['replay_sha256']))
    finally:match.close()
def job(record):
    kind,idx=record;ng.construct_ep=ep
    if kind=='base':
        for attempt in range(5):
            try:return shared(idx)
            except Exception as exc:
                if attempt==4 or not any(w in str(exc).lower() for w in ('timed out','socket','port','connection','sc2 instance already exited')):raise
    else:
        k=int(kind);ng.run(('scale','devhold',idx,k,'tree',ng.read(H/f'tree_{k}.json')['tree']))
def batch(kinds,workers):
    lock=ng.read(H/'scale_lock.json')
    assert ng.sha(H/'scale_manifest.json')==lock['manifest_sha'] and ng.sha(H/'tree_4.json')==lock['four_tree_sha']
    jobs=[(a,i) for i in range(1,301) for a in kinds]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fs=[pool.submit(job,x) for x in jobs]
        for i,f in enumerate(as_completed(fs),1):
            f.result()
            if i%50==0:print('finished',i,'of',len(fs),flush=True)
def report(k):
    rows=[]
    for i in range(1,301):
        d=H/'games/scale'/str(k)/f'devhold_{i:03}'
        rows.append(comp(ng.read(d/'base/result.json'),ng.read(d/'tree/result.json')))
    res=summary(rows)
    ng.write(H/f'scale_{k}.json',{'n':len(rows),'k':k,'summary':res,'win_delta_95_paired_bootstrap_pp':interval(rows,'win'),
        'exchange_delta_95_conditional':interval(rows,'net',True),'tree_sha':ng.sha(H/f'tree_{k}.json'),'cases':rows})
    print(res,flush=True)
if __name__=='__main__':
    cmd,*a=sys.argv[1:]
    if cmd=='freeze':freeze()
    elif cmd=='batch':batch(a[0].split(','),int(a[1]))
    else:report(int(a[0]))
