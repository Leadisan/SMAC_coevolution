"""Which legal lower-direction choices were reached by each timing plan in development?"""
from collections import Counter
from pathlib import Path
from first_call_credit import EVAL, HERE, read, sha, trajectory
import json

def load(plan, library, scene):
    run=EVAL/'reference' if not plan else EVAL/'rounds'/f'{plan:03d}'
    arm=library+('_P0' if not plan else '_Pr')
    path=run/'games/development'/arm/f'{scene:03d}'
    completion=read(path/'completed.json'); folder=path/f"attempt-{completion['attempt']}"
    assert sha(folder/'result.json')==completion['result_sha256']
    info=read(folder/'result.json')
    assert info['split']=='development' and info['arm']==arm and info['scene']==scene
    return trajectory(folder,info),info['episode']

def arm_counts(rows):
    active=set(); with_gate=set(); switched=set(); starts_with_gate=0
    gates=0; changes=0; by_elapsed=Counter(); gates_per_inv=Counter()
    for row in rows:
        inv=row['invocation']
        if row['started']: active.add(inv)
        if row['direction_gate']:
            assert inv in active and len(row['direction_allowed'])>=2
            with_gate.add(inv); gates+=1; gates_per_inv[inv]+=1
            by_elapsed[row['elapsed']]+=1
            if row['started']: starts_with_gate+=1
        if row['direction_changed']:
            assert inv in with_gate
            switched.add(inv); changes+=1
    return Counter(invocations=len(active),gated_invocations=len(with_gate),gated_decisions=gates,
                   switched_invocations=len(switched),direction_changes=changes,started_with_gate=starts_with_gate,
                   episodes_with_gate=bool(with_gate),episodes_with_change=bool(switched),
                   decisions_elapsed_0=by_elapsed[0],decisions_elapsed_1=by_elapsed[1],
                   decisions_elapsed_2=by_elapsed[2],decisions_elapsed_3=by_elapsed[3],
                   multiple_gates_same_invocation=sum(v>1 for v in gates_per_inv.values()))

def fixed_plan(x,y,old,new):
    assert old['initial_state_sha256']==new['initial_state_sha256']
    first_gate=None; gates=0; shared=0; difference=None
    for a,b in zip(x,y):
        assert a['timing_state_before']==b['timing_state_before'] and a['timing_offer']==b['timing_offer']
        assert a['base_actions']==b['base_actions'] and a['masks']==b['masks']
        assert a['direction_gate']==b['direction_gate'] and a['direction_allowed']==b['direction_allowed']
        if a['direction_gate']:
            if first_gate is None: first_gate=a['step']
            gates+=1
        shared+=1
        if a['actions']!=b['actions']:
            i=b['owner']; assert a['owner']==i and a['target']==b['target']
            assert b['direction_gate'] and b['direction_changed'] and a['actions'][i]==b['movement_reference_action']
            assert all(a['actions'][j]==b['actions'][j] for j in range(5) if j!=i)
            difference=dict(step=a['step'],owner=i,target=a['target'],old=a['actions'][i],new=b['actions'][i],
                     allowed=b['direction_allowed'],entry=b['started'],elapsed=b['elapsed'])
            break
        else:
            assert a['timing_state_after']==b['timing_state_after']
    if difference is None:assert len(x)==len(y) and old['outcome']==new['outcome']
    return dict(first_gate=first_gate,shared_gates=gates,checked_before=shared,first_difference=difference,
                old=old['outcome'],new=new['outcome'])

def collect():
    m=read(EVAL/'manifests/development.json'); assert len(m['episodes'])==64
    stats={}; details={}; cross={}
    for plan in (0,1,2):
        a,b=Counter(),Counter(); examples=[]; recheck=Counter()
        for i in range(1,65):
            x,old=load(plan,'K0',i);y,new=load(plan,'K1',i)
            a.update(arm_counts(x));b.update(arm_counts(y))
            d=fixed_plan(x,y,old,new);d.update(scene=i,seed=m['episodes'][i-1]['sc2_seed'])
            examples.append(d)
            if plan:
                base,_=load(0,'K1',i)
                at=next((row['step'] for row in y if row['timing_deferred']),None)
                if at is not None:
                    was=base[at-1]; now=y[at-1]
                    assert was['timing_state_before']==now['timing_state_before'] and now['timing_deferred'] and was['started']
                    recheck.update(games_first_defer=1,skipped_first_gate=was['direction_gate'],skipped_first_changed=was['direction_changed'])
        by=Counter(shared_physical_before=sum(e['checked_before'] for e in examples),
                   scenes_any_gate=sum(e['first_gate'] is not None for e in examples),
                   scenes_first_direction_disagrees=sum(e['first_difference'] is not None and e['first_difference']['step']==e['first_gate'] for e in examples),
                   scenes_different_joint=sum(e['first_difference'] is not None for e in examples),
                   scenes_same_full_actions=sum(e['first_difference'] is None for e in examples),
                   paired_win_flips=sum((e['old']=='win')!=(e['new']=='win') for e in examples),
                   paired_outcome_changes=sum(e['old']!=e['new'] for e in examples))
        stats[str(plan)]=dict(K0=a,K1=b,common_prefix=by,first_schedule_vs_P0=recheck,
                               outcomes=dict(Counter(e['old']+'/'+e['new'] for e in examples)))
        details[str(plan)]=examples
    for p in (1,2):
        old=details['0']; other=details[str(p)]
        cross[str(p)]=dict(
          p0_direction_forks_eliminated=[x['scene'] for x,y in zip(old,other) if x['first_difference'] and not y['first_difference']],
          new_direction_forks=[y['scene'] for x,y in zip(old,other) if y['first_difference'] and not x['first_difference']],
          p0_winner_changed_examples=[{'scene':x['scene'],'P0':x,'Pr':y} for x,y in zip(old,other) if (x['old']=='win')!=(x['new']=='win')])
    return dict(split='development',n=64,stats=stats,across_plans=cross,scenes=details)
if __name__=='__main__':
    doc=collect();(HERE/'library_feedback.json').write_text(json.dumps(doc,indent=2)+'\n');print(json.dumps({k:v for k,v in doc.items() if k!='scenes'}))
