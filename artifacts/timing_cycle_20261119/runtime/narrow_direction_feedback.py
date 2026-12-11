"""Development-only intersections of genuine direction choice and first timing deferral."""
from collections import Counter
import gzip
import json
from pathlib import Path
from first_full import OUT,STUDY,read,save,trace
from library_feedback import load

HERE=Path(__file__).resolve().parent
def section(bas,one,action_step,delta,first_diff):
    idx=action_step-1; x=bas[idx];y=one[idx];owner=x['owner']
    assert x['started'] and y['timing_deferred'] and x['timing_state_before']==y['timing_state_before']
    assert x['masks']==y['masks'] and x['base_actions']==y['actions'] and x['timing_offer']==y['timing_offer']
    assert x['timing_features']==y['timing_features'] and x['owner_action']==x['actions'][owner]
    f=x['timing_features']; assert 3.3<=f['target_distance']<=4.3
    comp=bool(x['direction_gate'])
    assert comp==(f['n_lower_routes']>=2)
    changed=x['direction_changed']
    reference=x['movement_reference_action']
    assert changed==(x['owner_action']!=reference) and (not changed or comp)
    assert first_diff==next((r['step'] for r,t in zip(bas,one) if r['actions']!=t['actions']),None)
    assert x['actions']==y['actions'] if first_diff!=action_step else x['actions']!=y['actions']
    return dict(step=action_step,owner=owner,target=x['target'],distance=f['target_distance'],n_lower_routes=f['n_lower_routes'],
         gate=comp,changed=changed,allowed=x['direction_allowed'],reference=reference,now=x['owner_action'],
         rule=y['actions'][owner],same_at_anchor=x['actions']==y['actions'],first_diff=first_diff,delta=delta,
         subgroup='no_competition' if not comp else 'competition_new_differs' if changed else 'competition_same_direction')
def counts(rows):
    c=Counter(r['delta'] for r in rows)
    return dict(opportunities=len(rows),distinct_scenes=len({r['seed'] for r in rows}),gain=c[1],loss=c[-1],same_win=c[0],
         same_action_at_anchor=sum(r['same_at_anchor'] for r in rows),same_actions_all_game=sum(r['first_diff'] is None for r in rows),
         same_anchor_then_changed=sum(r['same_at_anchor'] and r['first_diff'] is not None for r in rows))
def groups(rows):
    return {g:counts([r for r in rows if r['subgroup']==g]) for g in ('no_competition','competition_same_direction','competition_new_differs')}
def main():
    cases=[];legacy=[]
    for cohort in ('scheduler','course'):
        d=OUT/cohort;proto={(k['plan'],k['scene']):k for k in read(d/'protocol.json')['cases']}
        for z in read(d/'scene_detail.json'):
            if z['plan']!=3 or z['anchor'] is None:continue
            q=proto[(3,z['scene'])];b=trace(q['p0']);o=trace(z['one_shot'])
            rec=section(b,o,z['anchor'],z['win_delta_first_vs_p0'],z['first_joint_difference_one_vs_p0'])
            if cohort=='scheduler':
                k0,ep=load(0,'K0',z['scene']); idx=z['anchor']-1
                matched=(len(k0)>idx and all(x['actions']==y['actions'] for x,y in zip(k0[:idx],b[:idx])))
                rec['archived_k0_shares_prefix']=matched
                if matched:
                    native=k0[idx]
                    assert native['timing_state_before']==b[idx]['timing_state_before'] and native['masks']==b[idx]['masks']
                    assert native['actions'][rec['owner']]==rec['reference']
            rec.update(cohort=cohort,scene=z['scene'],seed=z['seed'],p0=z['p0'],one=z['one'])
            cases.append(rec)
    for bundle in sorted((STUDY/'data/shards').glob('*.json.gz')):
        with gzip.open(bundle,'rt') as f:shard=json.load(f)
        b=None
        for p in shard['pairs']:
            dist=p['features']['target_distance']
            if not 3.3<=dist<=4.3:continue
            folder=STUDY/'data/games'/str(p['seed'])
            if b is None:
                with gzip.open(folder/'immediate/trace.json.gz','rt') as stream:b=json.load(stream)
            with gzip.open(folder/f"delay-{p['step']:03d}"/'trace.json.gz','rt') as stream:o=json.load(stream)
            row=section(b,o,p['step'],p['delta'],p['first_different_joint_step'])
            row.update(seed=p['seed'],scene=p['scene'],p0=p['immediate']['outcome'],one=p['delay']['outcome'])
            legacy.append(row)
    assert len(cases)==74
    doc=dict(cohorts=128,first_opportunities=len(cases),no_opportunity=128-len(cases),combined=groups(cases),
         competition=counts([x for x in cases if x['gate']]),all_eligible=counts(cases),
         by_cohort={c:groups([x for x in cases if x['cohort']==c]) for c in ('scheduler','course')},
         sampled_development_windows=dict(groups=groups(legacy),overall=counts(legacy),warning='May contain multiple anchors from the same scene; not restricted to the first eligible anchor'),
         first_examples=cases,other_windows=legacy)
    save(HERE/'narrow_direction_feedback.json',doc)
    print(json.dumps({k:v for k,v in doc.items() if k not in ('first_examples','other_windows')}))
if __name__=='__main__':main()
