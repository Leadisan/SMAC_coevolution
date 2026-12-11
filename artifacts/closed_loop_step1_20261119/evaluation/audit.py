"""Verify per-decision equality and report localized routes and whole-game paired outcomes."""
import gzip
import json
import sys
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np

from prepare import HERE,STUDY,ROOT,SEEDS,PLANS,KINDS,SPLITS,arms,arm_for,actor_seeds,read,sha,write

def read_run(split,arm,scene):
    location=HERE/'games'/split/arm/f'scene-{scene:03d}'
    receipt=read(location/'completed.json')
    p=location/f"attempt-{receipt['attempt']}"
    archive,trace,res=p/'episode.SC2Replay',p/'trajectory.jsonl.gz',p/'result.json'
    r=read(res)
    assert read(p/'exit.json')['exit']==0 and sha(res)==receipt['result_sha256']
    assert sha(archive)==r['archive']['replay_sha256']==r['episode']['replay_sha256']
    assert sha(trace)==r['trajectory_sha256']
    assert r['source_freeze_sha256']==sha(HERE/'execution_freeze.json')
    assert (r['split'],r['arm'],r['scene'])==(split,arm,scene)
    with gzip.open(trace,'rt') as f:
        rows=[json.loads(x) for x in f]
    assert r['steps']==len(rows)==r['episode']['steps'] and r['episode']['complete'] and rows[-1]['terminated']
    return rows,r

def clocked(rows,arm):
    grouped=defaultdict(list)
    if arm=='rule':
        assert all(r['actions']==r['base_actions'] for r in rows)
        return grouped
    mode=arm.split('_')[1]
    for index,row in enumerate(rows):
        assert row['step']==index+1 and row['observation_errors']==0
        assert all(mask[a] for mask,a in zip(row['masks'],row['actions']))
        owner=row['owner']
        if owner is None:
            assert row['actions']==row['base_actions'] and not row['return_eligible'] and not row['route_eligible']
            continue
        assert all(a==b for j,(a,b) in enumerate(zip(row['actions'],row['base_actions'])) if j!=owner)
        assert row['native_submissions'][owner]=='accepted' and row['owner_action']==row['actions'][owner]
        grouped[row['invocation']].append(row)
    for group in grouped.values():
        moved=False
        assert group[0]['started'] and group[-1]['option_end'] is not None
        assert len({(r['owner_tag'],r['owner'],r['target']) for r in group})==1
        for j,r in enumerate(group):
            assert j==r['elapsed'] and r['phase_prior_accepted_move']==moved and r['route_phase_pre_move']==(not moved)
            assert r['bound_target_action']==6+r['target']
            post=moved and r['owner_cd']<=8 and bool(r['masks'][r['owner']][6+r['target']])
            assert post==r['return_eligible']==r['phase_eligible']
            if post:assert r['owner_action']==6+r['target']
            route=r['route']
            lower=[]
            if route:
                assert r['owner_cd']>8
                legal_moves=[a for a in range(2,6) if r['masks'][r['owner']][a]]
                assert legal_moves==route['legal_moves']
                stand=route['standing_exposure']
                lower=sorted(int(a) for a,v in route['projected_exposure'].items() if v is not None and stand is not None and v<stand)
                assert lower==route['lower_moves']
                available=bool(lower) if lower or not legal_moves or (stand is not None and all(v is not None for v in route['projected_exposure'].values())) else None
                assert available==route['has_lower_route']
                assert route['move_accepted']==(r['owner_action'] in legal_moves)
                assert route['lower_move_accepted']==(r['owner_action'] in lower)
                if route['same_roster_observed_lower'] is not None:
                    assert route['same_visible_roster'] and r['owner_alive_after'] and route['same_roster_observed_lower']==(route['same_roster_observed_exposure']<stand)
            route_gate=not moved and r['owner_cd']>8 and bool(lower)
            assert r['route_eligible']==route_gate and r['route_used']==(route_gate and mode!='parent')
            assert r['owner_reference_action']==(6+r['target'] if post else r['parent_owner_action'])
            if not r['route_used']:assert r['owner_reference_action']==r['owner_action']
            if route_gate and mode=='human':
                assert r['owner_action'] in lower
                assert route['projected_exposure'][str(r['owner_action'])]==min(route['projected_exposure'][str(a)] for a in lower)
            moved=moved or bool(route and route['move_accepted'])
    return grouped

def count_call(rows,group):
    c=Counter(invocations=1,owned_steps=len(group))
    c['health_loss_sum']=sum(max(0.,r['owner_hp_before']-r['owner_hp_after']) for r in group)
    c['owner_deaths_at_exit']=not group[-1]['owner_alive_after']
    pre=[r for r in group if r['route_phase_pre_move'] and r['route']]
    for r in pre:
        q=r['route']
        key='cold_steps_strict_route' if q['has_lower_route'] else 'cold_steps_route_unknown' if q['has_lower_route'] is None else 'cold_steps_no_strict_route'
        c[key]+=1
        c[key+'_moved']+=q['move_accepted']
    w=next((r for r in group if r['route_eligible']),None)
    moved=next((r for r in group if r['route'] and r['route']['move_accepted']),None)
    post=[r for r in group if r['return_eligible']]
    success=any(r['bound_attack_reset'] for r in post)
    if moved:
        c['moved_calls']=1
        c['observed_displaced_move_calls']=moved['route']['displaced'] is True
    if post:
        c['return_eligible_calls']=1
        c['first_return_explicit_bound']=post[0]['owner_action']==6+post[0]['target']
        c['return_accepted_bound_reset_calls']=success
        c['return_eligible_after_displacement']=moved['route']['displaced'] is True
        c['return_success_after_displacement']=moved['route']['displaced'] is True and success
    if w:
        route=w['route']
        c['route_windows']=1
        c['route_first_accepted_move']=route['move_accepted']
        c['route_first_chosen_lower']=route['lower_move_accepted']
        c['route_first_displaced']=route['displaced'] is True
        c['route_first_move_displaced']=route['displaced'] is True and route['move_accepted']
        obs=route['same_roster_observed_lower']
        c['route_unknown_actual']=obs is None
        c['route_known_actual']=obs is not None
        c['route_actual_lower']=obs is True
        c['route_actual_equal']=obs is not None and route['same_roster_observed_exposure']==route['standing_exposure']
        c['route_actual_increased']=obs is not None and route['same_roster_observed_exposure']>route['standing_exposure']
        c['route_actual_move_lower']=obs is True and route['displaced'] is True and route['move_accepted']
        c['route_targeted_actual_move_lower']=c['route_actual_move_lower'] and route['lower_move_accepted']
        c['route_had_return']=bool(post)
        c['route_had_successful_return']=success
        c['route_actual_and_return']=bool(c['route_actual_move_lower'] and success)
        # Scored on the original owner's identity after the first supported route decision, including after option exit.
        idx=min(w['step']+3,len(rows))-1
        hp=rows[idx]['ally_hp_after'][w['owner']]
        c['route_t4_hp_sum']=hp
        c['route_t4_hp_change_sum']=hp-w['owner_hp_before']
        c['route_t4_deaths']=hp<=0.
    return c

def counts(rows,arm):
    windows=clocked(rows,arm)
    sets={name:Counter() for name in ('all','injured_start','healthy_start')}
    for group in windows.values():
        c=count_call(rows,group)
        name='injured_start' if group[0]['owner_hp_before']<=.8 else 'healthy_start'
        sets['all'].update(c);sets[name].update(c)
    if arm.startswith('injured_'):assert not sets['healthy_start']
    return sets

def prefix(ref,other):
    shared=dict(observed_first_route=0,diverge_step=None,first_gate_step=None,unchanged=False)
    state_fields=('before_sha256','manager_sha256','masks','base_actions','base_skill','owner','target','elapsed','invocation','route_eligible',
            'return_eligible','parent_hidden_before_sha256','parent_hidden_after_sha256','owner_reference_action','phase_prior_accepted_move')
    for a,b in zip(ref,other):
        assert all(a.get(key)==b.get(key) for key in state_fields),(a['step'],[(k,a.get(k),b.get(k)) for k in state_fields if a.get(k)!=b.get(k)])
        if a['route_eligible'] and not shared['observed_first_route']:
            assert b['route_eligible']
            shared.update(observed_first_route=1,first_gate_step=a['step'])
            for role,r in (('parent',a),('candidate',b)):
                q=r['route']
                shared[role+'_chose_lower']=q['lower_move_accepted']
                shared[role+'_real_lower']=q['same_roster_observed_lower'] is True and q['move_accepted'] and q['displaced'] is True
            shared['common_first_comparable']=all(r['route']['same_roster_observed_lower'] is not None for r in (a,b))
        if a['actions']!=b['actions']:
            assert a['route_eligible'] and b['route_used']
            assert all(x==y for j,(x,y) in enumerate(zip(a['actions'],b['actions'])) if j!=b['owner'])
            shared.update(diverge_step=b['step'],owner=b['owner'],target=b['target'],parent_action=a['owner_action'],candidate_action=b['owner_action'])
            return shared
    assert len(ref)==len(other)
    shared['unchanged']=True
    return shared

def summarize(split,selected=None):
    protocol=read(HERE/'protocol.json')
    candidates=selected or arms()
    n=protocol['splits'][split]['scenes']
    manifest=read(HERE/f'{split}_manifest.json')
    entries=[]
    prefixes=[]
    for scene in range(1,n+1):
        reference={}
        init=set()
        for a in candidates:
            rows,r=read_run(split,a,scene)
            assert r['manifest_sha256']==sha(HERE/f'{split}_manifest.json')
            e=r['episode']
            assert e['scenario_sha256']==manifest['episodes'][scene-1]['sha256'] and e['sc2_seed']==manifest['episodes'][scene-1]['sc2_seed']
            init.add(e['initial_state_sha256'])
            c=counts(rows,a)
            entries.append(dict(scene=scene,arm=a,outcome=e['outcome'],win=e['outcome']=='win',steps=len(rows),counts=c))
            if a=='rule':continue
            plan,kind,seed=a.split('_')
            if kind=='parent':reference[plan]=rows
            else:prefixes.append(dict(scene=scene,arm=a,**prefix(reference[plan],rows)))
        assert len(init)==1
    return entries,prefixes

def numeric(c):
    keys='invocations moved_calls observed_displaced_move_calls route_windows route_first_accepted_move route_first_chosen_lower route_first_move_displaced route_known_actual route_actual_lower route_actual_equal route_actual_increased route_unknown_actual route_actual_move_lower route_targeted_actual_move_lower route_had_return route_had_successful_return route_actual_and_return return_eligible_calls first_return_explicit_bound return_accepted_bound_reset_calls return_eligible_after_displacement return_success_after_displacement cold_steps_no_strict_route cold_steps_no_strict_route_moved cold_steps_route_unknown owner_deaths_at_exit owned_steps health_loss_sum route_t4_hp_sum route_t4_hp_change_sum route_t4_deaths'.split()
    return {key: round(float(c[key]),7) if isinstance(c[key],float) else int(c[key]) for key in keys}

def combine(groups):
    result=Counter()
    for group in groups:result.update(group)
    return result

def wins_by_seed(records, plan,kind):
    return [int(sum(r['win'] for r in records if r['arm']==arm_for(plan,kind,s))) for s in actor_seeds(kind)]

def stats(trajectory_rows,certificates,n):
    records={(r['arm'],r['scene']):r for r in trajectory_rows}
    cards={}
    for plan in PLANS:
        for kind in KINDS:
            ids=[arm_for(plan,kind,s) for s in actor_seeds(kind)]
            if (ids[0],1) not in records:continue
            groups=[r for r in trajectory_rows if r['arm'] in ids]
            data={strat:numeric(combine(r['counts'][strat] for r in groups)) for strat in ('all','injured_start','healthy_start')}
            data['wins']=wins_by_seed(trajectory_rows,plan,kind)
            data['per_seed']=[dict(seed=s,**numeric(combine(records[arm_for(plan,kind,s),i]['counts']['all'] for i in range(1,n+1)))) for s in actor_seeds(kind)]
            data['games_without_route_opp']=sum(r['counts']['all']['route_windows']==0 for r in groups)
            data['games_without_invocation']=sum(r['counts']['all']['invocations']==0 for r in groups)
            matched=[c for c in certificates if c['arm'] in ids]
            data['first_same_state']={k:sum(int(c.get(k,False)) for c in matched) for k in ('unchanged','observed_first_route','parent_chose_lower','candidate_chose_lower','parent_real_lower','candidate_real_lower','common_first_comparable')}
            cards[plan+'_'+kind]=data
    return cards

RATES={
    'chosen_lower_on_first_opportunity':('route_first_chosen_lower','route_windows'),
    'confirmed_move_and_lower_on_first_opportunity':('route_actual_move_lower','route_windows'),
    'confirmed_chosen_lower_and_move_and_lower_on_first_opportunity':('route_targeted_actual_move_lower','route_windows'),
    'observed_lower_among_known':('route_actual_lower','route_known_actual'),
    'unknown_exposure_on_first_opportunity':('route_unknown_actual','route_windows'),
    'had_return_after_route_opp':('route_had_return','route_windows'),
    'successful_return_after_route_opp':('route_had_successful_return','route_windows'),
    'actual_lower_and_successful_return_per_opportunity':('route_actual_and_return','route_windows'),
    'actual_lower_and_successful_return_per_invocation':('route_actual_and_return','invocations'),
    'return_success_per_moved_invocation':('return_accepted_bound_reset_calls','moved_calls'),
    'return_success_per_return_eligible':('return_accepted_bound_reset_calls','return_eligible_calls'),
    't4_health_difference_from_start':('route_t4_hp_change_sum','route_windows'),
    't4_death_rate':('route_t4_deaths','route_windows'),
    'owned_hp_loss':('health_loss_sum','owned_steps')}
def paired(records,n):
    data={(r['arm'],r['scene']):r for r in records}
    draws=np.random.default_rng(11091).integers(0,n,size=(20000,n))
    def outcome(plan,kind,s,i):
        return int(data[arm_for(plan,kind,s),i]['win'])
    def interval(d):
        avg=np.array(d,dtype=float).mean(axis=1)
        return dict(estimate=float(avg.mean()),ci95=np.quantile(avg[draws].mean(axis=1),[.025,.975]).tolist())
    def ratio_vector(plan,kind,key):
        return np.array([sum(data[arm_for(plan,kind,s),i]['counts']['all'][key] for s in actor_seeds(kind)) for i in range(1,n+1)],float)
    def ratio_diff(plan,kind,reference,keys):
        def rate(k):
            num,den=(ratio_vector(plan,k,key) for key in keys)
            with np.errstate(divide='ignore',invalid='ignore'):
                bs=num[draws].sum(axis=1)/den[draws].sum(axis=1)
            return (float(num.sum()/den.sum()) if den.sum() else np.nan),bs
        r,rb=rate(kind);b,bb=rate(reference)
        diff=rb-bb;finite=diff[np.isfinite(diff)]
        return dict(estimate=float(r-b) if np.isfinite(r-b) else None,
                    ci95=np.quantile(finite,[.025,.975]).tolist() if finite.size else None,
                    valid_replicates=int(finite.size))
    out={}
    for plan in PLANS:
        for kind,other in [('control','parent'),('revised','parent'),('revised','control'),('human','parent'),('revised','human')]:
            d=np.array([[outcome(plan,kind,s,i)-outcome(plan,other,s,i) for s in SEEDS] for i in range(1,n+1)])
            pair=dict(win=interval(d),gained_lost=[[(d[:,j]==1).sum().item(),(d[:,j]==-1).sum().item()] for j in range(3)],
                      rates={metric:ratio_diff(plan,kind,other,keys) for metric,keys in RATES.items()})
            out[f'{plan}_{kind}_minus_{other}']=pair
    for kind in KINDS:
        delta=[[outcome('injured',kind,s,i)-outcome('old',kind,s,i) for s in SEEDS] for i in range(1,n+1)]
        out[f'{kind}_P1_minus_P0']=interval(delta)
    for ref in ('parent','control','human'):
        d=[[outcome('injured','revised',s,i)-outcome('old','revised',s,i)-outcome('injured',ref,s,i)+outcome('old',ref,s,i)
             for s in SEEDS] for i in range(1,n+1)]
        out[f'P1_minus_P0_interaction_revised_minus_{ref}']=interval(d)
    return out

def execute(split,baseline):
    n=SPLITS[split][1]
    selection=['rule','injured_parent_172','injured_human_172','old_parent_172','old_human_172'] if baseline else None
    rec,cert=summarize(split,selection)
    info=stats(rec,cert,n)
    out=dict(split=split,scenarios=n,games=len(rec),rule_wins=sum(r['win'] for r in rec if r['arm']=='rule'),arms=info,
             definitions='Parent/human run one checkpoint; control/revised pooled counters over three paired seed replicates of each scene. Start health strata use first row per call. Opportunity=first strictly improved route before first accepted cold move. Confirmed reduction requires accepted move, observed displacement, identical visible roster and strict observed reduction. Command+reset does not assign hit.')
    prefix=split+('_baseline' if baseline else '')
    if not baseline:
        p=paired(rec,n)
        out['paired']={k:{x:v for x,v in value.items() if x!='rates'} for k,value in p.items()}
        write(HERE/f'{split}_paired.json',p)
        write(HERE/f'{split}_audit.json',dict(split=split,native_games=len(rec),total_steps=sum(r['steps'] for r in rec),
            scene_count=n,sources_sha256=sha(HERE/'execution_freeze.json'),prefix_certificates=cert,scene_arms=rec))
    write(HERE/f'{prefix}_cards.json',out)
    print(split,'baseline' if baseline else 'full',len(rec),'wins',{k:v['wins'] for k,v in info.items()},flush=True)
if __name__=='__main__':
    execute(sys.argv[1],len(sys.argv)>2 and sys.argv[2]=='baseline')
