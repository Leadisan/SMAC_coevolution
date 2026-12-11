"""Pair every complete native trajectory by scenario and initial state, retaining all outcomes."""
import gzip
import json
import math
from collections import Counter
from pathlib import Path
import numpy as np
from behavior import summarize
from prepare import arm_for, actor_seeds
from evaluate import HERE, ROOT, LEARNING, STUDY, CONTRACT, deployment_frozen, arms, parse_arm, trial_dir, read, sha, write

SEEDS = (171,172,173)
MAP = ROOT/'smacv2/smacv2/env/starcraft2/maps/SMAC_Maps/32x32_flat.SC2Map'


def load_trial(split, arm, scene, sample):
    d=trial_dir(split,arm,scene)
    mark=read(d/'completed.json')
    path=d/f"attempt-{mark['attempt']}"
    r=read(path/'result.json')
    ep=r['episode']
    archive=r['archive']
    assert sha(path/'result.json')==mark['result_sha256']
    assert read(path/'exit.json')['returncode']==0 and r['status']=='complete' and ep['complete']
    assert (r['arm'],r['scene'],r['split'])==(arm,scene,split)
    assert ep['scenario_sha256']==r['scenario_sha256']==sample['sha256']
    assert ep['sc2_seed']==r['sc2_seed']==sample['sc2_seed']
    assert ep['initial_state_sha256']==r['initial_state_sha256'] and ep['balance_audit']['passed']
    assert r['execution_freeze_sha256']==sha(HERE/'execution_freeze.json')
    assert r['contract_sha256']==sha(CONTRACT)
    assert r['trajectory_sha256']==sha(path/'trajectory.jsonl.gz')
    assert archive['replay_sha256']==sha(path/'episode.SC2Replay')==ep['replay_sha256']
    assert archive['physical_map']==str(MAP) and archive['game_loops']==2+8*ep['steps']
    assert archive['game_version']=='4.10.0.75689' and archive['tracker_events']>0
    plan, policy=parse_arm(arm)
    if policy:
        lib = arm.split('_')[1]
        assert sha(policy)==r['policy_sha256']==read(HERE / f'checkpoints_{lib}.json')[arm.split('_')[2]]
    else:
        assert r['policy_sha256'] is None
    with gzip.open(path/'trajectory.jsonl.gz','rt') as f:
        rows=[json.loads(l) for l in f]
    assert len(rows)==ep['steps']==r['steps']
    assert abs(sum(row['reward_env'] for row in rows)-ep['reward'])<1e-7
    counts=Counter()
    ends=Counter()
    submissions=Counter()
    invocations={}
    for i,row in enumerate(rows):
        assert row['step']==i+1 and row['game_loop']==2+8*i
        assert row['terminated']==(i+1==len(rows))
        assert row['terminated']==(row['true_terminal'] or row['time_limit'])
        acts,bases,mask=row['actions'],row['base_actions'],row['masks']
        assert len(acts)==len(bases)==len(mask)==5
        assert all(0<=a<len(m) and m[a] for a,m in zip(acts,mask))
        owner=row['owner']
        assert all(a==b or (j==owner and plan!='rule') for j,(a,b) in enumerate(zip(acts,bases)))
        counts['joint_steps']+=1
        counts['joint_diff_from_same_state_rule_proposal']+=acts!=bases
        counts['observation_errors']+=row['observation_errors']
        assert row['native_response_mapping']=='exact'
        assert len(row['native_submissions'])==5
        assert all(ack==('dead_noop' if act==0 else 'accepted') for ack,act in zip(row['native_submissions'],acts))
        submissions.update(row['native_submissions'])
        if owner is None:
            continue
        key=row['invocation']
        batch=invocations.setdefault(key,[])
        assert row['elapsed']==len(batch)<4 and row['started']==(not batch)
        if not batch:
            assert (owner,row['target'])==tuple(row['eligible'])
            assert row['owner_cd']>8 and row['masks'][owner][6+row['target']]
            assert plan!='injured' or row['owner_hp_before']<=.8
        else:
            assert batch[-1]['option_end'] is None and row['step']==batch[-1]['step']+1
            assert owner==batch[0]['owner'] and row['target']==batch[0]['target']
        batch.append(row)
        a=acts[owner]
        assert row['owner_action']==a
        counts['active_owner_steps']+=1
        counts['cooldown_move_submissions']+=row['owner_cd']>8 and 2<=a<=5
        counts['ready_opportunities']+=row['ready_opportunity']
        counts['scorable_ready']+=row['scorable_ready']
        counts['ready_resets']+=row['ready_attack_reset']
        counts['bound_resets']+=row['bound_attack_reset']
        if row['ready_attack_reset']:
            assert a>=6 and row['ready_opportunity'] and row['cooldown_reset'] and row['owner_alive_after']
            counts['ready_resets_with_accepted_command']+=row['native_submissions'][owner]=='accepted'
        counts['hp_loss_sum']-=row['component_safety']
        counts['owner_changed_rule_action']+=a!=row['owner_rule_action']
        if plan!='rule':
            prior=any(r['owner_cd']>8 and 2<=r['owner_action']<=5 and r['native_submissions'][owner]=='accepted' for r in batch[:-1])
            eligible=bool(prior and row['owner_cd']<=8 and mask[owner][6+row['target']])
            assert prior==row['phase_prior_accepted_move'] and eligible==row['phase_eligible']
            assert row['phase_used']==(eligible and lib!='parent')
            if row['phase_used']:
                counts['head_executed_steps']+=1
                counts['head_diff_parent_argmax_steps']+=a!=row['parent_owner_action']
            else:
                assert row['parent_owner_action']==a
                counts['certified_base_steps']+=1
            assert row['bound_target_action']==6+row['target']
            if not prior:
                counts['certified_pre_move_steps']+=1
                assert a==row['parent_owner_action']
                if row['route'] is not None:
                    route=row['route']
                    label=('lower' if route['has_lower_route'] is True else 'none' if route['has_lower_route'] is False else 'unknown')
                    counts['route_steps_'+label]+=1
                    counts['route_any_accepted_'+label]+=int(route['move_accepted'])
                    counts['route_safer_accepted_'+label]+=int(route['lower_move_accepted'])
            if row['route'] is not None:
                assert row['owner_cd']>8
                assert row['route']['move_accepted']==(2<=a<=5)
        if row['option_end']:
            ends[row['option_end']]+=1
    assert len(invocations)==ep['invocations']==sum(ends.values())
    counts['games']=1
    counts['no_invocations']=not invocations
    counts['invocations']=len(invocations)
    for window in invocations.values():
        assert window[-1]['option_end'] is not None
        cold=[i for i,r in enumerate(window) if 2<=r['owner_action']<=5 and r['owner_cd']>8 and r['native_submissions'][r['owner']]=='accepted']
        if cold:
            counts['windows_with_cooldown_move']+=1
            later=window[cold[0]+1:]
            counts['windows_with_move_then_ready_opportunity']+=any(r['scorable_ready'] for r in later)
            counts['windows_with_move_then_ready_reset']+=any(r['ready_attack_reset'] for r in later)
            counts['windows_with_move_then_bound_ready_reset']+=any(r['bound_attack_reset'] for r in later)
    if plan!='rule':
        for batch in invocations.values():
            avail=[r for r in batch if not r['phase_prior_accepted_move'] and r['route'] and r['route']['has_lower_route'] is True]
            if avail:
                counts['route_opportunity_windows']+=1
                counts['route_first_any_accepted']+=avail[0]['route']['move_accepted']
                counts['route_first_safer_accepted']+=avail[0]['route']['lower_move_accepted']
                counts['route_window_ever_safer']+=any(r['route']['lower_move_accepted'] for r in avail)
    counts.update(summarize(rows, invocations))
    counts['wins_with_invocation'] = int(bool(invocations) and ep['outcome']=='win')
    counts['wins_without_invocation'] = int(not invocations and ep['outcome']=='win')
    counts['games_with_invocation'] = int(bool(invocations))
    assert counts['eligible_steps']==counts['eligible_pre_exit_steps']+counts['eligible_exit_steps']
    assert counts['successful_windows']==counts['all_invocations_later_bound_reset']<=counts['eligible_windows']<=counts['move_windows']
    return {'scene':scene,'sc2_seed':r['sc2_seed'],'initial':r['initial_state_sha256'],'outcome':ep['outcome'],
            'win':int(ep['outcome']=='win'),'counts':dict(counts),'ends':dict(ends),'acks':dict(submissions),
            'steps':len(rows),'attempts':len(list(d.glob('attempt-*'))),
            'result_sha256':mark['result_sha256'],'actions':[r['actions'] for r in rows],'states':[r['before_sha256'] for r in rows],
            'first_return':next(({'index':i,'owner':r['owner'],'target':r['target'],'owner_action':r['owner_action'],
                                  'accepted_bound':r['owner_action']==6+r['target'] and r['native_submissions'][r['owner']]=='accepted',
                                  'bound_reset':r['bound_attack_reset']} for i,r in enumerate(rows) if r['phase_eligible']),None),
            'signatures':[(r['before_sha256'], r['base_actions'], r['base_skill'], r['eligible'], r['owner'],r['target'],
                           r['invocation'],r['elapsed'],r['phase_prior_accepted_move'],r['phase_eligible'],
                           r.get('parent_owner_action'),r.get('parent_hidden_before_sha256'),
                           r.get('parent_hidden_after_sha256')) for r in rows]}


def describe(vector):
    values=np.array(vector,dtype=float)
    rg=np.random.default_rng(981117)
    n=len(values)
    means=values[rg.integers(0,n,size=(20000,n))].mean(1)
    return {'per_scene':list(map(float,vector)),'mean':float(values.mean()),
            'cluster_bootstrap_percentile95':np.quantile(means,[.025,.975]).tolist(),
            'bootstrap_replicates':20000,'unique_scenarios':n}


def compare(lhs,rhs,by_arm):
    left,right=by_arm[lhs],by_arm[rhs]
    deltas=[]
    scenes=[]
    for x,y in zip(left,right):
        assert x['initial']==y['initial'] and x['sc2_seed']==y['sc2_seed']
        zipped=list(zip(x['actions'],y['actions']))
        first=next((i for i,(a,b) in enumerate(zipped) if a!=b),None)
        prefix=(first+1 if first is not None else len(zipped))
        comparable=all(a==b for a,b in zip(x['states'][:prefix],y['states'][:prefix]))
        identical=x['actions']==y['actions']
        if identical:
            assert x['win']==y['win']
        certificate=None
        matched_return=None
        same_plan_parent_pair=(rhs!='rule' and lhs.split('_')[0]==rhs.split('_')[0] and rhs.split('_')[1]=='parent')
        if same_plan_parent_pair:
            assert x['signatures'][:prefix]==y['signatures'][:prefix]
            lret,rret=x['first_return'],y['first_return']
            if lret is None or rret is None:
                assert lret is None and rret is None and identical
            else:
                j=lret['index']
                assert rret['index']==j and (first is None or j<=first)
                assert x['signatures'][j]==y['signatures'][j]
                matched_return={'step':j+1,'owner':lret['owner'],'target':lret['target'],
                                'state_sha256':x['signatures'][j][0],
                                'parent_owner_action':rret['owner_action'],'candidate_owner_action':lret['owner_action'],
                                'parent_accepted_bound':rret['accepted_bound'],'candidate_accepted_bound':lret['accepted_bound'],
                                'parent_bound_reset':rret['bound_reset'],'candidate_bound_reset':lret['bound_reset']}
            if first is None:
                assert identical
            else:
                sig=x['signatures'][first]
                owner,target=sig[4],sig[5]
                assert sig[8] and sig[9] and owner is not None
                ax=x['actions'][first]; ay=y['actions'][first]
                assert ay[owner]==sig[10] and ax[owner]!=ay[owner] and all(i==owner or a==b for i,(a,b) in enumerate(zip(ax,ay)))
                certificate={'owner':owner,'target':target,'step':first+1,'invocation':sig[6],'elapsed':sig[7],
                             'parent_action':ay[owner],'candidate_action':ax[owner],'legal_ready_bound_after_accepted_move':True,
                             'state_sha256':sig[0],'parent_hidden_before_sha256':sig[11],'parent_hidden_after_sha256':sig[12]}
        delta=x['win']-y['win']
        deltas.append(delta)
        scenes.append({'scene':x['scene'],'first_differing_joint_action_step':None if first is None else first+1,
                       'equal_full_joint_actions':identical,'observable_prefix_identical_through_first_choice':comparable,
                       'same_plan_parent_prefix':same_plan_parent_pair,'first_matched_return':matched_return,'first_divergence_certificate':certificate,'delta_win':delta,'outcomes':[x['outcome'],y['outcome']]})
    gains=deltas.count(1)
    losses=deltas.count(-1)
    discord=gains+losses
    exact=min(1.,2*sum(math.comb(discord,k) for k in range(min(gains,losses)+1))/2**discord)
    return {'lhs':lhs,'rhs':rhs,'lhs_wins':sum(z['win'] for z in left),'rhs_wins':sum(z['win'] for z in right),
            'gained':gains,'lost':losses,'tie_win_indicator':deltas.count(0),'net':gains-losses,
            'exact_two_sided_mcnemar':exact,'equal_full_joint_actions':sum(x['equal_full_joint_actions'] for x in scenes),
            'prefix_mismatches':sum(not x['observable_prefix_identical_through_first_choice'] for x in scenes),
            'scenes':scenes}


def analyze(split):
    if split=='fresh':
        assert deployment_frozen()
    frozen=read(HERE/'execution_freeze.json')
    for f,d in frozen.items():
        assert sha(ROOT/f)==d
    proto=read(HERE/'protocol.json')
    m=read(HERE/f'{split}_manifest.json')
    assert sha(HERE/f'{split}_manifest.json')==proto['splits'][split]['file_sha256']
    train=[e for s in SEEDS for e in read(LEARNING/f'manifest-{s}.json')['episodes']]
    assert {e['sha256'] for e in train}.isdisjoint(e['sha256'] for e in m['episodes'])
    assert {e['sc2_seed'] for e in train}.isdisjoint(e['sc2_seed'] for e in m['episodes'])
    assert len({e['sha256'] for e in train})==len(train)
    by_arm={a:[load_trial(split,a,i,e) for i,e in enumerate(m['episodes'],1)] for a in arms()}
    summary={}
    for a,games in by_arm.items():
        totals,ends,acks=Counter(),Counter(),Counter()
        for g in games:
            totals.update(g['counts']);ends.update(g['ends']);acks.update(g['acks'])
        summary[a]={'outcomes':dict(Counter(g['outcome'] for g in games)),'wins':sum(g['win'] for g in games),
                    'counts':dict(totals),'end_reasons':dict(ends),'native_submissions':dict(acks)}
    pairs={}
    def add_pair(left,right):
        pairs[f'{left}-vs-{right}']=compare(left,right,by_arm)
    for a in arms()[1:]:
        add_pair(a,'rule')
    grouped={}
    for plan in ('injured','old'):
        for target,baseline in [('revised','parent'),('revised','control'),('control','parent')]:
            vectors=[]
            for seed in SEEDS:
                left,right=arm_for(plan,target,seed),arm_for(plan,baseline,seed)
                add_pair(left,right)
                vectors.append([x['win']-y['win'] for x,y in zip(by_arm[left],by_arm[right])])
            grouped[f'{plan}_{target}_minus_{baseline}']=describe(np.mean(vectors,axis=0))
    for lib in ('parent','control','revised'):
        vectors=[]
        for seed in actor_seeds(lib):
            p1,p0=f'injured_{lib}_{seed}',f'old_{lib}_{seed}'
            add_pair(p1,p0)
            vectors.append([x['win']-y['win'] for x,y in zip(by_arm[p1],by_arm[p0])])
        grouped[lib+'_injured_minus_old']=describe(np.mean(vectors,axis=0))
    for newer,prior in [('revised','control'),('revised','parent'),('control','parent')]:
        p_new=np.array(grouped[newer+'_injured_minus_old']['per_scene'])
        p_prior=np.array(grouped[prior+'_injured_minus_old']['per_scene'])
        grouped[f'interaction_{newer}_{prior}']=describe(p_new-p_prior)
    strip=lambda g:{k:v for k,v in g.items() if k not in ('actions','states','signatures')}
    report={'status':'complete','split':split,'manifest_sha256':m['sha256'],'execution_freeze_sha256':sha(HERE/'execution_freeze.json'),
            'games':len(arms())*len(m['episodes']),'unique_scenarios':len(m['episodes']),
            'game_steps':sum(g['steps'] for games in by_arm.values() for g in games),
            'failed_attempts':sum(g['attempts']-1 for games in by_arm.values() for g in games),
            'native_replays_checked':sum(len(games) for games in by_arm.values()),
            'paired':pairs,'arms':summary,'scenario_clustered':grouped,'episodes':{a:list(map(strip,r)) for a,r in by_arm.items()}}
    assert len({g['initial'] for g in by_arm['rule']})==len(m['episodes'])
    assert not any(p['prefix_mismatches'] for p in pairs.values())
    for a in arms():
        assert summary[a]['counts']['observation_errors']==0
        if a=='rule':
            assert summary[a]['counts']['joint_diff_from_same_state_rule_proposal']==0
    report['measurement_source_sha256']={p:sha(HERE/p) for p in ('audit.py','behavior.py')}
    write(HERE/f'{split}_audit.json',report)
    print(split,report['games'],report['game_steps'],report['failed_attempts'],flush=True)


if __name__=='__main__':
    import sys
    for name in sys.argv[1:]:
        analyze(name)
