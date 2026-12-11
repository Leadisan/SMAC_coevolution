"""Whole-scene outcome tests and owner-bound first timing divergence audits."""
from collections import Counter, defaultdict
import gzip
import json
import math
import sys

import numpy as np
from layout import ARMS, HERE, ROOT, STUDY, game, lock, manifest, now, read, rnd, sha, write


def verify_provenance(round_id):
    r=int(round_id); policy=STUDY/f'learning/round_{r:03d}/policy.json'; refs=read(policy)['provenance']
    assert refs
    for name,h in refs.items():
        path=(STUDY/name).resolve(); assert path.is_relative_to(STUDY) and sha(path)==h,path
    receipt=rnd(r)/'provenance.json'
    if receipt.exists():assert read(receipt)['policy_sha256']==sha(policy)
    else:write(receipt,dict(utc=now(),policy_sha256=sha(policy),verified=refs))


def audit_game(r, split, arm, i, scenario):
    home=game(r,split,arm,i); receipt=read(home/'completed.json'); where=home/f"attempt-{receipt['attempt']}"
    result=read(where/'result.json'); ep=result['episode']; proc=read(where/'exit.json')
    assert proc['code']==0 and receipt['result_sha256']==sha(where/'result.json')
    assert (result['arm'],result['scene'],result['split'])==(arm,i,split)
    assert result['trajectory_sha256']==sha(where/'trajectory.jsonl.gz') and result['lock_sha256']==sha(lock(r,arm))
    assert result['manifest_sha256']==sha(manifest(split)) and ep['replay_sha256']==sha(where/'episode.SC2Replay')==result['archive']['replay_sha256']
    assert ep['complete'] and ep['balance_audit']['passed'] and (ep['scenario_sha256'],ep['sc2_seed'])==(scenario['sha256'],scenario['sc2_seed'])
    if split!='development': assert read(HERE/'releases'/f'{split}.json')['utc']<=proc['started']
    with gzip.open(where/'trajectory.jsonl.gz','rt') as stream: rows=[json.loads(s) for s in stream]
    assert len(rows)==ep['steps'] and rows[-1]['terminated']
    counts=Counter(games=1,wins=int(ep['outcome']=='win'),steps=len(rows));n_opps=0
    for j,row in enumerate(rows):
        assert row['step']==j+1 and row['observation_errors']==0 and all(mask[action] for action,mask in zip(row['actions'],row['masks']))
        before=row['timing_state_before']; after=row['timing_state_after']
        if j:assert before==rows[j-1]['timing_state_after']
        assert before['observation']==row['before_sha256'] and after['previous_actions']==row['actions']
        opp=row['timing_opportunity'];choice=row['timing_choice_eligible'];defer=row['timing_deferred'];check=row['timing_recheck']; offer=row['timing_offer']
        assert bool(offer)==opp and choice==(opp and before['pending'] is None) and bool(row['started'])==(opp and not defer)
        assert row['timing_rule_actions']==row['base_actions'] and len(row['base_actions'])==5
        if arm.endswith('P0'):assert not defer and check is None
        if row['owner'] is None: assert row['actions']==row['base_actions']
        else:
            owner=row['owner']; assert all(a==b for k,(a,b) in enumerate(zip(row['actions'],row['base_actions'])) if k!=owner) and row['native_submissions'][owner]=='accepted'
            actual=row['owner_action']; ref=row['movement_reference_action']
            assert actual==row['actions'][owner] and (2<=actual<=5)==(2<=ref<=5)
            if arm.startswith('K0') or not row['direction_gate']:assert actual==ref
            if row['direction_gate']:assert actual in row['direction_allowed'] and len(row['direction_allowed'])>=2
            counts.update(native_direction_choice=int(row['direction_gate']),direction_switched=int(actual!=ref))
            if row['started']:assert offer==[owner,row['target']]
            if row['return_eligible']:assert row['phase_prior_accepted_move'] and row['owner_action']==row['target']+6
        counts.update(opportunities=int(opp),timing_choices=int(choice),invocations=int(row['started']),deferrals=int(defer));n_opps+=int(opp)
        if defer:
            assert choice and row['owner'] is None and row['actions']==row['base_actions'] and before['hidden']==after['hidden']
            assert before['invocations']==after['invocations'] and not after['active']
            if not row['terminated']:assert rows[j+1]['timing_recheck']['pair']==offer and not rows[j+1]['timing_deferred']
        if check:
            if check['status']=='episode_ended_before_recheck':assert defer and row['terminated']
            else:assert j>0 and rows[j-1]['timing_deferred'] and check['source_step']==j
            if check['status']=='same_pair_started':assert row['started'] and offer==check['pair'] and check['original_still_eligible']
            if check['status']=='new_pair_started':assert row['started'] and offer!=check['pair']
            counts[f"recheck_{check['status']}"]+=1
            for reason in check['original_reasons']:counts[f'original_{reason}']+=1
    counts['games_no_opportunity']=int(not n_opps);counts['games_no_deferral']=int(not counts['deferrals'])
    assert counts['invocations']==ep['invocations']
    return ep['initial_state_sha256'],rows,counts


def window(rows,idx,owner,target):
    span=rows[idx:idx+4]
    events=[]; moved=False;submitted=False;reset=False
    for row in span:
        action=row['actions'][owner]; accepted=row['native_submissions'][owner]=='accepted'; on_pair=(row['owner'],row['target'])==(owner,target)
        attack=action==target+6 and accepted
        submitted|=moved and attack
        reset|=moved and on_pair and attack and bool(row.get('bound_attack_reset'))
        moved|=2<=action<=5 and accepted
        events.append(dict(step=row['step'],action=action,rule=row['base_actions'][owner],available_attack=bool(row['masks'][owner][target+6]),accepted=accepted,on_original_skill=on_pair,started=row['started'],end=row['option_end']))
    return dict(events=events,horizon=len(span),hp_end=span[-1]['ally_hp_after'][owner],accepted_move=moved,accepted_original_target_attack_after_move=submitted,skill_observed_original_target_reset_after_move=reset)


def first_fork(base, other, wins, scene, lib, sc_seed):
    idx=next((j for j,row in enumerate(other) if row['timing_deferred']),None)
    prefix=min(len(base),len(other)) if idx is None else idx+1
    assert len(base)>=prefix
    for j in range(prefix):
        x,y=base[j],other[j]
        assert x['timing_state_before']==y['timing_state_before'] and x['masks']==y['masks'] and x['base_actions']==y['base_actions'] and x['timing_offer']==y['timing_offer'],(scene,lib,j,'prefix mismatch')
        if idx is None or j<idx: assert x['actions']==y['actions'] and x['timing_state_after']==y['timing_state_after']
    first_phys=next((j+1 for j,(x,y) in enumerate(zip(base,other)) if x['actions']!=y['actions']),None)
    if first_phys is None: assert len(base)==len(other) and wins[0]==wins[1]
    if idx is None:
        assert len(base)==len(other) and first_phys is None
        return None
    x,y=base[idx],other[idx]; owner,target=y['timing_offer'];assert x['started'] and (x['owner'],x['target'])==(owner,target)
    assert all(a==b for k,(a,b) in enumerate(zip(x['actions'],y['actions'])) if k!=owner)
    recheck=y['timing_recheck'] if y['terminated'] else other[idx+1]['timing_recheck']
    return dict(library=lib,scene=scene,sc2_seed=sc_seed,first_gate=idx+1,first_native_action_difference=first_phys,gate_actions_same=x['actions']==y['actions'],owner=owner,target=target,features=y['timing_features'],pre_state_sha256=x['before_sha256'], P0_joint=x['actions'],Pr_joint=y['actions'],restored_pair=recheck['status'],old_pair_causes=recheck['original_reasons'],already_valid_at_recheck=recheck['original_still_eligible'],P0_window=window(base,idx,owner,target),Pr_window=window(other,idx,owner,target),P0_win=wins[0],Pr_win=wins[1])


def summarize_forks(cases):
    compact={}
    for lib in ('K0','K1'):
        selected=[x for x in cases if x['library']==lib]
        def bucket(x):
            if x['Pr_win']>x['P0_win']:return 'Pr_gains'
            if x['Pr_win']<x['P0_win']:return 'Pr_loses'
            if x['first_native_action_difference'] is None:return 'same_full_actions'
            return 'both_win_changed_actions' if x['Pr_win'] else 'both_nonwin_changed_actions'
        buckets=defaultdict(list)
        for row in selected:buckets[bucket(row)].append(row)
        by_outcome={}
        for name,group in sorted(buckets.items()):
            c=Counter(games=len(group)); reasons=Counter();checks=Counter()
            for q in group:
                x,y=q['P0_window'],q['Pr_window'];diff=y['hp_end']-x['hp_end']
                c.update(first_gate_same_action=q['gate_actions_same'],first_gate_different_action=not q['gate_actions_same'],same_full_actions=q['first_native_action_difference'] is None,
                    Pr_health_higher=diff>1e-9,Pr_health_lower=diff < -1e-9,health_equal=abs(diff)<=1e-9,short_horizon=min(x['horizon'],y['horizon'])<4,
                    P0_returns=x['accepted_original_target_attack_after_move'],Pr_returns=y['accepted_original_target_attack_after_move'],P0_skill_reset=x['skill_observed_original_target_reset_after_move'],Pr_skill_reset=y['skill_observed_original_target_reset_after_move'])
                reasons.update(q['old_pair_causes']);checks[q['restored_pair']]+=1
            by_outcome[name]={'counts':c,'first_recheck':checks,'causes':reasons,'example':group[0]}
        compact[lib]=by_outcome
    return compact


def stats(outcomes,alpha):
    x=np.asarray(outcomes,dtype='int16'); a,b,c,d=x.T
    deltas=np.column_stack((d-b,c-a,b-a,d-c,(d-b)-(c-a)))
    keys=['Pr_minus_P0_K1','Pr_minus_P0_K0','K1_minus_K0_P0','K1_minus_K0_Pr','timing_by_library_interaction']
    n=len(x); rng=np.random.default_rng(20956661); draws=[]
    for start in range(0,50000,500):
        freq=rng.multinomial(n,np.full(n,1/n),size=min(500,50000-start)); draws.append((freq@deltas)/n)
    draws=np.concatenate(draws,axis=0);effects={}
    for i,k in enumerate(keys):
        v=deltas[:,i].tolist(); lower,upper,adjusted=np.quantile(draws[:,i],[.025,.975,alpha]); part=dict(estimate=sum(v)/n,ci95=[float(lower),float(upper)],lower_one_sided=float(adjusted),n=n,paired_bootstrap_reps=50000,scene_difference_distribution=dict(sorted(Counter(v).items())))
        if i<4:
            up=v.count(1); down=v.count(-1); discordant=up+down
            part.update(gained=up,lost=down,unchanged=n-discordant,exact_one_sided_p=sum(math.comb(discordant,j) for j in range(up,discordant+1))/2**discordant)
        effects[k]=part
    return effects


def report(round_id,split):
    r=int(round_id); folder=rnd(r); m=read(manifest(split)); independent=split!='development'; alpha=read(HERE/'releases'/f'{split}.json')['alpha'] if independent else .025
    raw=[]; allforks=[]; counters={a:Counter() for a in ARMS};initials={}
    for i,sc in enumerate(m['episodes'],1):
        traces={};values=[];initial=None
        for arm in ARMS:
            state,rows,counts=audit_game(r,split,arm,i,sc)
            if initial is None:initial=state
            assert state==initial
            traces[arm]=rows; values.append(counts['wins']); counters[arm].update(counts)
        raw.append(values);initials[i]=initial
        for lib in ('K0','K1'):
            p0=f'{lib}_P0';pr=f'{lib}_Pr'; w0=values[ARMS.index(p0)];w1=values[ARMS.index(pr)];case=first_fork(traces[p0],traces[pr],(w0,w1),i,lib,sc['sc2_seed'])
            if case:allforks.append(case)
    effects=stats(raw,alpha);primary=effects['Pr_minus_P0_K1']; inter=effects['timing_by_library_interaction']
    gate=independent and primary['estimate']>0 and primary['exact_one_sided_p']<=alpha
    counts=defaultdict(Counter)
    for case in allforks:
        c=counts[case['library']];c.update(games=1,gained=case['Pr_win']>case['P0_win'],lost=case['Pr_win']<case['P0_win'],both_win=case['Pr_win']==case['P0_win']==1,both_nonwin=case['Pr_win']==case['P0_win']==0,first_gate_same_action=case['gate_actions_same'],no_action_difference=case['first_native_action_difference'] is None)
    if not independent:
        write(folder/'development_first_forks.json',allforks)
        write(folder/'development_glm_examples.json',summarize_forks(allforks))
    outcomes=folder/f'{split}_outcomes.json';write(outcomes,dict(arms=ARMS,values=raw,initials=initials))
    obj=dict(utc=now(),round=r,split=split,scenes=len(raw),native_games=len(raw)*4,primary_pass=gate,new_library_particularly_benefits=gate and inter['lower_one_sided']>0,alpha=alpha,arms=counters,wins_by_arm={a:c['wins'] for a,c in counters.items()},first_fork_counts=counts,effects=effects,protocol=sha(HERE/'protocol.json'),model=sha(lock(r,'K1_Pr')),baseline=sha(lock(r,'K1_P0')),manifest=sha(manifest(split)),outcomes_sha256=sha(outcomes),interpretation='Four-step traces compare entire deployed policies after their first timing decision. Multiple downstream deferrals are possible. Skill-observed cooldown reset only scores the original tagged pair when skill owns command; accepted attacks and health use both controllers.')
    write(folder/f'{split}_report.json',obj)
    print(json.dumps(dict(win_counts={a:c['wins'] for a,c in counters.items()},primary=primary,interaction=inter,passed=gate),ensure_ascii=False))

if __name__=='__main__':
    if sys.argv[1]=='provenance':verify_provenance(sys.argv[2])
    else:report(*sys.argv[1:])
