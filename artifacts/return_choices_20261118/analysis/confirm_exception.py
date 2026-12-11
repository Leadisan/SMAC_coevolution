"""Verify the second model's new exception on independent full-game and one-time interventions."""
from collections import Counter
import json
from pathlib import Path
import math

from rediscovery import matches
from verify_pairs import confirm_values, trace, sha

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
read=lambda p:json.loads(p.read_text())
ANY='live_rule_other_legal_attack'
def trigger(row):
    return bool(row['anchor']) and matches(ANY,row['anchor'])

def guard(rows, mode, selected=None):
    seen=set()
    moved=False
    inv=None
    times=[]
    for r in rows:
        if r['invocation']!=inv: inv=r['invocation'];moved=False
        owner=r['owner']
        if owner is None:
            assert r['execution']=='team_rule'
            continue
        target=6+r['target']
        eligible=moved and r['owner_cd']<=8 and bool(r['masks'][owner][target])
        first=eligible and inv not in seen
        assert first==bool(r['anchor']) and eligible==r['phase_eligible']
        if first: seen.add(inv)
        use=first and trigger(r) and mode!='reference' and (mode=='candidate' or r['step']==selected)
        expected=r['base_actions'][owner] if use else target if eligible else r['parent_owner_action']
        assert expected==r['owner_action']
        assert not use or r['anchor']['rule_action']==expected and expected!=target and expected>=6 and r['native_submissions'][owner]=='accepted'
        assert all(a==r['base_actions'][i] for i,a in enumerate(r['actions']) if i!=owner)
        if use: times.append(r['step'])
        if r['owner_cd']>8 and 2<=r['owner_action']<=5 and r['native_submissions'][owner]=='accepted': moved=True
    return times

def record(x,sign):
    x['win_gain']+=sign>0;x['win_loss']+=sign<0;x['win_tie']+=sign==0
def main():
    follow=ROOT/'followup'
    fork=ROOT/'native/confirmation'
    model=read(ROOT/'model/followup_frozen.json')
    assert model['status']=='frozen' and model['action']=='switch' and model['predicate']=='rule_alternate_attack'
    scenes=read(follow/'confirmation_manifest.json')['episodes']
    assert len(scenes)==24
    earlier=[read(ROOT/'scenes'/f'{s}_manifest.json')['episodes'] for s in ('discovery','validation')]
    for key in ('sha256','sc2_seed'):
        assert {e[key] for e in scenes}.isdisjoint({e[key] for r in earlier for e in r})
    totals=Counter();expected={}; rr={};outcomes=Counter();local=Counter();scored=[]
    for s, sc in enumerate(scenes,1):
        path=follow/'games'/f'scene-{s:03}'
        rm,r=trace(path/'reference',follow/'games.py'); cm,c=trace(path/'candidate',follow/'games.py')
        assert rm['episode']['initial_state_sha256']==cm['episode']['initial_state_sha256']
        assert rm['episode']['scenario_sha256']==cm['episode']['scenario_sha256']==sc['sha256']
        times=guard(c,'candidate')
        assert not guard(r,'reference')
        assert times==[x['step'] for x in cm['executions']]
        qualifies=[q for q in r if trigger(q)]
        for q in qualifies:expected[(s,q['step'])]=q
        local['reference_anchors']+=sum(bool(q['anchor']) for q in r)
        local['reference_no_anchor_games']+=not any(q['anchor'] for q in r)
        local['reference_condition_games']+=bool(qualifies)
        for old,new in zip(r,c):
            assert old['manager_before_sha256']==new['manager_before_sha256'] and old['before_sha256']==new['before_sha256']
            if old['actions']!=new['actions']:
                assert old['phase_eligible'] and new['step'] in times
                assert old['parent_hidden_after_sha256']==new['parent_hidden_after_sha256']
                break
        else: assert r==c
        ro,co=rm['episode']['outcome'],cm['episode']['outcome']
        record(totals,int(co=='win')-int(ro=='win'))
        outcomes[ro+'_to_'+co]+=1
        totals['trigger_calls']+=len(times);totals['trigger_scenes']+=bool(times);totals['paired_games']+=1
        scored.append(dict(scene=s,reference=ro,candidate=co,reference_anchors=len(qualifies),candidate_interventions=times))
        rr[s]=(rm,r)
    fdata=[json.loads(l) for l in (fork/'pairs.jsonl').read_text().splitlines()]
    assert set(expected)=={(r['scene'],r['step']) for r in fdata} and len(fdata)==len(expected)
    fc=Counter();fh=Counter();supported=Counter(); eligible_scenes=set();terms=Counter()
    for p in fdata:
        s,t=p['scene'],p['step']
        q=expected[s,t];a=q['anchor']
        nm,n=trace(fork/f'scene-{s:03}'/f'step-{t:03}'/'switch',ROOT/'native/confirm.py')
        rm,r=rr[s]
        assert nm['episode']['initial_state_sha256']==rm['episode']['initial_state_sha256']
        assert n[:t-1]==r[:t-1] and guard(n,'fork',t)==[t]
        fields=('before_sha256','anchor','manager_before_sha256','parent_hidden_after_sha256','parent_hidden_before_sha256','masks','native_outcome_before')
        assert all(n[t-1][k]==q[k] for k in fields)
        confirm_values(a,p['reference'],rm,r);confirm_values(a,p['candidate'],nm,n)
        ro,co=p['reference']['outcome'],p['candidate']['outcome']
        record(fc,int(co=='win')-int(ro=='win'));terms[ro+'_to_'+co]+=1
        hp=p['candidate']['owner_hp_ratio_t4']-p['reference']['owner_hp_ratio_t4']
        fh['plus_5pp']+=hp>=.05-1e-9;fh['minus_5pp']+=hp<=-.05+1e-9
        fc['matched_forks']+=1;eligible_scenes.add(s);supported[s]+=int(co=='win')-int(ro=='win')
    fail=totals['win_loss']>0 or fc['win_loss']>0 or totals['win_gain']<=1
    out=dict(status='complete',model_receipt_sha256=sha(ROOT/'model/followup_frozen.json'),
        original_preregistered_falsifier=model['model_response']['falsifier'],rejected_by_frozen_gate=fail,
        deployed_games=dict(**totals,raw_outcomes=outcomes,matched_pairs=scored),
        single_forks=dict(**fc,raw_outcomes=terms,qualifying_scenes=len(eligible_scenes),
          scene_positive_net=sum(x>0 for x in supported.values()),owner_hp_four_steps=fh,**local),
        zero_discordance_one_sided_95_upper_if_zero=(1-.05**(1/24)) if totals['win_gain']+totals['win_loss']==0 else None)
    (HERE/'confirmation_audit.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
    print('deployment',totals,outcomes,'isolated',fc,fh,'support',local,'failure',fail)
if __name__=='__main__':main()
