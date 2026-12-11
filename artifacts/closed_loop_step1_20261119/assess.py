"""Join frozen GLM decisions, native full-game comparisons and phase outcomes."""
import json
from pathlib import Path
from collections import Counter

import numpy as np

from model.review import read,sha

ROOT=Path(__file__).resolve().parent
SEEDS=(171,172,173)
PLAN={'P0':'old','P1':'injured'}
KINDS=('parent','control','revised','human')
def write(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def mean_interval(diff,draws):
    d=diff.mean(axis=1)
    return dict(mean=float(d.mean()),scene_clustered_percentile_95=np.quantile(d[draws].mean(axis=1),[.025,.975]).tolist(),
                gain_loss_by_head=[dict(gain=int((v>0).sum()),loss=int((v<0).sum())) for v in diff.T])
def evaluate(split):
    cards=read(ROOT/'evaluation'/f'{split}_cards.json')
    paired=read(ROOT/'evaluation'/f'{split}_paired.json')
    audit=read(ROOT/'evaluation'/f'{split}_audit.json')
    decisions=read(ROOT/'model/deploy/frozen.json')
    n=cards['scenarios']; assert n==audit['scene_count']
    results={(r['scene'],r['arm']):int(r['win']) for r in audit['scene_arms']}
    assert len(results)==n*17
    def scores(plan,kind):
        return np.array([[results[i,f"{PLAN[plan]}_{kind}_{s if kind in ('revised','control') else 172}"] for s in SEEDS] for i in range(1,n+1)])
    old=decisions['old_plan']; new=decisions['new_plan']
    draws=np.random.default_rng(33319).integers(0,n,size=(20000,n))
    contrasts={}
    for kind in KINDS:
        contrasts[f'{kind}_new_plan_vs_old_plan']=mean_interval(scores(new,kind)-scores(old,kind),draws)
    for key in ('P0','P1'):
        contrasts[key+'_new_library_vs_old_library']=mean_interval(scores(key,'revised')-scores(key,'parent'),draws)
    contrasts['upper_lower_interaction']=mean_interval((scores(new,'revised')-scores(old,'revised'))-(scores(new,'parent')-scores(old,'parent')),draws)
    contrasts['compared_endpoints_newnew_minus_oldold']=mean_interval(scores(new,'revised')-scores(old,'parent'),draws)
    model=read(ROOT/'model/contract.json')
    assert model['witness_verified'] and model['route_weight']==.1
    arm=cards['arms']['injured_revised']; total=arm['all']
    def ratio(a,b):
        return total[a]/total[b] if total[b] else None
    physical=ratio('route_actual_move_lower','route_windows')
    return_rate=ratio('return_accepted_bound_reset_calls','return_eligible_calls')
    opposite={}
    for ref in ('parent','control','human'):
        p=paired[f'injured_revised_minus_{ref}']
        r=p['rates']['confirmed_move_and_lower_on_first_opportunity']
        opposite[ref]=dict(physical=r,win=p['win'],wins_lost=p['gained_lost'],
                           post_move_reset=p['rates']['return_success_per_return_eligible'],
                           access_later=p['rates']['had_return_after_route_opp'])
    checks=dict(realized_physical_at_least_65pct=physical is not None and physical>=.65,
                delta_vs_ordinary_at_least_10pp=opposite['control']['physical']['estimate'] is not None and opposite['control']['physical']['estimate']>=.1,
                explicit_bound_reset_rate_at_least_90pct=return_rate is not None and return_rate>=.90,
                win_superiority_over_both_ref_and_simple_rule=all(opposite[ref]['win']['ci95'][0]>0 for ref in ('parent','human')),
                sample_win_increase_over_parent=opposite['parent']['win']['estimate']>0)
    return dict(split=split,old_description_plan=old,new_description_plan=new,model_facts_valid={k:v['valid'] for k,v in decisions['descriptions'].items()},
                wins_by_plan_and_kind={key: {kind:scores(key,kind).sum(axis=0).tolist()[:(3 if kind in ('revised','control') else 1)] for kind in KINDS} for key in ('P0','P1')},
                win_contrasts=contrasts,primary_against=opposite,prediction_checks=checks,
                physical=physical,return_rate=return_rate,training_target='explicit action guidance via aggregate probability of legal improving directions',
                route_tokens=model['usage'],final_upper_tokens={k:v['usage'] for k,v in decisions['descriptions'].items()},
                deployment_used_test_results=False,requires_independent_training_seeds=True,
                current_admission='keep_under_study' if not checks['win_superiority_over_both_ref_and_simple_rule'] else 'review_all_skill_costs_before_manual_admission',
                sources={p:sha(ROOT/p) for p in ('PROTOCOL.md','model/contract.json','model/deploy/frozen.json',f'evaluation/{split}_paired.json',f'evaluation/{split}_cards.json')})
if __name__=='__main__':
    for split in ('development','fresh'):
        data=evaluate(split)
        write(ROOT/f'{split}_assessment.json',data)
        print(split,data['old_description_plan'],data['new_description_plan'],data['prediction_checks'],data['wins_by_plan_and_kind'])
