"""Additional prespecified multi-route and four-step bound-owner health descriptions."""
from collections import Counter, defaultdict
import sys

import numpy as np

from prepare import HERE, KINDS, actor_seeds, arms, now, read, write
from choice_diagnosis import fetch
from audit import combined

SETTINGS=('all','one_direction','multiple_directions','subsequent_ready_return','multiple_with_subsequent_ready_return')
KEYS=('joint','actual','known','dead','alive','hp_start','hp_four','hp_call_exit','alive_call_exit','net_hp','loss','legal','submitted','reset')

def data(rows):
    groups=defaultdict(list)
    for r in rows:
        if r['owner'] is not None:
            groups[r['invocation']].append(r)
    data={k:Counter() for k in SETTINGS}
    empty=Counter(all_invocations=len(groups))
    for call in groups.values():
        r=next((row for row in call if row['route_eligible']),None)
        if r is None:
            empty['calls_without_first_eligible_opportunity']+=1
            continue
        q=r['route']; owner=r['owner']; multiple=len(q['lower_moves'])>=2
        assert multiple==r['trainable_competition'] and len(q['lower_moves'])>=1
        post=[x for x in call if x['step']>r['step'] and x['return_eligible']]
        submitted=[x for x in post if x['owner_action']==6+r['target'] and x['native_submissions'][owner]=='accepted']
        reset=any(x['bound_attack_reset'] for x in submitted)
        end=rows[min(r['step']+3,len(rows))-1]['ally_hp_after'][owner]; start=r['owner_hp_before']
        known=q['same_roster_observed_lower'] is not None
        obs=q['move_accepted'] and q['displaced'] is True and known and q['same_roster_observed_lower']
        cases=['all','multiple_directions' if multiple else 'one_direction']
        if post:
            cases.append('subsequent_ready_return')
            if multiple:cases.append('multiple_with_subsequent_ready_return')
        for label in cases:
            data[label].update(n=1,joint=obs and reset,actual=obs,known=known,dead=end<=0,alive=end>0,hp_start=start,hp_four=end,hp_call_exit=call[-1]['owner_hp_after'],alive_call_exit=call[-1]['owner_alive_after'],net_hp=end-start,loss=max(0.,start-end),legal=bool(post),submitted=bool(submitted),reset=reset)
    for g in data.values():
        g['scenes_with_window']=bool(g['n']); g['scenes_with_window_all_watched_survived']=bool(g['n']) and g['dead']==0
    return data,empty

def combine_scenes(group):
    total=combined(group)
    return {'events':total, 'per_window':{k:total[k]/total['n'] if total['n'] else None for k in KEYS},
            'all_watched_survived_given_scene_has_window':total['scenes_with_window_all_watched_survived']/total['scenes_with_window'] if total['scenes_with_window'] else None}

def main(split):
    primary=read(HERE/f'{split}_results.json'); n=primary['scenes']
    samples={}; no_opportunities={}
    for arm in arms():
        samples[arm]={}
        absence=Counter()
        for scene in range(1,n+1):
            samples[arm][scene], empty=data(fetch(split,arm,scene)); absence.update(empty)
        no_opportunities[arm]=absence
        tally=combined(sample['all'] for sample in samples[arm].values()); k,s=arm.split('_')
        by_seed=primary['cards'][k]['seeds'][s]
        assert (tally['n'],tally['joint'],tally['dead'])==(by_seed.get('opps',0),by_seed.get('chain',0),by_seed.get('deaths',0))
    cards={}
    paired={}
    rng=np.random.default_rng(736422); pairs=rng.integers(0,n,size=(20000,n))
    for name in SETTINGS:
        cards[name]={}
        for k in KINDS:
            k_arms=[f'{k}_{s}' for s in actor_seeds(k)]
            cards[name][k]={'pooled':combine_scenes(samples[a][i][name] for a in k_arms for i in range(1,n+1)),
                            'per_seed':{a:combine_scenes(scene[name] for scene in samples[a].values()) for a in k_arms}}
        def ratio(kind,num,den):
            m=np.array([[sum(samples[f'{kind}_{s}'][i][name][key] for s in actor_seeds(kind)) for i in range(1,n+1)] for key in (num,den)],float)
            with np.errstate(invalid='ignore',divide='ignore'):
                result=(m[0].sum()/m[1].sum(), m[0][pairs].sum(1)/m[1][pairs].sum(1))
            return result
        paired[name]={}
        for a,b in (('revised','control'),('revised',primary['selected_manual'])):
            out={}
            pairs_to_test=[(key,'n') for key in KEYS]+[('scenes_with_window_all_watched_survived','scenes_with_window')]
            for num,den in pairs_to_test:
                x,rx=ratio(a,num,den); y,ry=ratio(b,num,den); z=rx-ry; valid=z[np.isfinite(z)]
                out[num]=dict(diff=float(x-y) if np.isfinite(x-y) else None,ci95=np.quantile(valid,[.025,.975]).tolist() if len(valid) else None,valid_draws=len(valid))
            paired[name][f'{a}_minus_{b}']=out
    obj=dict(utc=now(),split=split,scenes=n,no_opportunity=no_opportunities,cards=cards,paired=paired,
            glm_prediction_complete_win=primary['pairs']['revised_minus_control']['win'],
            definition='Per opportunity groups use first strict route only. Multiple is >=2 strict improving legal directions at that time. Invocations with no first eligible route are retained separately. Subsequent return groups require a later bound/legal/ready decision, a post-choice subset. Scene-level survival means none of the tracked bound owners in the selected windows died within four actions (or terminal); reports both count of those scenes and denominator of scenes with such windows. Different routes may induce different support; these conditional comparisons alone do not identify a causal improvement.')
    write(HERE/f'{split}_subgroups.json',obj)

if __name__=='__main__': main(sys.argv[1])
