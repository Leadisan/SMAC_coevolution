"""Fit and evaluate a small per-unit-type selector from whole native-game pairs."""
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
from statistics import mean
import json
import random
from run_solo import HERE, read, write, sha

ARMS = ('press','hold','kite','glm','edge')


def exact_test(gain,loss):
    n=gain+loss
    return min(1.0,2*sum(comb(n,k) for k in range(min(gain,loss)+1))/(2**n)) if n else 1.0


def measurements(game,start):
    rows=game['windows']
    by_time={r['t']:r for r in rows}
    first=by_time[start]
    last=by_time[min(start+3,rows[-1]['t'])]
    hp0, hp1 = first['hp0'],last['hp1']
    dealt=hp0[1]-hp1[1]
    taken=hp0[0]-hp1[0]
    terminal=rows[-1]['hp1']
    own_shots=sum(r['shots'][0] for r in rows if start<=r['t']<start+4)
    foe_shots=sum(r['shots'][1] for r in rows if start<=r['t']<start+4)
    return dict(dealt=dealt,taken=taken,exchange=dealt-taken,margin=terminal[0]-terminal[1],own_shots=own_shots,foe_shots=foe_shots)


def comparison(base,arm,stage):
    assert (base['initial'],base['prefix'],base['memory'])==(arm['initial'],arm['prefix'],arm['memory'])
    pair = dict(seed=base['seed'],mode=arm['mode'],base=base['outcome'],new=arm['outcome'],
        delta=int(arm['outcome']=='win')-int(base['outcome']=='win'),steps=arm['steps']-base['steps'],
        action_changed=bool(arm['changed']),actual=0,trigger=None,probe=None)
    common=next((r for r in base['windows'] if r['obs']),None)
    if common:
        obs=common['obs']
        pair['pair']=obs['pair']
        pair['probe']=common['t']
        pair['actual']=common['actual_living'][1]
        anchor=base['start'] if stage=='dev' else arm['first_change'] or common['t']
        changed=next((r for r in arm['windows'] if r['t']==arm['first_change']),None)
        if changed:
            pair['trigger']=dict(t=changed['t'],actual_enemy=changed['actual_living'][1],**changed['obs'])
        old=measurements(base,anchor);new=measurements(arm,anchor)
        pair['metrics']={k:round(new[k]-old[k],3) for k in old}
        pair['raw']={'baseline':old,'candidate':new}
    return pair


def summary(rows):
    wins=sum(r['delta']>0 for r in rows)
    lost=sum(r['delta']<0 for r in rows)
    measurements=[r['metrics'] for r in rows if r.get('metrics')]
    changed=[r for r in rows if r['action_changed']]
    return dict(n=len(rows),changed=len(changed),baseline_wins=sum(r['base']=='win' for r in rows),
        candidate_wins=sum(r['new']=='win' for r in rows),win_gain=wins,win_loss=lost,net=wins-lost,
        exact_p=exact_test(wins,lost),win_delta_bootstrap95=bootstrap([r['delta'] for r in rows]),
        improve4=sum(v['exchange']>.01 for v in measurements),worsen4=sum(v['exchange']<-.01 for v in measurements),
        exchange4_sum=round(sum(v['exchange'] for v in measurements),2),
        aggregate_delta={k:round(sum(v[k] for v in measurements),2) for k in ('dealt','taken','margin','own_shots','foe_shots')},
        eligible_change_hidden_enemy=sum(r['trigger']['actual_enemy']>1 for r in changed if r['trigger']))


def bootstrap(values):
    if not values:return None
    rng=random.Random(2906)
    means=sorted(sum(rng.choices(values,k=len(values)))/len(values) for _ in range(2000))
    return [round(means[i],4) for i in (49,1949)]


def loadpair(stage,idx,arm):
    folder=HERE/'games'/stage/f'{idx:03}'
    return comparison(read(folder/'baseline/result.json'),read(folder/arm/'result.json'),stage)


def freeze():
    cases=read(HERE/'protocol.json')['dev']
    rows=[loadpair('dev',idx,arm) for idx in range(len(cases)) for arm in ARMS]
    write(HERE/'dev_pairs.json',rows)
    groups=defaultdict(list)
    for r in rows:
        if r.get('pair'):
            groups[(r['pair'],r['mode'])].append(r)
    cells={}
    policy={}
    for pair,arm in groups:
        stats=summary(groups[(pair,arm)])
        cells.setdefault(pair,{})[arm]=stats
    for pair,arms in cells.items():
        supported=[]
        for arm,s in arms.items():
            if s['n']>=3 and (s['net']>0 or (s['net']==0 and s['improve4']>=2 and s['worsen4']==0)):
                supported.append((s['net'],s['improve4']-s['worsen4'],s['exchange4_sum'],-ARMS.index(arm),arm))
        if supported:policy[pair]=max(supported)[-1]
    write(HERE/'frozen.json',dict(policy=policy,by_type=cells,overall={a:summary([r for r in rows if r['mode']==a]) for a in ARMS},
        source_sha={p:sha(HERE/p) for p in ('solo_skill.py','glm_duel.py','fit.py','run_solo.py','protocol.json')},
        scope='Frozen before the first fresh candidate run. All unlisted type matchups return original orders.'))
    print(policy,flush=True)


def confirm():
    n=read(HERE/'protocol.json')['fresh_n']
    rows=[loadpair('fresh',idx,'frozen') for idx in range(n)]
    write(HERE/'fresh_pairs.json',rows)
    info=summary(rows)
    changed=[r for r in rows if r['trigger']]
    cells={}
    for r in changed:
        cells.setdefault(r['trigger']['pair'],[]).append(r)
    frozen=read(HERE/'frozen.json')
    eligible=bool(frozen['policy']) and info['net']>=0 and (info['net']>0 or (info['improve4']>=2 and info['worsen4']==0))
    replicated={}
    for pair,subrows in cells.items():
        sub=summary(subrows)
        if eligible and sub['net']>=0 and (sub['net']>0 or (sub['improve4']>=2 and sub['worsen4']==0)):
            replicated[pair]=frozen['policy'][pair]
    # A subset chosen on confirmation cannot be promoted by the same data.
    accept=eligible and replicated==frozen['policy']
    write(HERE/'selected.json',dict(accepted=frozen['policy'] if accept else {},tested=frozen['policy'],
        whole_game=info,changed_by_trigger_type={k:summary(v) for k,v in cells.items()},replicated_cells=replicated,
        selection='Only admit the unchanged fitted program if fresh cohort reproduces the predeclared local or game gate overall and per type. Else retain incumbent; any narrower subset is a future candidate.'))
    print(info,replicated,accept,flush=True)


if __name__=='__main__':
    import sys
    {'freeze':freeze,'confirm':confirm}[sys.argv[1]]()
