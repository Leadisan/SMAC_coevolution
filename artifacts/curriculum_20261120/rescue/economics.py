"""Fit one interpretable calling condition on matched one-step interventions."""
from collections import Counter
from itertools import product
import gzip
import json
from pathlib import Path
import statistics as st
HERE=Path(__file__).resolve().parent
FULL={73:150,74:160,4:350}

def read(p):return json.loads(p.read_text())

def features(raw,helper,bind):
    return dict(owner_fraction=(raw[2]+raw[3])/FULL[raw[0]],owner_cd=raw[4],
                sources=bind['exposure_now'],remaining=bind['exposure_projected'],
                drop=bind['exposure_now']-bind['exposure_projected'],
                owner_ranged=int(raw[0]!=73),helper_ranged=int(helper[0]!=73))

def data(split):
    rows=[]
    paths=sorted((HERE/'evidence'/split/'rotate').glob('*.json'))
    assert len(paths)==32
    for f in paths:
        d=read(f)
        if 'metrics' not in d:continue
        h=HERE/'games'/split/'rotate'/f.stem
        p=h/str(read(h/'completion.json')['attempt'])
        with gzip.open(p/'trace.jsonl.gz','rt') as stream:frame=next(json.loads(v) for i,v in enumerate(stream,1) if i==d['step'])
        bind=d['bind']; u=frame['allies'][bind['owner']];h=frame['allies'][bind['helpers'][0]]
        a,e=d['metrics']['ally'],d['metrics']['enemy']
        def diff(x,key):return x['candidate'].get(key,0)-x['base'].get(key,0)
        gain=diff(e,'short_damage')-diff(a,'short_damage')
        # First-interval owner fires observed from its own replay; nominal main-target
        # volley gives a conservative size in shield/HP units, never used as exact damage.
        lost=max(0,-diff(a,'owner_shots_first_tick'))
        nominal={73:16,74:18,4:30}[u[0]]
        later=a['candidate'].get('later_owner_shots',0)
        kept_outcome=d['base']!='win' or d['candidate']=='win'
        label=(gain>0 and gain>=.5*lost*nominal and later>=1
               and diff(a,'later_owner_shots')>=0 and kept_outcome)
        rows.append(dict(seed=d['seed'],features=features(u,h,bind),label=bool(label),gain=gain,
            later_diff=diff(a,'later_owner_shots'),win=int(d['candidate']=='win')-int(d['base']=='win')))
    return rows

def pick(rows,rule):
    f,op,t=rule
    return [r for r in rows if (r['features'][f]>=t if op=='ge' else r['features'][f]<=t)]
def card(rows):
    return dict(n=len(rows),positives=sum(r['label'] for r in rows),net_exchange=round(sum(r['gain'] for r in rows),2),
                net_wins=sum(r['win'] for r in rows),later_shots=sum(r['later_diff'] for r in rows))

def passes(a):
    return a['n']>=6 and a['positives']>=3 and a['positives']*2>a['n'] and a['net_exchange']>0 and a['net_wins']>=0 and a['later_shots']>=0

if __name__=='__main__':
    all_rows={d:data(d) for d in ('D1','D2')}
    grid={'owner_fraction':[.15,.25,.33], 'owner_cd':[4,8,14], 'sources':[2,3,4], 'remaining':[1,2,3], 'drop':[1,2], 'owner_ranged':[.5], 'helper_ranged':[.5]}
    rules=[(f,op,t) for f,ts in grid.items() for t,op in product(ts,['ge','le'])]
    folds={}
    for train,test in [('D1','D2'),('D2','D1')]:
        options=[(rule,card(pick(all_rows[train],rule))) for rule in rules]
        eligible=[(r,a) for r,a in options if passes(a)]
        selected=max(eligible,key=lambda x:(x[1]['net_wins'],x[1]['net_exchange'],x[1]['positives']),default=(None,None))
        r,a=selected;b=card(pick(all_rows[test],r)) if r else None
        folds[train]=dict(train=train,test=test,eligible=len(eligible),rule=r,training=a,replication=b,passed=bool(b and passes(b)))
    out=dict(splits={s:card(z) for s,z in all_rows.items()},folds=folds,
             approved_for_independent_test=all(v['passed'] for v in folds.values()),features='Only public predecision observations at deployment; both-side future exchange, owner fires and hidden target switches are training labels or audit only.',
             label='Positive four-decision net exchange by more than half a foregone first-interval nominal volley if any, at least one subsequent owner shot, no owner later-shot decrement and no lost whole-game win.',
             gate='At least 6 changed games, 3 and majority economic positives, positive net exchange, nonnegative whole wins and later shots, in both cross-development folds.')
    (HERE/'economic_fit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out['splits']),folds)
