"""Exhaustive expectation over 64/64 pilot opening splits for a mechanical win-count comparator only."""
from math import comb
import json
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def tally(a,b):
    return dict(wins=sum(a),ref=sum(b),saved=sum(i>j for i,j in zip(a,b,strict=True)),lost=sum(i<j for i,j in zip(a,b,strict=True)),net=sum(a)-sum(b))
def split(a,b):
    d=tally(a,b)
    # Count every equally likely first half by the number of a-only and b-only victories it contains.
    n=len(a);m=n//2;u=d['saved'];v=d['lost'];w=n-u-v
    extra=total=0
    for i in range(u+1):
        for j in range(v+1):
            if not 0<=m-i-j<=w:continue
            weight=comb(u,i)*comb(v,j)*comb(w,m-i-j)
            total+=weight
            # Tie selects a (the planner's first candidate). If b selected, use b as baseline.
            if i>=j:extra+=weight*((u-i)-(v-j))
    assert total==comb(n,m)
    return sum(b)+2*extra/total
p=read(HERE/'compare_access.json')
pilots=read(HERE/'pilot_read.json')
q=p['cases']
assert len(q)==4096
cases={}
for z in q:
    a=cases.setdefault((z['arm'],z['s'],z['k']),[])
    assert z['i']==len(a)
    a.append(z['won'])
results={'seeds':{}}
for s in pilots['ready']:
    r={}
    for arm in 'BD':
        row,=[z for z in pilots['rows'+arm] if z['chosen'] and z['s']==s]
        a,b=[cases[arm,s,k] for k in 'ab']
        v=cases[arm,s,row['k']]
        assert len(v)==128 and sum(v)==row['wins']
        r[arm]=dict(a=sum(a),b=sum(b),model=sum(v),first=row['k']=='a',best=max(sum(a),sum(b)),crossfit=split(a,b),choice=row['k'])
    r['D_B']=tally(cases['D',s,r['D']['choice']],cases['B',s,r['B']['choice']])
    results['seeds'][s]=r
for arm in ['B','D','D_B']:
    totals=Counter()
    for r in results['seeds'].values():totals.update({k:v for k,v in r[arm].items() if k!='choice'})
    results[arm]=dict(totals)
    print(arm,totals)
(HERE/'selection.json').write_text(json.dumps(results,indent=2))
