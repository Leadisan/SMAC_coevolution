"""Portable NumPy replication of the two predeclared contrast families."""
from pathlib import Path
import csv,json
import numpy as np
root=Path(__file__).resolve().parent
def readrows(k):
    with (root/k).open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
a=readrows('episodes.csv');assert len(a)==18720
d=np.load(root/'paired.npz');ref=json.loads((root/'outcomes.json').read_text())
state={};seen=set()
for v in a:
    i,j=int(v['s'])-31101,int(v['layout'])-18300000
    k=v['arm']
    assert (k,i,j)not in seen and 0<=i<18 and 0<=j<80;seen.add((k,i,j))
    assert state.setdefault(j,v['hash'])==v['hash']
    assert int(v['win'])==d[k][i,j] and int(int(v['G'])>=0)==d['G_'+k][i,j]
assert len(set(state.values()))==80
assert sum(int(r['ticks'])for r in a)==ref['costs']['blind_steps']
assert sum(int(r['trained'])for r in readrows('train.csv'))==884736
dy={'growth':d['B']-d['A'],'latest':d['BB']-d['BA'],'additional':d['BB']-d['B0'],
'match':(d['BB']-d['BA'])-(d['AB']-d['AA']),
'bank_interaction':(d['BB']-d['only_old'])-(d['only_new']-d['neither']),
'growth_reach':d['G_B']-d['G_A'],'predecessor_reach':d['G_only_old']-d['G_minusPD'],
'pair_interaction':(d['BB']-d['only_old'])-(d['minusP']-d['minusPD'])}
t=np.stack(list(dy.values())).astype(float)
rng=np.random.default_rng(101806)
def draw(n,b):
    ix=np.hstack([rng.choice(np.arange(i,n,b),size=(200,n//b))for i in range(b)])
    return np.bincount((ix+n*np.arange(200)[:,None]).ravel(),minlength=n*200).reshape(200,n)
boots=[]
for _ in range(100):
    u=draw(18,3);v=draw(80,4)
    boots.append(np.einsum('ij,kjl,il->ki',u,t,v,optimize=True))
z=np.concatenate(boots,1)
for i,(k,v)in enumerate(dy.items()):
    n=5 if i<5 else 3
    b=np.percentile(z[i],[2.5/n,100-2.5/n])*100/v.size
    r=next(g for g in ref['effects']if g['key']==k)
    assert abs(r['point']-100*v.mean())<1e-6 and np.allclose(b,r['adjusted'],atol=1e-6,rtol=0)
    print(k,round(v.mean()*100,3),b.round(3))
cases=readrows('recipient.csv')
q=[v for v in cases if int(v['strict_chain'])]
assert len(q)==21 and all(json.loads(v['P_agents'])==json.loads(v['D_agents'])==[int(v['lead'])]for v in q)
assert sum(v['BB']>v['old']for v in q)==2 and sum(v['BB']<v['old']for v in q)==4
for j in [11,23]:
    assert d['BB'][2,j]==int(j==23) and d['only_old'][2,j]==int(j==11)
    assert not d['minusP'][2,j] and not d['minusPD'][2,j]
print('Checks passed')
