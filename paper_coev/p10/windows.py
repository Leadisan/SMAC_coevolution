"""Exploratory post-run description. No new GPT calls, no intervention inference."""
from core import *
import csv
items=[]
for s in SEEDS:
    for name in ['A','B']:
        data=read(Z/'held'/str(s)/(name+'.json'))
        for ep in data['episodes']:
            t=np.array(ep['trace'])
            ally=t[:,0]==5;opponents=np.r_[0,t[:-1,19]]
            even=ally&(opponents==0)
            hit=even&(t[:,2]>=3)
            first=lambda x:int(np.flatnonzero(x)[0])if x.any()else -1
            events=dict(three_ready=hit,three_lead_low=hit&(t[:,16]<=20),
                        three_split=hit&(t[:,4]<=2),three_attacking=even&(t[:,3]>=3),
                        five_four=ally&(opponents==1),joint_before=even&(t[:,13]>0),
                        close_alive=even&(t[:,12]<=6)&(t[:,12]>=0))
            items.append(dict(seed=s,layout=ep['seed'],phase=name,win=ep['win'],**{k:first(x)for k,x in events.items()}))
for k in events:
    x,y=([r for r in items if r['phase']==p]for p in 'AB')
    print(k,[(sum(r[k]>=0 for r in v),sum(r[k]>=0 and not r['win']for r in v))for v in [x,y]],'newly entered on B, losses among new',
       sum(a[k]<0<=b[k] for a,b in zip(x,y)),sum(a[k]<0<=b[k]and not b['win']for a,b in zip(x,y)))
with (Z/'windows.csv').open('w',encoding='utf-8-sig')as f:
    w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
