from data import *
from collections import defaultdict
from sklearn.tree import DecisionTreeRegressor
import numpy as np,sys
allr=[];fresh_sources={}
for f in sorted((D/'lockbranches/train').glob('*/*.json')):
 d=read(f);suffix=Path(f.parent.name)/f.name;m=D/'macrobranches/train'/suffix;raw=read(m)
 if raw['source']!='fresh_seeded_CreateGame':
    m=D/'repaired/macrobranches/train'/suffix
    if not m.exists():continue
    raw=read(m)
 four=next(o for o in raw['options'] if o['mode']=='release')['val']
 for o in d['options']:
    if o['duration']==4:o['v']=four
 allr.append(d);fresh_sources[str(f.relative_to(D))]=[str(m.relative_to(D)),hashlib.sha256(m.read_bytes()).hexdigest(),hashlib.sha256(f.read_bytes()).hexdigest()]
groups=set(d['idx'] for d in allr)
assert len(groups)>=16,(len(groups),len(allr))
X=np.array([d['features'] for d in allr]);ss=np.array([d['idx'] for d in allr]);YY=[];reserve=Counter()
for d in allr:
 r=d['reference'];ys={}
 for o in d['options']:
    v=o['v'];k=o['duration'];w=0 if 'censored' in (v['out'],r['out']) else int(v['out']=='win')-int(r['out']=='win');ys[k]=.80*w+.15*np.clip((v['h8']-r['h8'])/40,-1,1)+.05*np.clip((v['terminal_delta']-r['terminal_delta'])/80,-1,1);reserve[k,w]+=1
 YY.append(ys)
report=dict(audited_sources=fresh_sources,states=len(allr),openings=len(groups),outcome_flips={str(k):{str(i):reserve[k,i] for i in (-1,0,1)} for k in (1,3,4)},leave_group_out={},seeds=[])
for seed in (17,43,81):
 rng=np.random.default_rng(seed);models={};vr={}
 for dur in (1,3,4):
    y=np.array([r[dur] for r in YY]);hold=ss%5==3
    def fit(mask):
        uniq=np.unique(ss[mask]);models=[]
        for rep in range(36):
            ids=rng.choice(uniq,len(uniq),replace=True);sample=np.concatenate([np.flatnonzero(ss==i) for i in ids]);m=DecisionTreeRegressor(max_depth=2,min_samples_leaf=max(6,len(sample)//6),max_features=.8,random_state=int(rng.integers(1000000)));m.fit(X[sample],y[sample]);models.append(m)
        return models
    if sum(hold):
        est=np.mean([m.predict(X[hold]) for m in fit(~hold)],axis=0);vr[dur]=dict(n=int(hold.sum()),mse=float(np.mean((est-y[hold])**2)),constant=float(np.mean((y[hold]-y[~hold].mean())**2)),estimated_positive_realized=float(np.mean(y[hold][est>.025])) if np.any(est>.025) else None)
    models[dur]=[]
    for m in fit(np.ones(len(ss),bool)):
        z=m.tree_;model=[float(z.value[i].ravel()[0]) if k==-2 else [int(k),float(z.threshold[i]),int(z.children_left[i]),int(z.children_right[i])] for i,k in enumerate(z.feature)];models[dur].append(model)
 (D/f'lock_model_{seed}.json').write_text(json.dumps(dict(seed=seed,models=models),separators=(',',':')));report['leave_group_out'][seed]=vr
(D/'lock_training.json').write_text(json.dumps(report,indent=2));print(report)
