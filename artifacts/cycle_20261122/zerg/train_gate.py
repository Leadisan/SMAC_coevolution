from data import *
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from collections import defaultdict
import sys
tag=sys.argv[1] if len(sys.argv)>1 else ''
by=defaultdict(list);flips=Counter();sizes=Counter();methods=Counter();seeds=set()
for p in sorted((D/'macrobranches/train').glob('*/*.json')):
 d=read(p);seed=d['seed'];seeds.add(seed);sizes[d['alive']]+=1;methods[d['source']]+=1;r=d['reference'];feat=d['features']
 for v in d['options']:
    o=v['val'];n=v['mode'];w=0 if 'censored' in (o['out'],r['out']) else int(o['out']=='win')-int(r['out']=='win');y=.74*w+.18*np.clip((o['h8']-r['h8'])/40,-1,1)+.08*np.clip((o['terminal_delta']-r['terminal_delta'])/80,-1,1);flips[n,w]+=1;by[n].append([feat,float(y),seed,w])
assert len(seeds)>=12,(len(seeds),'await breadth of paired dev observations')
res=dict(prefix_sizes=sizes,acquisition=methods,scenarios=len(seeds),interventions={n:len(v) for n,v in by.items()},terminal_delta_by_option={n:{str(w):flips[n,w] for w in [-1,0,1]} for n in by},seeds=[])
for seed in (17,43,81):
 d={};rng=np.random.default_rng(seed);stats={}
 for mode,rows in by.items():
    X,Y,ss,_=zip(*rows);X=np.array(X);Y=np.array(Y);ss=np.array(ss);groups=np.unique(ss)
    if len(groups)<8:continue
    def fit(mask):
        ids=np.unique(ss[mask]);ens=[]
        for k in range(28):
            inside=rng.choice(ids,size=max(7,int(len(ids)*.82)),replace=True);ix=np.concatenate([np.flatnonzero(ss==g) for g in inside])
            tree=DecisionTreeRegressor(max_depth=3,min_samples_leaf=max(5,len(ix)//12),max_features=.82,random_state=int(rng.integers(99999999)));tree.fit(X[ix],Y[ix]);ens.append(tree)
        return ens
    hold=ss%5==2
    if len(np.unique(ss[~hold]))>=8 and hold.any():
        vals=np.mean([m.predict(X[hold]) for m in fit(~hold)],axis=0);stats[mode]=dict(test_nodes=int(hold.sum()),mse=float(np.mean((vals-Y[hold])**2)),constant=float(np.mean((Y[hold]-np.mean(Y[~hold]))**2)))
    d[mode]=[]
    for model in fit(np.ones(len(ss),bool)):
        tr=model.tree_;a=[]
        for j,k in enumerate(tr.feature):
            if k==-2:a.append(float(tr.value[j].ravel()[0]))
            else:a.append([int(k),float(tr.threshold[j]),int(tr.children_left[j]),int(tr.children_right[j])])
        d[mode].append(a)
 if not d:raise RuntimeError('Insufficient distinct openings to fit any option')
 (D/f'macro_route_{seed}{tag}.json').write_text(json.dumps(dict(rules=d,training_seed=seed),separators=(',',':')));res['seeds'].append(dict(seed=seed,held_out=stats))
(D/f'macro_learning{tag}.json').write_text(json.dumps(res,indent=2));print(res)
