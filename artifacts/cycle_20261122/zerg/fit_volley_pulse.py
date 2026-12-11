"""Fit the duration of a single intervention with held-out scene groups, then test complete new games."""
from data import *
from sklearn.tree import DecisionTreeRegressor
import numpy as np
import subprocess,time
while True:
 pp=sorted((D/'volleybranches').glob('*/*.json'))
 if len(pp)>=55:break
 time.sleep(12)
data=[read(p) for p in pp];X=np.array([r['features'] for r in data]);S=np.array([r['seed'] for r in data]);hold=S%4==1;summary={}
for seed in [17,43,81]:
 rng=np.random.default_rng(seed);models={};out={}
 for k in (1,4):
    Y=[]
    for r in data:
        u=r['reference'];v=next(o['v'] for o in r['options'] if o['duration']==k);w=0 if 'censored' in (u['out'],v['out']) else int(v['out']=='win')-int(u['out']=='win');Y.append(.8*w+.14*np.clip((v['h8']-u['h8'])/40,-1,1)+.06*np.clip((v['terminal_delta']-u['terminal_delta'])/60,-1,1))
    Y=np.array(Y)
    def fit(mask):
        cl=[]
        for i in range(24):
            ar=np.flatnonzero(mask);ij=rng.choice(ar,len(ar),replace=True);m=DecisionTreeRegressor(random_state=int(rng.integers(99999999)),max_depth=2,min_samples_leaf=max(7,len(ar)//8),max_features=.8).fit(X[ij],Y[ij]);cl.append(m)
        return cl
    pred=np.mean([m.predict(X[hold]) for m in fit(~hold)],axis=0);out[k]=dict(n_hold=int(hold.sum()),mse=float(np.mean((pred-Y[hold])**2)),baseline=float(np.mean((Y[~hold].mean()-Y[hold])**2)))
    models[k]=[]
    for m in fit(np.ones(len(Y),bool)):
        tr=m.tree_;models[k].append([float(tr.value[i].ravel()[0]) if j==-2 else [int(j),float(tr.threshold[i]),int(tr.children_left[i]),int(tr.children_right[i])] for i,j in enumerate(tr.feature)])
 (D/f'volley_router_{seed}.json').write_text(json.dumps(dict(models=models),separators=(',',':')));summary[seed]=out
(D/'volley_pulse_training.json').write_text(json.dumps(dict(seeds=summary,sources={str(p.relative_to(D)):hashlib.sha256(p.read_bytes()).hexdigest() for p in pp}),indent=2))
game=D.parents[2]/'SMAC_skills/sc2_skill_adapter/.venv/bin/python';cmd=dict(workers=4,batches=[['qualify3',['forecast','pulse_cal_17','pulse_cal_43','pulse_cal_81','pulse_one_17','pulse_four_17'],list(range(54))]])
(D/'warm_pulse_validation.json').write_text(json.dumps(cmd));subprocess.run([str(game),'warmpool.py','warm_pulse_validation.json'],cwd=D,check=True)
