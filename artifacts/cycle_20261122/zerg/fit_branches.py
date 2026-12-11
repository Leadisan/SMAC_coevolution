from data import *
import sys
sys.path.insert(0,str(O));sys.path.insert(0,str(D.parents[2]/'SMAC_skills/skills'))
from fitted import features
from sklearn.ensemble import ExtraTreesRegressor
import numpy as np
from collections import Counter
X=[];Y=[];S=[];tags=[];modes=Counter();groups=Counter();ad=Counter();paths=sorted((D/'branches/train').glob('*/*.json'))
clean='clean' in sys.argv[1:];used={}
for p in paths:
    row=read(p);ref=row['reference'];mode=row.get('acquired')
    if mode not in (('fresh_native',) if clean else ('fresh_native','verified_quickload')):continue
    used[str(p.relative_to(D))]=hashlib.sha256(p.read_bytes()).hexdigest()
    modes[mode]+=1;groups[row['n_alive']]+=1
    for o in row['options']:
        v=o['v'];q=o['option']
        w=0 if 'censored' in (v['out'],ref['out']) else int(v['out']=='win')-int(ref['out']=='win')
        clip=lambda x:float(np.clip(x,-1,1))
        z=.63*w+.20*clip((v['h8']-ref['h8'])/32)+.17*clip((v['terminal_delta']-ref['terminal_delta'])/72)
        X.append(features(o['f'],q,row['n_alive']));Y.append(z);S.append(row['idx']);tags.append(q);ad[w]+=1
X=np.asarray(X);Y=np.asarray(Y);S=np.asarray(S);hold=S%5==2
assert len(set(S))>=12 and len(X)>100,(len(set(S)),len(X))
summary=dict(prefixes=sum(modes.values()),acquisition=modes,counts_by_alive=groups,actions=len(Y),terminal_flips=ad,scenarios=len(set(S)),tags=Counter(tags),seeds=[])
for seed in (17,43,81):
    def fit(mask):
        return ExtraTreesRegressor(n_estimators=40,max_depth=7,min_samples_leaf=max(4,int(len(set(S))*.06)),max_features=.78,random_state=seed,n_jobs=2).fit(X[mask],Y[mask])
    valid=fit(~hold).predict(X[hold]);summary['seeds'].append(dict(seed=seed,holdout_n=int(hold.sum()),holdout_scenes=len(set(S[hold])),brier=float(np.mean((valid-Y[hold])**2)),constant=float(np.mean((Y[hold]-Y[~hold].mean())**2)),estimated_positive_observed_mean=float(Y[hold][valid>.05].mean()) if np.any(valid>.05) else None))
    mdl=fit(np.ones(len(Y),bool));trees=[]
    for est in mdl.estimators_:
        t=est.tree_;trees.append([t.feature.tolist(),t.threshold.tolist(),t.children_left.tolist(),t.children_right.tolist(),t.value.ravel().tolist()])
    title='clean_model' if clean else 'branch_model';p=D/f'{title}_{seed}.json';p.write_text(json.dumps(dict(trees=trees,support=Counter(tags),version=sum(modes.values())),separators=(',',':')))
summary['sources']=used;summary['quickload_used']=not clean;summary['mode']='freshly re-created native engine matches exact reference prefix and suffix' if clean else 'mixed initial exploratory data';(D/('clean_training.json' if clean else 'branch_training.json')).write_text(json.dumps(summary,indent=2));print(summary)
