from analyze import *
sys.path.insert(0,str(HERE.parents[2]/'SMAC_skills/skills'))
from timing import EventHistory
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
features=[];y=[];groups=[];n=0
for p in (HERE/'games/dev').glob('*/*/observer.json'):
    r=read(p);g=read(p.parent/'result.json');tr=json.load(gzip.open(p.parent/'trace.gz','rt'));h=EventHistory();n+=1
    for t,al,en,_,_ in tr:
        for e,v in en.items():
            if v[0]==9:continue
            times=[f[0] for f in r['sides']['2']['fires'] if f[1]==e and f[0]<=2+t*8]
            cd=max(0,(14 if v[0]==107 else 12)-((2+t*8)-max(times))) if times else 0
            features.append(h.vector(t,e,al,en));y.append(cd);groups.append(g['seed'])
        h.advance(t,al,en)
X=np.asarray(features);Y=np.asarray(y);idx=np.asarray(groups);hold=idx%4==1
def model():return ExtraTreesRegressor(n_estimators=24,max_depth=8,min_samples_leaf=12,max_features=.9,random_state=398,n_jobs=2)
m=model().fit(X[~hold],Y[~hold]);yh=m.predict(X[hold]);err=float(np.abs(Y[hold]-yh).mean());flat=float(np.abs(Y[hold]-Y[~hold].mean()).mean());m=model().fit(X,Y)
def exp(t):
 s=t.tree_;return [s.feature.tolist(),np.round(s.threshold,6).tolist(),s.children_left.tolist(),s.children_right.tolist(),np.round(s.value.ravel(),6).tolist()]
d=dict(trees=[exp(t) for t in m.estimators_],replays=n,rows=len(Y),holdout_replay_seeds=len(set(idx[hold])),MAE_estimated_cd_loops=err,constant_mean_MAE=flat)
p=HERE/'clock_model.json';assert not p.exists();p.write_text(json.dumps(d,separators=(',',':')));print({k:v for k,v in d.items() if k!='trees'})
