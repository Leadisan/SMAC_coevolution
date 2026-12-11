from analyze import *
sys.path.insert(0,str(HERE.parents[2]/'SMAC_skills/skills'))
from arrival import Fog
from sklearn.ensemble import ExtraTreesRegressor
import numpy as np
import hashlib
X=[];Y=[];S=[];seen=set();paths=list((HERE/'games/dev').glob('*/*/result.json'))+list((HERE/'games/refine').glob('*/*/result.json'))
for p in sorted(paths):
    seed=read(p)['seed'];tr=json.load(gzip.open(p.parent/'trace.gz','rt'));h=Fog()
    for i,(t,al,en,actions,_) in enumerate(tr):
        f=h.stats(t,al,en);h.after(en)
        if f is None or len(en)>2 or len(al)<3 or i+3>=len(tr):continue
        contacts=set.union(*[set(a[2]) for a in tr[i+1:i+4]])-set(en)
        y=int(len(contacts)>=2)
        key=(seed,tuple(round(z,2) for z in f),y)
        if key in seen:continue
        seen.add(key);X.append(f);Y.append(y);S.append(seed)
X=np.asarray(X);Y=np.asarray(Y);S=np.asarray(S);test=S%5==0
def est():return ExtraTreesRegressor(n_estimators=40,max_depth=9,min_samples_leaf=15,random_state=1942,n_jobs=2)
m=est().fit(X[~test],Y[~test]);v=m.predict(X[test]);y=Y[test];th=v>=.6
eval=dict(holdout_seeds=len(set(S[test])),holdout_rows=int(test.sum()),events=int(y.sum()),base_rate=y.mean(),predicted_hi=int(sum(th)),precision_hi=y[th].mean() if any(th) else 0,brier=float(np.mean((v-y)**2)),baseline_brier=np.mean((y-Y[~test].mean())**2))
m=est().fit(X,Y)
def exp(t):
 s=t.tree_;return [s.feature.tolist(),np.round(s.threshold,6).tolist(),s.children_left.tolist(),s.children_right.tolist(),np.round(s.value.ravel(),6).tolist()]
p=HERE/'arrival_model.json';assert not p.exists();out=dict(trees=[exp(t) for t in m.estimators_],development_games=len(paths),distinct_train_rows=len(Y),eval=eval)
p.write_text(json.dumps(out,separators=(',',':')));print(len(Y),eval)
