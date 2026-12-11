from analyze import *
from collections import defaultdict
sys.path.insert(0,str(HERE.parents[2]/'SMAC_skills/skills'))
from aggro import Tracker
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
features=[];labels=[];seeds=[];groups=[]
for f in sorted((HERE/'games/dev').glob('*/*/observer.json')):
 s=read(f)['sides']['2']['orders'];tr=json.load(gzip.open(f.parent/'trace.gz','rt'));tracker=Tracker();seed=read(f.parent/'result.json')['seed']
 for (i,al,en,_,_),truth in zip(tr,s):
    for u in al.values():u.append({105:35,107:90,9:30}[u[0]])
    for e in en:
        if e not in truth or truth[e] not in al:continue
        for a in al:
            features.append(tracker.vector(e,i,a,al,en));labels.append(truth[e]==a);seeds.append(seed);groups.append((seed,f.parent.parent.name,i,e))
    tracker.after(al,en)
X=np.array(features);Y=np.array(labels,dtype=float);seeds=np.array(seeds)
# The prior probability is kept fixed for training and prediction to avoid teacher forcing.
X[:,15]=.2
train=seeds%3!=0
def fit(x,y):
 model=ExtraTreesRegressor(n_estimators=18,max_depth=8,min_samples_leaf=14,random_state=391,n_jobs=2).fit(x,y)
 return model
m=fit(X[train],Y[train]);pred=m.predict(X[~train]);val=defaultdict(list)
for g,y,p in zip((x for x,z in zip(groups,train) if not z),Y[~train],pred):val[g].append((p,int(y)))
acc=sum(max(v)[1] for v in val.values())/len(val);m=fit(X,Y)
out={'source':'Public Zerg trajectory features; player-2 exact command target used only as training label. Native dev replay groups held by scene seed modulo 3 for validation.','rows':len(Y),'dev_seeds':len(set(seeds)),'validation_groups':len(val),'target_accuracy':acc,'trees':[]}
for est in m.estimators_:
 t=est.tree_;out['trees'].append([t.feature.tolist(),np.round(t.threshold,6).tolist(),t.children_left.tolist(),t.children_right.tolist(),np.round(t.value.ravel(),6).tolist()])
(HERE/'aggro_model.json').write_text(json.dumps(out,separators=(',',':')));print(len(Y),len(val),acc)
