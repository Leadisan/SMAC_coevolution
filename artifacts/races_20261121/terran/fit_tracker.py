"""Conditional softmax, grouped by whole episode. Only replay supervision consumes hidden orders."""
from track_features import PublicTracker
from summary import *
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
def samples(f):
    t=PublicTracker();s=readlog=__import__('json').load(open(f));r=gettrace('D1','mark',int(f.stem));groups=[]
    for row,label in zip(r,s):
        features=t.observe(row['allies'],row['enemies'])
        for e,units in features.items():
            y=label['targets'].get(e);names=list(units)
            if len(names)>1 and y in names:groups.append((np.asarray([units[n] for n in names]),names.index(y)))
    return groups
def fit(groups):
    m=len(groups);L=len(groups[0][0][0]);X=np.zeros((m,5,L));mask=np.zeros((m,5),bool);y=[]
    for i,(v,target) in enumerate(groups):X[i,:len(v)]=v;mask[i,:len(v)]=1;y.append(target)
    y=np.asarray(y);ix=np.arange(m)
    def fun(w):
        v=np.einsum('nkl,l->nk',X,w);v[~mask]=-1e8
        den=logsumexp(v,axis=1);loss=np.mean(den-v[ix,y])+.001*sum(w*w)
        probs=np.exp(v-den[:,None]);probs[ix,y]-=1.
        return loss,np.einsum('nk,nkl->l',probs,X)/m+.002*w
    return minimize(fun,np.zeros(L),jac=True,method='L-BFGS-B').x
def metric(w,g):
 return sum(int(np.argmax(x@w))==y for x,y in g)/len(g)
if __name__=='__main__':
    fs=sorted((P/'offline/D1/mark').glob('*.json'));assert len(fs)==32
    g=[samples(f) for f in fs];scores=[]
    for fold in range(4):
        train=[v for i,b in enumerate(g) if i%4!=fold for v in b];test=[v for i,b in enumerate(g) if i%4==fold for v in b];w=fit(train);scores.append(metric(w,test))
    z=sum(g,[]);w=fit(z);d=dict(records=len(z),grouped_fold_accuracy=scores,train=metric(w,z),weights=w.tolist(),source='32 public trajectory games D1/mark; offline enemy target only as training label')
    (P/'tracker_model.json').write_text(json.dumps(d,indent=2));print(d['records'],scores)
