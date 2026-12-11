from pathlib import Path
import json,gzip,sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from hazard import row,predict
HERE=Path(__file__).resolve().parent;H=HERE.parents[1];ROOT=H.parents[1]
def read(p):return json.loads(p.read_text())
def rows(path,s,split,anchor):
    with gzip.open(path.with_name('trace.jsonl.gz'),'rt') as fd:t=list(map(json.loads,fd))
    result=[];event=None
    for j in range(len(t)-2):
        f=t[j]
        for a in f['allies']:
            x=row(f,t[max(0,j-3):j],a)
            if x is None:continue
            dead=int(a not in t[j+2]['allies']);result.append((x,dead,s,split))
            if anchor and j==anchor['step']-1 and a==anchor['vulnerable']:event=(x,dead,s)
    return result,event
def fit(records):
    X=np.array([r[0] for r in records]);Y=np.array([r[1] for r in records]);S=np.array([r[2] for r in records])
    ids,counts=np.unique(S,return_counts=True);counts=dict(zip(ids,counts));w=np.array([1/counts[k]**.5 for k in S])
    mu=np.average(X,axis=0,weights=w);sig=np.maximum(.1,np.sqrt(np.average((X-mu)**2,axis=0,weights=w)));Z=np.column_stack(((X-mu)/sig,np.ones(len(X))))
    def obj(v):
        score=Z@v;reg=4.;return np.sum((np.logaddexp(0.,score)-Y*score)*w)+reg*np.sum(v[:-1]**2)/2,Z.T@((expit(score)-Y)*w)+np.r_[reg*v[:-1],0.]
    beta=minimize(obj,np.zeros(Z.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':120}).x
    return dict(mean=mu.tolist(),scale=sig.tolist(),beta=beta[:-1].tolist(),bias=float(beta[-1]))
def evaluate(items):
    preds=np.array([r[0] for r in items]);y=np.array([r[1] for r in items]);n0=int((1-y).sum());n1=int(y.sum())
    auc=float((rankdata(preds)[y==1].sum()-n1*(n1+1)/2)/(n0*n1)) if n0 and n1 else None
    ret=dict(n=len(items),deaths=n1,auc=auc,brier=float(np.mean((preds-y)**2)),bins={})
    for lo,hi in [(0,.25),(.25,.5),(.5,.75),(.75,1.01)]:
        take=(preds>=lo)&(preds<hi);ret['bins'][str(lo)]=[int(take.sum()),int(y[take].sum())]
    return ret
def main():
    old=read(H/'experience/all_openings.json');base=read(HERE/'all_development.json');anchors={r['seed']:r['anchor'] for r in read(HERE/'train_spec.json')}
    dev=[];external=[];events=[]
    for r in old:
        if r['role']=='development' and r['seed']!=271200033:
            a,_=rows(ROOT/r['path'],r['seed'],r['split'],None);dev.extend(a)
    for r in base:
        a,b=rows(ROOT/r['path'],r['seed'],r['split'],anchors.get(r['seed']));external.extend(a)
        if b is not None:events.append(b)
    model=fit(dev);cv=[]
    for src in sorted({r[3] for r in dev}):
        m=fit([r for r in dev if r[3]!=src]);cv.extend((predict(m,r[0]),r[1]) for r in dev if r[3]==src)
    metrics={'development_group_holdout':evaluate(cv),'independent_stronger_library':evaluate([(predict(model,r[0]),r[1]) for r in external]),'first_replacement_window':evaluate([(predict(model,r[0]),r[1]) for r in events])}
    (HERE/'hazard_weights.json').write_text(json.dumps(model,indent=1));(HERE/'hazard_validation.json').write_text(json.dumps(metrics,indent=1))
    (HERE/'initial_hazard.json').write_text(json.dumps({i:round(predict(model,x),3) for x,d,i in events},indent=1))
    print(metrics)
if __name__=='__main__':main()
