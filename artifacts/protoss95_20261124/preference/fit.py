"""Paired preferences grouped by opening. Input is development-only, including adverse outcomes."""
import gzip,json,hashlib,sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from features import features
HERE=Path(__file__).resolve().parent
H=HERE.parent; ROOT=H.parents[1]
BASE='giant_cover_switch'
def read(p):return json.loads(p.read_text())
@lru_cache(80)
def trace(p):
    with gzip.open(p.with_name('trace.jsonl.gz'),'rt') as fd:return [json.loads(l) for l in fd]
def pairs():
    arr=read(H/'experience/all_openings.json')
    inc={r['seed']:ROOT/r['path'] for r in arr if r['role']=='development'}
    for s,r in read(H/'experience/development_pairs.json').items():
        for a in r['alternatives']:
            if a['difference'] and int(s) in inc:yield int(s),inc[int(s)],ROOT/a['path']
    for stage in sorted((H/'trials/games').glob('train*')):
        for old in sorted((stage/BASE).glob('*/complete.json')):
            b=old.parent / str(read(old)['attempt'])/'result.json'
            se=read(b)['episode']['sc2_seed']
            for mark in stage.glob('*/'+old.parent.name+'/complete.json'):
                if mark.parent.parent.name!=BASE:
                    yield se,b,mark.parent/str(read(mark)['attempt'])/'result.json'
def build():
    groups=defaultdict(list); scanned=0; audits=defaultdict(int)
    for seed,old,new in pairs():
        if not new.with_name('trace.jsonl.gz').is_file():continue
        b,n=trace(old),trace(new);bo=read(old)['episode'];no=read(new)['episode']
        if bo['sc2_seed']!=no['sc2_seed'] or bo['scenario_sha256']!=no['scenario_sha256']: raise ValueError((old,new))
        scanned+=1
        for i,(f,g) in enumerate(zip(b,n)):
            if f['actions']==g['actions']:continue
            if any(f[k]!=g[k] for k in ('allies','visible_enemies','masks','p0')):audits['different_state']+=1;break
            a0=tuple(f['actions']);a1=tuple(g['actions']);key=(seed,i,f['before'],a0,a1)
            y=int(no['outcome']=='win')-int(bo['outcome']=='win')
            if key not in groups:
                x=np.array(features(f,a1))-np.array(features(f,a0));groups[key]=[x,[]]
            groups[key][1].append(y)
            break
    X=[];Y=[];S=[]
    for (seed,*_), (x,ys) in groups.items():
        if np.linalg.norm(x)<1.e-7:continue
        X.append(x);S.append(seed);Y.append(sum(ys)/len(ys))
    np.savez_compressed(HERE/'training.npz',X=X,Y=Y,S=S)
    return dict(paired_trajectories=scanned,unique_forks=len(groups),usable=len(S),different_openings=len(set(S)),
                helpful=sum(y>0 for y in Y),harmful=sum(y<0 for y in Y),neutral=sum(y==0 for y in Y),audits=dict(audits))
def estimate(x,y,seeds,reg):
    # Equalize influence from openings with many successful or harmful alternatives.
    count=dict(zip(*np.unique(seeds,return_counts=True)))
    w=np.array([1/count[i]**.5 for i in seeds])
    scale=np.maximum(.35,np.sqrt(np.average(x*x,weights=w,axis=0)))
    z=x/scale
    # Learn a centered advantage with neutral comparisons targeting zero.
    w *= .35+.65*np.abs(y)
    def objective(beta):
        error=z@beta-y
        return .5*(np.dot(w,error**2)+reg*(beta@beta)),z.T@(w*error)+reg*beta
    opt=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':120})
    return opt.x/scale
def fit(summary):
    ds=np.load(HERE/'training.npz');x,y,s=[ds[k] for k in ('X','Y','S')]
    folds=np.array([int(hashlib.sha256(str(n).encode()).hexdigest()[:10],16)%5 for n in s])
    scores=[]
    for reg in (20,80,240):
        pred=np.zeros(len(s))
        for k in range(5):
            a=folds!=k;pred[~a]=x[~a]@estimate(x[a],y[a],s[a],reg)
        # Primary cross-validation metric is action ranking on changed win/loss, recorded next to null examples.
        mask=np.abs(y)>.01
        acc=(np.sign(pred[mask])==np.sign(y[mask])).mean()
        scores.append((float(acc),reg,float(np.mean((pred-y)**2))))
    _,reg,_=max(scores,key=lambda t:(t[0],-t[2]))
    beta=estimate(x,y,s,reg)
    (HERE/'weights.json').write_text(json.dumps(dict(weights=beta.tolist(),grouped_cv=scores,regularization=reg,training=summary),indent=1))
    print({**summary,'cv':scores,'n_features':len(beta)},flush=True)
if __name__=='__main__':fit(build())
