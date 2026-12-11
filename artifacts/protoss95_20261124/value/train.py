"""Learn the value of native public positions from disjoint-by-opening development trajectories."""
import json,gzip,hashlib,ctypes,sys,math
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
HERE=Path(__file__).resolve().parent;H=HERE.parent;ROOT=H.parents[1]
T=ctypes.c_double;lib=ctypes.CDLL(str(HERE/'planner.so'));lib.evaluate_public.argtypes=[ctypes.POINTER(T),ctypes.POINTER(T)]
def read(p):return json.loads(p.read_text())
def encode(row):
    raw=(T*70)();out=(T*25)()
    for off,units in ((0,row['allies']),(5,row['visible_enemies'])):
        for k,u in units.items():
            start=(off+int(k[1:]))*7
            raw[start:start+7]=[*u[1],u[2],u[3],u[4] or 0,{73:1,74:2,4:3}[u[0]],0]
    lib.evaluate_public(raw,out);return list(out)
def paths():
    history=read(H/'experience/all_openings.json')
    for row in history:
        if row['role']=='development':yield ROOT/row['path']
    for r in read(H/'experience/development_pairs.json').values():
        for a in r['alternatives']:
            if a['difference']:yield ROOT/a['path']
    for m in sorted((H/'trials/games').glob('train*/*/*/complete.json')):
        yield m.parent/str(read(m)['attempt'])/'result.json'
def make(limit=4200):
    seen={}; games=Counter()
    for p in paths():
        result=read(p);e=result['episode'];s=e['sc2_seed']
        if games[s]>=18:continue
        games[s]+=1
        if sum(games.values())>limit:break
        with gzip.open(p.with_name('trace.jsonl.gz'),'rt') as fd:
            last={};w=float(e['outcome']=='win')
            for j,line in enumerate(fd):
                f=json.loads(line)
                vs=f['visible_enemies'];last.update({k:u[2]+u[3] for k,u in vs.items()})
                if j<3 or j%3 or not vs or len(last)!=5:continue
                if any(v>52 and k not in vs for k,v in last.items()):continue
                # Rounded public board and seed identify repeated copies of identical positions.
                key=(s,j,json.dumps([f['allies'],vs],separators=(',',':')))
                if key not in seen:seen[key]=[encode(f),0,0]
                rec=seen[key];rec[1]+=w;rec[2]+=1
    x=[];y=[];s=[]
    for (seed,_,_), (vec,tot,n) in seen.items():
        x.append(vec);y.append(tot/n);s.append(seed)
    np.savez_compressed(HERE/'dev_boards.npz',X=x,Y=y,S=s)
    return dict(trajectories=sum(games.values()),boards=len(s),openings=len(set(s)))
def fit(x,y,s,reg):
    counts=dict(zip(*np.unique(s,return_counts=True)));w=np.array([1/math.sqrt(counts[i]) for i in s])
    zero=np.average(x,axis=0,weights=w);scale=np.maximum(.2,np.sqrt(np.average((x-zero)**2,axis=0,weights=w)))
    Z=np.column_stack(((x-zero)/scale,np.ones(len(x))))
    def objective(v):
        p=Z@v;ll=np.logaddexp(0,p)-p*y;g=(expit(p)-y)*w
        return w@ll+reg*(v[:-1]@v[:-1])/2,Z.T@g+reg*np.r_[v[:-1],0]
    opt=minimize(objective,np.zeros(Z.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':120});theta=opt.x[:-1]/scale
    return theta,float(opt.x[-1]-theta@zero)
def main():
    stats=make();d=np.load(HERE/'dev_boards.npz');x,y,s=d['X'],d['Y'],d['S']
    fold=np.array([int(hashlib.sha256(str(k).encode()).hexdigest()[:8],16)%5 for k in s])
    compare=[]
    for reg in (6.,35.,120.):
        pred=np.zeros(len(y))
        for j in range(5):
            train=fold!=j;beta,c=fit(x[train],y[train],s[train],reg);pred[~train]=x[~train]@beta+c
        compare.append((float((np.logaddexp(0,pred)-pred*y).mean()),reg))
    _,reg=min(compare);theta,c=fit(x,y,s,reg)
    obj=dict(training=stats,heldout_position_logloss=compare,weights=theta.tolist(),bias=c,regularization=reg)
    (HERE/'weights.json').write_text(json.dumps(obj,indent=1));print(stats,compare,flush=True)
if __name__=='__main__':main()
