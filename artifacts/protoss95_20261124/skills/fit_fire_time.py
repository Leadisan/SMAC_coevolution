"""Predict end-of-beat own weapon timer conditional on a confirmed release in native play."""
import json,gzip
from pathlib import Path
import numpy as np
from fire_features import features
from fit_movement import tree
from movement_estimate import predict
H=Path(__file__).resolve().parent;ARC=H.parents[2]/'artifacts/cycle_20261122/protoss/games';NEW=H.parent/'trials/games'
def load(root,stages):
    x=[];y=[];priors=[]
    for s in stages:
        for p in sorted((root/s/'giant_cover_switch').glob('*/1/trace.jsonl.gz')):
            with gzip.open(p,'rt') as f:rows=list(map(json.loads,f))
            for i,(f,g) in enumerate(zip(rows,rows[1:])):
                for a,u in f['allies'].items():
                    if a not in g['allies']:continue
                    after=g['allies'][a][4];cmd=f['actions'][int(a[1:])]
                    if (cmd!=1 and cmd<6) or after<=max(0.,u[4]-8)+.4:continue
                    v=features(rows[i-1] if i else None,f,a,cmd)
                    if v is None:continue
                    guess=max(0.,{73:19.2,74:29.92,4:24.}[u[0]]-8.+min(8.,u[4]))
                    x.append(v);y.append(after);priors.append(guess)
    return np.array(x),np.array(y),np.array(priors)
def main():
    x,y,p=load(ARC,['learn','dev']);z,l,prior=load(NEW,['train1','train2','train3'])
    tr=tree(x,(y-p)[:,None]);est=np.array([predict(tr,v)[0] for v in z])+prior
    obj=dict(tree=tr,train=len(y),n=len(l),prior_mae=float(np.mean(abs(l-prior))),model_mae=float(np.mean(abs(l-est))))
    (H/'fire_time.json').write_text(json.dumps(obj,indent=2));print({k:v for k,v in obj.items() if k!='tree'})
if __name__=='__main__':main()
