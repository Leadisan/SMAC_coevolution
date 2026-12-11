"""Fit GLM round 3's public contact-margin coefficient after conditioning on the army value."""
import gzip, json, math
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ARCH=HERE.parents[2]/'artifacts/cycle_20261122/protoss/games'
TRAIN=HERE.parent/'trials/games'
R={73:.5,74:.625,4:1.};RANGE={73:.1,74:6.,4:7.};FIGHTER={73:32.,74:48.,4:78.}
def in_range(u,v):
    return math.dist(u[1],v[1])-R[u[0]]-R[v[0]]-RANGE[u[0]]<=.02
def native_features(a,b):
    own={k:v for k,v in b['allies'].items() if v[2]>0};foes={k:v for k,v in b['visible_enemies'].items() if v[2]>0}
    if not own or not foes or not set(foes).issubset(a['visible_enemies']):return None
    _,i,e=min((math.dist(u[1],v[1]),i,e) for i,u in own.items() for e,v in foes.items())
    shooters=sum(u[0]==74 and u[4]<=8 and in_range(u,foes[e]) for u in own.values())
    risk=sum(in_range(v,own[i]) for v in foes.values())
    delta=own[i][3]-a['allies'][i][3]
    margin=shooters-risk+int(delta>.05)-int(delta<-.05)
    worth=lambda team:sum(.78*(u[2]+u[3])+FIGHTER[u[0]] for u in team.values())
    return [1.,(worth(own)-worth(foes))/100.,margin]
def fit(x,y,w):
    beta=np.zeros(3)
    for _ in range(24):
        prob=1/(1+np.exp(-np.clip(x@beta,-35.,35.)))
        penalty=np.diag([.01,.5,1.5]);step=np.linalg.solve(x.T@((w*prob*(1-prob))[:,None]*x)+penalty,x.T@(w*(y-prob))-penalty@beta)
        beta+=step
        if max(abs(step))<1e-6:break
    return beta
def main():
    xs=[];ys=[];groups=[];weights=[]
    for root,stages in ((ARCH,['learn','dev']),(TRAIN,['train1','train2','train3'])):
        for s in stages:
            for p in sorted((root/s/'giant_cover_switch').glob('*/1/trace.jsonl.gz')):
                y=json.loads((p.parent/'result.json').read_text())['episode']['outcome']=='win'
                with gzip.open(p,'rt') as f:frames=list(map(json.loads,f))
                rows=[r for i in range(0,len(frames)-4,4) if (r:=native_features(frames[i],frames[i+4])) is not None]
                xs.extend(rows);ys.extend([int(y)]*len(rows));groups.extend([s]*len(rows));weights.extend([1/max(1,len(rows))]*len(rows))
    x,y,w,g=np.array(xs),np.array(ys),np.array(weights),np.array(groups)
    report={}
    for s in ['learn','dev','train1','train2','train3','combined']:
        use=g!=s if s!='combined' else np.ones(len(y),bool)
        b=fit(x[use],y[use],w[use]);raw=float(100.*b[2]/b[1]);report[s]={'n':int(sum(use)),'beta':b.tolist(),'equivalent_hp_score':raw}
        if s!='combined':
            def loss(beta):
                a=x[~use]@beta;return float(np.average(np.logaddexp(0.,a)-y[~use]*a,weights=w[~use]))
            reduced=x[use].copy();reduced[:,2]=0.
            report[s]['validation_logloss']=[loss(fit(reduced,y[use],w[use])),loss(b)]
    # Bound a single geometric contact feature to one Stalker attack's scale.
    raw=report['combined']['equivalent_hp_score']
    report['deployed_weight']=round(max(-18.,min(18.,raw)),3)
    (HERE/'contact_fit.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=='__main__':main()
