from analyze import *
import hashlib, random
from collections import defaultdict
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
sys.path.insert(0,str(HERE.parents[2]/'SMAC_skills/skills'))
from branch import phi,fc,cmp,pack
rng=random.Random(327);collection=defaultdict(dict);paths=sorted((HERE/'games/dev').glob('*/*/result.json'))+sorted((HERE/'games/refine').glob('*/*/result.json'))
for p in paths:
    result=read(p);seed=result['seed'];tr=json.load(gzip.open(p.parent/'trace.gz','rt'));pref=b'public-history'
    for t,al,en,actions,telemetry in tr:
        state=json.dumps([al,en],sort_keys=True,separators=(',',':')).encode();node=hashlib.blake2s(pref+state).digest();pref=hashlib.blake2s(node+bytes(actions)).digest()
        if not en:continue
        end=min(len(tr)-1,t+4);q=tr[end];h=sum(v[2] for v in al.values());f=sum(v[2] for v in en.values())
        if end==len(tr)-1 and len(en)>=sum(p[1]>0 for p in result['enemy_terminal']):
            # Enemy terminal only when all opponents publicly accounted for at this branch.
            known_all=len(en)==5
        else:known_all=False
        if known_all:net=(f-sum(v[1] for v in result['enemy_terminal']))-(h-sum(v[1] for v in result['terminal']))
        elif set(en)==set(q[2]):net=f-sum(v[2] for v in q[2].values())-h+sum(v[2] for v in q[1].values())
        else:net=None
        key=(seed,node);rec=collection[key]
        if 'obs' not in rec:rec['obs']=(t,al,en)
        rec.setdefault('alt',{}).setdefault(tuple(actions),set()).add((int(result['outcome']=='win'),None if net is None else round(net,1)))
X=[];Y=[];seed_ids=[];branch_count=0
for (seed,node),rec in collection.items():
    obs=rec['obs'];alts=rec['alt']
    if len(alts)<2:continue
    branch_count+=1;t,al,en=obs;raw=pack(al,en);ctx=fc(t,al,en)
    candidates=list(alts);pairs=[(a,b) for j,a in enumerate(candidates) for b in candidates[:j]]
    if len(pairs)>30:pairs=rng.sample(pairs,30)
    features={a:phi(t,al,en,a,raw) for a in candidates}
    for a,b in pairs:
        def agg(k):
            scores=alts[k];win=mean(v[0] for v in scores);local=[v[1] for v in scores if v[1]!=None]
            return win, mean(local) if local else None
        wa,la=agg(a);wb,lb=agg(b);z=.7*(wa-wb)+(.3*np.clip((la-lb)/38,-1,1) if la!=None and lb!=None else 0)
        for u,v,target in [(a,b,z),(b,a,-z)]:
            X.append(cmp(features[u],features[v],ctx));Y.append(target);seed_ids.append(seed)
idx=np.asarray(seed_ids);X=np.asarray(X);Y=np.asarray(Y);hold=idx%5==0
def model():return ExtraTreesRegressor(n_estimators=36,max_depth=9,min_samples_leaf=9,max_features=.78,random_state=327,n_jobs=3)
m=model().fit(X[~hold],Y[~hold]);pred=m.predict(X[hold]);Yh=Y[hold]
nz=np.abs(Yh)>.09
ev=dict(validation_battles=len(set(idx[hold])),nontrivial_pairs=int(nz.sum()/2),sign_agreement=np.mean(np.sign(pred[nz])==np.sign(Yh[nz])),absolute_mean_error=float(np.abs(pred-Yh).mean()))
m=model().fit(X,Y)
def exp(t):
 s=t.tree_;return [s.feature.tolist(),np.round(s.threshold,6).tolist(),s.children_left.tolist(),s.children_right.tolist(),np.round(s.value.ravel(),6).tolist()]
d=dict(trees=[exp(t) for t in m.estimators_],records=len(paths),seeds=len(set(seed_ids)),branch_points=branch_count,pairs=len(Y)//2,eval=ev,rule='Same manifest and exact common public state plus action prefix. Separate all sibling actions, learn mixed subsequent native policy return and 4-step exchange where visible.',source_hash=hashlib.sha256(''.join(str(p)+read(p)['replay'] for p in paths).encode()).hexdigest())
p=HERE/'branch_model.json';assert not p.exists();p.write_text(json.dumps(d,separators=(',',':')));print({k:v for k,v in d.items() if k!='trees'})
