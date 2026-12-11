from analyze import *
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
sys.path.insert(0,str(HERE.parents[2]/"SMAC_skills/skills"))
from value import feats
import hashlib
paths=sorted((HERE/'games/dev').glob('*/*/result.json'))+sorted((HERE/'games/refine').glob('*/*/result.json'))
means=defaultdict(list)
for p in paths:
 d=read(p);means[d['seed']].append(d['outcome']=='win')
features=[]; labels=[]; seeds=[]; triples=set()
for p in paths:
 d=read(p);seed=d['seed'];tr=json.load(gzip.open(p.parent/'trace.gz','rt'))
 for j,(step,al,en,actions,mode) in enumerate(tr):
    if not en:continue
    end=tr[min(j+4,len(tr)-1)];terminal=j+4>=len(tr)
    own_now=sum(v[2] for v in al.values());own_after=sum(v[2] for v in end[1].values())
    if terminal:
        own_after=sum(v[1] for v in d['terminal'])
    trade=0.
    if set(en)==set(end[2]):
        dealt=sum(en[e][2]-end[2][e][2] for e in en)
        trade=np.clip((dealt-(own_now-own_after))/50,-1,1)
    advantage=float(d['outcome']=='win')-mean(means[seed])
    goal=.83*advantage+.17*trade
    for a in al:
        action=actions[int(a[1:])];f=feats((step,al,en),a,action)
        k=(seed,step,a,tuple(round(x,2) for x in f),d['outcome'],int(trade*4))
        if k in triples:continue
        triples.add(k);features.append(f);labels.append(goal);seeds.append(seed)
X=np.asarray(features,dtype=np.float32);Y=np.asarray(labels)
model=ExtraTreesRegressor(n_estimators=32,max_depth=9,min_samples_leaf=25,max_features=.88,random_state=8241,n_jobs=2)
model.fit(X,Y)
def exp(t):
 s=t.tree_;return [s.feature.tolist(),np.round(s.threshold,6).tolist(),s.children_left.tolist(),s.children_right.tolist(),np.round(s.value.ravel(),6).tolist()]
out=dict(trees=[exp(t) for t in model.estimators_],training_records=len(paths),training_distinct_seeds=len(set(seeds)),unique_labeled_actions=len(Y),definition='Dev real SC2 actions. Label = .83 whole win centered by same opening, +.17 clipped four-tick visible HP exchange when visible target IDs persist. Future data never enter actor features.',sources=hashlib.sha256(''.join(str(p)+read(p)['replay'] for p in paths).encode()).hexdigest())
p=HERE/'value_model.json'
if p.exists():raise RuntimeError('already fit')
p.write_text(json.dumps(out,separators=(',',':')));print(out['training_records'],out['training_distinct_seeds'],out['unique_labeled_actions'])
