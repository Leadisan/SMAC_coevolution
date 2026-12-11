"""Behavior selector trained from identical D1 scenarios, with supported leaves."""
from summary import *
arms=['dodge','mark','trap','rally','wall','hold','sentry']
ns=list(range(1,33));features_by_i={i:features(gettrace('D1','base',i)[0]) for i in ns}
data={a:rows('D1',a) for a in arms};assert all(set(ns)<=set(r) for r in data.values())
def best(indices):
    def key(a):
        combined=sum(data[a][i]['outcome']=='win' for i in indices)
        return combined,-arms.index(a)
    arm=max(arms,key=key)
    return dict(arm=arm,n=len(indices),wins=sum(data[arm][i]['outcome']=='win' for i in indices))
def fit(ids):
    root={}
    for spread in (False,True):
        group=[i for i in ids if features_by_i[i]['spread']==spread];option=best(group)
        if spread:
            variants=[]
            for key,t in [('med',0),('marauders',1),('marauders',2),('diameter',18),('diameter',23)]:
                halves=([i for i in group if features_by_i[i][key]<=t],[i for i in group if features_by_i[i][key]>t])
                if min(map(len,halves))<5:continue
                lo,hi=map(best,halves);variants.append((lo['wins']+hi['wins'],key,t,lo,hi))
            if variants:
                n,k,t,lo,hi=max(variants,key=lambda v:v[0])
                if n>=option['wins']+2:option=dict(feature=k,threshold=t,left=lo,right=hi)
        root['spread' if spread else 'compact']=option
    return root
def select(tree,f):
    leaf=tree['spread' if f['spread'] else 'compact']
    if 'feature' in leaf:leaf=leaf['left' if f[leaf['feature']]<=leaf['threshold'] else 'right']
    return leaf['arm']
gate=fit(ns);train=sum(data[select(gate,features_by_i[i])][i]['outcome']=='win' for i in ns);cv=0
for fold in range(4):
 g=fit([i for i in ns if i%4!=fold]);cv+=sum(data[select(g,features_by_i[i])][i]['outcome']=='win' for i in ns if i%4==fold)
out=dict(gate=gate,training=[train,len(ns)],group_cv=[cv,len(ns)],features='Initial own diameter, composition. No episode IDs or enemy positions.')
(P/'gate_model.json').write_text(json.dumps(out,indent=2));print(out)
