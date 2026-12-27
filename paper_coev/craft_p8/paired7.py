"""Training-unit by shared-opening paired bootstrap for both P7 environments."""
import numpy as np
def pc(a):return float(np.round(100*np.mean(a),6))
def contrasts(y):
    o,t,d,b=[y[k].astype(float) for k in ['00','10','01','11']]
    primary=dict(vs00=b-o,vs10=b-t,vs01=b-d,vsOpen=b-y['open'],vsPPO=b-y['ppo'],interaction=b-t-d+o)
    secondary=dict(T_alone=t-o,D_alone=d-o,T_mean=.5*(t-o+b-d),D_mean=.5*(d-o+b-t),
                   vsEarly=b-y['early'],openVsPPO=y['open'].astype(float)-y['ppo'],sharedVsPPO=o-y['ppo'])
    if 'stats'in y:secondary['vsStats']=b-y['stats']
    return primary,secondary
def weights(groups,n,rng):
    k=sum(len(g) for g in groups)
    assert sorted(np.concatenate(groups).tolist())==list(range(k))
    sample=np.concatenate([rng.choice(g,(n,len(g))) for g in groups],1)
    return np.bincount((sample+np.arange(n)[:,None]*k).ravel(),minlength=n*k).reshape(n,k)/k
def summarize(diffs,correction=False,columns=None,seeds=None,seed=281211):
    arr=np.stack([np.mean(v,axis=1) if v.ndim==3 else v for v in diffs.values()]).astype(float)
    p,m,n=arr.shape
    if columns is None:columns=[np.arange(n)]
    if seeds is None:seeds=[np.arange(m)]
    rng=np.random.default_rng(seed)
    vals=[]
    if correction:assert p==6
    for t in range(100):
        a=weights(seeds,200,rng);b=weights(columns,200,rng)
        z=(arr.reshape(p*m,n)@b.T).reshape(p,m,200)
        vals.append(np.einsum('im,kmi->ik',a,z))
    interval=np.round(np.percentile(np.concatenate(vals),[2.5,97.5,2.5/6,100-2.5/6],axis=0).T*100,6)
    out={}
    for i,(key,v)in enumerate(diffs.items()):
        sign=arr[i].mean(1)
        row=dict(pp=pc(v),ci95=interval[i,:2].tolist(),positive=int((sign>0).sum()),negative=int((sign<0).sum()),
              unit_pp=(100*sign).round(6).tolist(),n=int(v.size))
        if correction:row.update(adjusted=interval[i,2:].tolist())
        if key not in ['interaction','T_mean','D_mean','switch_interaction']and np.isin(v,[-1,0,1]).all():
            row.update(saved=int((v>0).sum()),lost=int((v<0).sum()))
        if len(seeds)>1:
            row.update(block_pp=[pc(arr[i][ix]) for ix in seeds])
            row['equal_block_pp']=float(np.round(np.mean(row['block_pp']),6))
        out[key]=row
    return out
