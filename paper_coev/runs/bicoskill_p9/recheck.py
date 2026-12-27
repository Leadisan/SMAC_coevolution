"""Standalone check of both primary panels from the 0/1 pairing matrices. Needs NumPy only."""
from pathlib import Path
import json
import numpy as np
for domain,seed,shape,num_blocks in [('smac',311090,(18,80),3),('craft',321090,(12,2048),2)]:
    path=Path(__file__).resolve().parent/domain
    stored=json.loads((path/'outcomes.json').read_text())['id']
    with np.load(path/'paired.npz')as z:
        x={k:z['id_'+k].astype(float)for k in ['11','01','10','00','open','ppo']}
    for k,v in x.items():
        assert v.shape==shape and np.isin(v,[0,1]).all()
        assert int(v.sum())==stored['totals'][k]['wins']
    dy={key:x['11']-x[k]for k,key in zip(['00','10','01','open','ppo'],['vs00','addD','addT','feedback','vsPPO'])}
    dy['interaction']=x['11']+x['00']-x['01']-x['10']
    m,n=shape
    rng=np.random.default_rng(seed)
    def draws(l,b):
        groups=[np.arange(i,l,b)for i in range(b)]
        return np.concatenate([rng.choice(g,(200,len(g)))for g in groups],1)
    vals=np.stack(list(dy.values())).reshape(6*m,n)
    boots=[]
    for _ in range(100):
        a,b=draws(m,num_blocks),draws(n,4 if domain=='smac'else 1)
        counts=np.zeros((200,n))
        np.add.at(counts,(np.arange(200)[:,None],b),1)
        v=(counts@vals.T).reshape(200,6,m)
        boots.append(np.take_along_axis(v,a[:,None,:],axis=2).sum(2)*100/(n*m))
    ci=np.percentile(np.concatenate(boots),[2.5/6,100-2.5/6],axis=0).T
    for (name,v),bounds in zip(dy.items(),ci):
        expected=stored['primary'][name]
        assert abs(v.mean()*100-expected['pp'])<1e-6
        assert np.allclose(bounds,expected['adjusted'],atol=1e-6,rtol=0)
        if name!='interaction':
            assert (np.sum(v>0),np.sum(v<0))==(expected['saved'],expected['lost'])
        print(f'{domain:6} {name:12} {v.mean()*100:+6.2f}  [{bounds[0]:6.2f}, {bounds[1]:6.2f}]')
