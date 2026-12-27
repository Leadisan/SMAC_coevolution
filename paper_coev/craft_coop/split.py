"""Unique triples of resource displacements. Headings and simulator seeds separately sampled."""
import numpy as np
from pathlib import Path
import hashlib,json
OUT=Path(__file__).resolve().parents[1]/'runs/craft_coop_p1'
opts=np.array([(i,k) for i in range(-4,5) for k in range(-4,5) if 1<=abs(i)+abs(k)<=7],np.int32)
def encode(rows):
    return np.ravel_multi_index(rows.T, (len(opts),)*3)
def held():
    pre=np.zeros(len(opts)**3,bool)
    for s in [88]+[16000+i+100*g for g in range(4) for i in range(40)]:
        pre[encode(np.random.default_rng(s).integers(len(opts),size=(1024,3)))]=True
    pre[encode(np.array([[np.where((opts==[-1,0]).all(1))[0][0]]*3]))]=True
    rg=np.random.default_rng(612211)
    avail=rg.permutation(np.where(~pre)[0])
    return avail[:1024],avail[1024:5120],avail[5120:]
def cases(ids,seed):
    idx=np.stack(np.unravel_index(ids,(len(opts),)*3),1)
    dirs=np.random.default_rng(seed).integers(1,5,(len(ids),3,1))
    return np.concatenate([opts[idx],dirs,np.random.default_rng(seed+991).integers(0,2,(len(ids),3,1))],2).astype(np.int32)
if __name__=='__main__':
    d,t,f=held()
    assert len(np.unique(np.r_[d,t,f]))==len(d)+len(t)+len(f)
    for label,ids,seed in [('dev',d,188),('test',t,189),('train',f,190)]:
        p=OUT/(label+'.npy')
        np.save(p,cases(ids,seed) if label!='train' else ids)
        print(label,len(ids),hashlib.sha256(p.read_bytes()).hexdigest())
