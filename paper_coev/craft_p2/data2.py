from pathlib import Path
import json,hashlib
import numpy as np
from paper_coev.protocol import save_json,digest
D=Path(__file__).resolve().parent
OUT=D.parent/'runs/craft_coop_p2'
P1=D.parent/'runs/craft_coop_p1'
SEEDS=list(range(22101,22117))
B=1024
T=10
SK=['table','timber','ore','local']
BASE=['s10','w10','s5','w5','l10','l4','r4','r7']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def root(s):return OUT/str(s)
def contexts(x):
    off=x[:,:,:2]
    wall=(x[:,:3,3]>0)&(abs(off[:,:3]).max(2)>=2)
    wood=abs(off[:,1]).sum(1)+2*wall[:,1]
    ore=abs(off[:,2]).sum(1)+2*wall[:,2]
    tree=abs(off[:,3]).sum(1)
    direct=np.maximum(abs(off[:,0])-1,0).sum(1)
    extra=tree+np.maximum(abs(off[:,3]-off[:,0])-1,0).sum(1)-direct
    return (4*(extra>3)+2*(wood>=6)+(ore>=6)).astype(np.int32)
def sample(ids,key):
    from split import cases
    x=cases(ids,key)
    rng=np.random.default_rng(key+7919)
    # Warrior's alternative local source, full information only about the opening geometry.
    z=rng.integers(-3,4,(len(x),2),dtype=np.int32)
    axis=abs(x[:,0,:2]).argmax(1)
    w=np.eye(2,dtype=np.int32)[axis]*np.sign(x[:,0,:2])
    while True:
        bad=(abs(z).sum(1)==0)|(z==x[:,0,:2]).all(1)|(z==w).all(1)|(abs(z).sum(1)>4)
        if not bad.any():break
        z[bad]=rng.integers(-3,4,(bad.sum(),2))
    extra=np.c_[z,np.zeros_like(z)]
    return np.concatenate([x,extra[:,None]],axis=1)
def array(seed,step):
    pool=np.load(OUT/'train_ids.npy')
    key=seed*1000+step
    return sample(np.random.default_rng(key).choice(pool,B,replace=False),key+133000)
if __name__=='__main__':
    ids=np.load(P1/'train.npy')
    # Exclude all P1 formal training triples from the P2 measurement pool.
    used=np.zeros(76**3+100000,dtype=bool)
    for s in range(19101,19117):
        for start,count in [(0,2),(100,4),(200,4)]:
            for i in range(count):
                used[np.random.default_rng(s*1000+start+i).choice(ids,B,replace=False)]=1
    fresh=np.random.default_rng(222120).permutation(ids[~used[ids]])
    reserve=fresh[:6144]
    np.save(OUT/'train_ids.npy',np.setdiff1d(ids,reserve))
    np.save(OUT/'eval_ids.npy',reserve)
    for label,idset,key in [('dev',reserve[:B],9911),('confirm',reserve[B:2*B],9912),('test',reserve[2*B:],9913)]:
        z=sample(idset,key)
        np.save(OUT/(label+'.npy'),z)
        print(label,len(z),np.bincount(contexts(z)),sha(OUT/(label+'.npy')))
