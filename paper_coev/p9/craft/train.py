from adapt import *
import contract as ct,sys
from legal import legal_at
def restore(d,k):
    stem=d/(k+'.npz')
    assert sha(stem)==load(d/(k+'.json'))['model']
    tree=jax.tree_util.tree_structure(init(111))
    with np.load(stem)as x:return jax.tree_util.tree_unflatten(tree,[j.array(x[name])for name in x.files])
def preflight(d,bank,tac):
    with np.load(d/'base_dev.npz')as z:
        f=z['states'].astype(int);a=z['actions'].astype(int)
    start=vars_at(f[0],'i_')
    legal=legal_at(f[:-1])
    assert np.take_along_axis(legal,a[...,None],-1).all()
    n=np.zeros(len(bank),int)
    for t in range(T):
        b,_=deploy(bank,tac,settings(f[t],t,start,a[t-1] if t else np.zeros((B,3))),B)
        spread=np.where(legal[t,:,:, :,None],b,-10).max(2)-np.where(legal[t,:,:,:,None],b,10).min(2)
        col=0
        for i,x in enumerate(bank):
            m=col+len(x['features'])
            n[i]+=(spread[...,col:m]>1e-6).any(-1).sum()
            col=m
    return n.tolist()
def train(st,s,a,r,k):
    d=root(s)
    assert not (W/'sealed.json').exists()
    par=ct.key(a,r-1)
    old=load(d/(par+'.json'))
    bank,tac=ct.policy(d,a,r,old)
    pre=preflight(d,bank,tac) if bank else []
    pair=resize(restore(d,par),bank)
    before=np.asarray(pair[0][-1]).copy()
    assert not before[:,:,dim(old['bank']):].any()
    log=[]
    for t in range(32+3*(r-1),32+3*r):
        x=array(s,t);rng=s*1000+t*20
        pair,rec,entry=batch(st,pair,x,bank,rng,True,tactics=tac)
        log.append(dict(**entry,steps=T*B,panel=digest(x.tolist()),rng=rng,batch=t))
    np.savez(d/(k+'.npz'),*map(np.asarray,jax.tree_util.tree_leaves(pair)))
    change=np.linalg.norm(np.asarray(pair[0][-1])-before,axis=(0,1))[:dim(bank)]
    used=np.array([v['usage'] for v in log]).sum(0).tolist()
    val={};prof={};probe={};hits=[];meta={}
    if r<3:
        x=np.load(W/'dev.npy')
        _,dev,val=batch(st,pair,x,bank,301010,False,tactics=tac)
        prof=val.pop('profiles')
        hits=[int(u[2])for u in val['usage']]
        name=ct.target(bank,prof)
        _,alt,_=batch(st,pair,x,bank,301010,False,tactics=ct.switch(bank,tac,{name}),sampling=not bank)
        # Independent sampling only replaces the greedy action choice in the empty-library control.
        for label,rec in [('dev',dev),('alt',alt)]:
            f=d/(k+'_'+label+'.npz')
            np.savez_compressed(f,**rec)
            meta[label+'sha']=sha(f)
        probe=dict(disabled=name,mode='remove' if name else 'sample')
        delta=dev['states'][-1,:,22].astype(int)-alt['states'][-1,:,22]
        for label,mask in [('near',dev['states'][0,:,11]<=4),('far',dev['states'][0,:,11]>4)]:
            probe[label]=dict(n=int(mask.sum()),saved=int((delta[mask]>0).sum()),lost=int((delta[mask]<0).sum()))
    ct.save(d/(k+'.json'),dict(parent=par,origin=old['model'],model=sha(d/(k+'.npz')),ledger=log,bank=bank,tactics=tac,
       usage=used,weight_update=change.tolist(),dev=val,probe=probe,skill_profiles=prof,hits=hits,preflight=pre,**meta))
    print('done',s,k,len(bank),val.get('wins'),time.time(),flush=True)
def lane(g):
    assert jax.default_backend()=='gpu'
    print(jax.devices(),time.time(),flush=True)
    st=template();start=time.time()
    todo=[(s,a,r,k) for a,r,k in ct.tasks()for s in SEEDS[g::4]]
    while todo:
        assert time.time()-start<28800
        feasible=[]
        for s,a,r,k in todo.copy():
            d=root(s)
            if (d/(k+'.json')).exists():todo.remove((s,a,r,k));continue
            if not (d/(ct.key(a,r-1)+'.json')).exists():continue
            if ct.needs(a,r) and not (d/'plans'/(ct.node(a,r)+'.json')).exists():continue
            feasible.append((s,a,r,k))
        if not feasible:time.sleep(2);continue
        train(st,*min(feasible,key=lambda row:(0 if row[1] in ['11','10','01','open'] else 1,row[2])))
    print('complete',time.time(),flush=True)
if __name__=='__main__':lane(int(sys.argv[1]))
