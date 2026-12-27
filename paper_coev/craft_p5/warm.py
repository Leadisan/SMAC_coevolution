from learn4 import *
def warm(st,s):
    d=root(s)/'common'
    d.mkdir(parents=True,exist_ok=True)
    assert not (d/'training.json').exists()
    pair=init(s)
    ledger=[]
    hashes={}
    for t in range(32):
        x=array(s,t)
        rng=s*1000+t*20
        pair,rec,entry=batch(st,pair,x,[],rng,True)
        ledger.append(dict(**entry,panel=digest(x.tolist()),rng=rng,batch=t,steps=B*T))
        if t+1 in (18,32):
            v=d/f'weights{t+1}.npz'
            np.savez(v,*map(np.asarray,pair[0]))
            hashes[str(t+1)]=sha(v)
    save_json(d/'training.json',dict(seed=s,ledger=ledger,hashes=hashes))
    for team in (s,s+100):
        dest=root(team)
        dest.mkdir(parents=True,exist_ok=True)
        with np.load(d/'weights18.npz') as z:w=[np.copy(z[n])for n in z.files]
        if team!=s:
            with np.load(d/'weights32.npz') as z:
                for a,b in zip(w,z.files):a[2]=z[b][2]
        w=tuple(map(j.array,w))
        p=w,opt.init(w)
        np.savez(dest/'base.npz',*map(np.asarray,jax.tree_util.tree_leaves(p)))
        _,probe,entry=batch(st,p,np.load(W/'probe.npy'),[],s*1000+1900,True)
        _,dev,card=batch(st,p,np.load(W/'dev.npy'),[],301010,False)
        np.savez_compressed(dest/'base_last.npz',**probe)
        np.savez_compressed(dest/'base_dev.npz',**dev)
        save_json(dest/'base.json',dict(model=sha(dest/'base.npz'),devsha=sha(dest/'base_dev.npz'),lastsha=sha(dest/'base_last.npz'),
            source=hashes,miner=18 if s==team else 32,bank=[],round=0,ledger=[entry],skill_change=[],dev=card))
        print(team,'base',dev['states'][:,:,[47,20,18,22]].max(0).sum(0),time.time(),flush=True)
if __name__=='__main__':
    assert jax.default_backend()=='gpu'
    print(jax.devices(),time.time(),flush=True)
    st=template()
    for s in PAIRS[int(sys.argv[1])::4]:warm(st,s)
    print('complete',time.time(),flush=True)
