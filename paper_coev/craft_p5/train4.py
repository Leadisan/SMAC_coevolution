from learn4 import *
from choices import decision,DIAG
def restore(d,k):
    stem=d/(k+'.npz')
    assert sha(stem)==load(d/(k+'.json'))['model']
    tree=jax.tree_util.tree_structure(init(111))
    with np.load(stem)as x:return jax.tree_util.tree_unflatten(tree,[j.array(x[name])for name in x.files])
def train(st,s,arm,r,dev):
    k=key(arm,r)
    d=root(s)
    d.mkdir(parents=True,exist_ok=True)
    dest=d/(k+'.json')
    if dest.exists():
        restore(d,k)
        return
    assert not (W/'sealed.json').exists()
    prev=key(arm,r-1) if r else None
    old=load(d/(prev+'.json')) if prev else {}
    pair=restore(d,prev) if r else init(s)
    plan=decision(s,arm,r,old.get('bank',[]))
    bank=extend(old.get('bank',[]),plan)
    validate(bank)
    pair=resize(pair,bank)
    before=np.asarray(pair[0][-1]).copy()
    assert not before[:,:,dim(old.get('bank',[])):].any()
    ledger=[]
    for t in steps(r):
        x=array(s,t)
        rng=parent(s)*1000+t*20
        prior=pair
        pair,rec,entry=batch(st,pair,x,bank,rng,True)
        if arm in DIAG:
            # All heads, critics and optimizer moments are separable by role.
            # No transfer of miner updates to the next rollout, even via the Adam state.
            pair=jax.tree_util.tree_map(lambda a,b:a.at[2].set(b[2]) if a.ndim and a.shape[0]==3 else a,pair,prior)
            entry['miner_delta_discarded']=entry['actor_delta'][2]
            entry['actor_delta'][2]=0.
            for v,z in zip(pair[0],prior[0]):assert np.array_equal(np.asarray(v)[2],np.asarray(z)[2])
        ledger.append(dict(**entry,panel=digest(x.tolist()),rng=rng,batch=t,steps=B*T))
    np.savez_compressed(d/(k+'_last.npz'),**rec)
    _,devrec,card=batch(st,pair,equip(dev,profile(s)),bank,301010,False)
    np.savez_compressed(d/(k+'_dev.npz'),**devrec)
    np.savez(d/(k+'.npz'),*map(np.asarray,jax.tree_util.tree_leaves(pair)))
    change=np.asarray(pair[0][-1])-before
    fields=dict(model=sha(d/(k+'.npz')),devsha=sha(d/(k+'_dev.npz')),lastsha=sha(d/(k+'_last.npz')))
    save_json(dest,dict(**fields,parent=prev,origin=old.get('model'),round=r,bank=bank,plan=plan,ledger=ledger,
       dev=card,skill_change=np.linalg.norm(change,axis=(0,1))[:dim(bank)].tolist()))
    print(s,k,card['wins'],len(bank),dim(bank),time.time(),flush=True)
if __name__=='__main__':
    assert jax.default_backend()=='gpu'
    print(jax.devices(),time.time(),flush=True)
    st=template()
    dev=np.load(W/'dev.npy')
    for tag in sys.argv[2:]:
        for s in SEEDS[int(sys.argv[1])::4]:
            train(st,s,tag[:-1],int(tag[-1]),dev)
    print('complete',time.time(),flush=True)
