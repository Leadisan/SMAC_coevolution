"""Continue the committed R4 program without further coaching or checkpoint selection."""
from train3 import *
def extend_to_32(s,arm,dev,st):
    d=root(s)
    k=arm+'4'
    name=arm+'_b32'
    if (d/(name+'.json')).exists():
        restore(d,name)
        return
    assert not (W/'sealed.json').exists()
    p=load(d/(k+'.json'))
    bank=p['bank']
    pair=restore(d,k)
    ledger=[]
    for t in range(16,32):
        x=array(s,t)
        rng=s*1000+t*20
        pair,rec,entry=batch(st,pair,x,bank,rng,True)
        ledger.append(dict(**entry,batch=t,steps=B*T,rng=rng,panel=digest(x.tolist())))
    _,rec,card=batch(st,pair,dev,bank,301010,False)
    np.savez_compressed(d/(name+'_dev.npz'),**rec)
    np.savez(d/(name+'.npz'),*map(np.asarray,jax.tree_util.tree_leaves(pair)))
    save_json(d/(name+'.json'),dict(model=sha(d/(name+'.npz')),devsha=sha(d/(name+'_dev.npz')),bank=bank,
        parent=k,origin=p['model'],dev=card,ledger=ledger))
    print(s,name,card['wins'],time.time(),flush=True)
if __name__=='__main__':
    assert jax.default_backend()=='gpu'
    st=template()
    dev=np.load(W/'dev.npy')
    for arm in sys.argv[2:]:
        for s in SEEDS[int(sys.argv[1])::4]:
            extend_to_32(s,arm,dev,st)
    print('complete',time.time(),flush=True)
