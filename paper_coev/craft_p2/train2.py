from sim import *
from controls import *
import time
def pack(w,st):return jax.tree_util.tree_flatten((w,st))
def read_model(d,key):
    f=d/(key+'.npz')
    assert sha(f)==load(d/(key+'.json'))['sha']
    w=init_model(1)
    tree=pack(w,opt.init(w))[1]
    with np.load(f) as data:return jax.tree_util.tree_unflatten(tree,[j.array(data[k]) for k in data.files])
def roll(st,w,x,plans,key):
    tr=sim(st,w,x,plans,j.array(False),KEY(key),KEY(123))
    a=np.asarray(tr[-1]).astype(np.int8)
    e=times(tr)
    assert np.array_equal((e[:,8]<=T),(a[:,:,0]==15).any(0))
    assert np.all((e[:,8]>T)|(e[:,[0,6,7]].max(1)<e[:,8]))
    assert np.all((e[:,8]>T)|((e[:,5]<=T)&((e[:,3]<=T)|(e[:,4]<=T))))
    return e,a
def bank(st,w,dev):
    table=[roll(st,w,dev,deploy([p],np.zeros(B,int)),81005) for p in BASE]
    return np.stack([t[0] for t in table]),np.stack([t[1] for t in table])
def score_route(times,dev):
    ctx=contexts(dev)
    success=times[:,:,8]<=T
    best=[]
    counts=[]
    for c0 in range(8):
        v=success[:,ctx==c0].sum(1)
        best.append(BASE[v.argmax()])
        counts.append([int((ctx==c0).sum())]+v.tolist())
    best_id=np.array([BASE.index(p) for p in best])[ctx]
    sel=times[best_id,np.arange(B)]
    passed=(sel<=T)
    miss=np.column_stack([~passed[:,0]&passed[:,6]&passed[:,7],
           ~passed[:,1]&~passed[:,6]&passed[:,0]&passed[:,7],
           ~passed[:,2]&passed[:,0]&passed[:,6],passed[:,9]&~passed[:,3]&~passed[:,6]&passed[:,0]&passed[:,7]])
    card=dict(cell_n_then_wins=counts,best=best,best_total=int(passed[:,8].sum()),
              single_gap=miss.sum(0).tolist(),by_plan={})
    for p,z in zip(BASE,times):
        a=z<=T
        card['by_plan'][p]=[int(v)for v in [*(z[:,[0,1,2,3]]<=6).sum(0),*(a[:,[0,1,2,3,4,5,8]].sum(0)),
            ((z[:,6]<=9)&(z[:,7]<=9)&~a[:,8]).sum(),(a[:,2]&~a[:,5]).sum(),
            (a[:,1]&~a[:,6]).sum(),(a[:,8]&~passed[:,8]).sum(),(~a[:,8]&passed[:,8]).sum()]]
    return card
def train(st,s,arm,r,dev):
    key=compose(s,arm,r)
    d=root(s)
    d.mkdir(exist_ok=True,parents=True)
    dest=d/(key+'.json')
    if dest.exists():
        read_model(d,key)
        return
    parent=compose(s,arm,r-1) if r else None
    if r:w,state=read_model(d,parent)
    else:
        w=init_model(s)
        state=opt.init(w)
    spec=decision(s,arm,r)
    hist=[]
    for t in range(r*2,r*2+2):
        x=array(s,t)
        rng=np.random.default_rng(7000000+s*100+t)
        route=deploy(spec['routes'],contexts(x))
        explore=deploy(BASE,rng.integers(len(BASE),size=B))
        take=rng.permutation(B)<int(B*spec['blend']/100)
        plans=np.where(take[:,None],route,explore)
        weight,bonus,due,support=intervention(spec,x)
        k=s*100+t
        tr=sim(st,w,x,plans,j.array(True),KEY(k+8000000),KEY(k+9000000))
        old=w
        (w,state),loss=update(w,state,tr,weight,bonus,due)
        delta=np.sqrt(sum(((np.asarray(a)-np.asarray(b)).reshape(4,-1)**2).sum(1) for a,b in zip(w,old)))
        acts=np.asarray(tr[4])
        levels=acts.sum((0,1))
        assert np.isfinite(np.asarray(loss)).all() and (delta>0).all() and (levels>0).all()
        event=np.asarray(tr[5])
        hits=[]
        for demand in spec['demands']:
            h=CODES[demand['skill']]
            g=GOALS.index(demand['goal'])
            match=bonus[:,h,g]!=0
            hits.append(dict(steps=int(acts[:,match,h].sum()),events=int((event[:demand['due'],match,h,g]>0).sum())))
        hist.append(dict(batch=t,panel=digest(x.tolist()),random_key=k,steps=B*T,
                    policy_l2=delta.tolist(),active=levels.tolist(),cost=np.asarray(loss).tolist(),support=support,hits=hits,win=int((times(tr)[:,8]<=T).sum())))
    np.savez(d/(key+'.npz'),*map(np.asarray,pack(w,state)[0]))
    table,acts=bank(st,w,dev)
    card=score_route(table,dev)
    np.savez_compressed(d/(key+'_dev.npz'),times=table,actions=acts)
    save_json(dest,dict(parent=parent,origin=(load(d/(parent+'.json'))['sha'] if r else None),round=r,sha=sha(d/(key+'.npz')),dev_sha=sha(d/(key+'_dev.npz')),ledger=hist,spec=spec,card=card,best=card['best']))
    print(s,key,card['best_total'],card['best'],hist[-1]['active'],flush=True)
if __name__=='__main__':
    assert jax.default_backend()=='gpu'
    print('GPU',jax.devices(),time.time(),flush=True)
    st=template()
    dev=np.load(OUT/'dev.npy')
    for item in sys.argv[2:]:
        for s in SEEDS[int(sys.argv[1])::4]:
            train(st,s,item[:-1],int(item[-1]),dev)
    print('complete',time.time(),flush=True)
