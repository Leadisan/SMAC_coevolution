from data2 import sample,sha,load,digest,save_json,np,Path,json,B
V=Path(__file__).resolve().parent
W=V.parent/'runs/craft_coop_p4'
SEEDS=list(range(24101,24117))
T=18
ACT='wait left right up down do askW askI giveW forge giveM upgrade'.split()
NATIVE=[0,1,2,3,4,5,45,47,52,16,53,12]
NAMES=('ty tx ly lx fy fx my mx dt dl df dm faceT faceL faceF faceM near wood iron fw mi cut win reqW reqI '
       'wdir fdir mdir wleft wright wup wdown fleft fright fup fdown mleft mright mup mdown '
       'uy ux by bx db bench mw pick reqM fc slowF slowM reserve fReady mMove wQty mwQty').split()
assert len(NAMES)==57
ARMS=['open','full','ppo','stats','late','yoked','matched']
def root(s):return W/str(s)
def key(arm,r):
    if r==0:return 'base'
    if r==1 and arm in ('full','late'):arm='open'
    if arm=='late' and r<4:arm='open'
    return arm+str(r)
def steps(r):return range(4) if not r else range(4+(r-1)*4,4+r*4)
def profile(s):return [0,3,5,6][(s-24101)%4]
def sibling(s,arm):
    i=SEEDS.index(s)
    return SEEDS[(i+(4 if arm=='matched' else 1))%16]
def equip(x,p):
    y=x.copy()
    y[:,5,0]=p
    return y
def layouts(ids,k):
    x=sample(ids,k)
    # Place a furnace in a distinct unoccupied square adjacent to the table.
    a=x[:,0,:2]
    wall=np.eye(2,dtype=np.int32)[abs(a).argmax(1)]*np.sign(a)
    offsets=np.int32([[0,1],[1,0],[-1,0],[0,-1]])
    z=a[:,None]+offsets
    ok=(abs(z).max(2)<=4)&(abs(z).sum(2)>0)&(z!=wall[:,None]).any(2)&(z!=x[:,3,None,:2]).any(2)
    assert ok.any(1).all()
    v=z[np.arange(len(x)),(np.random.default_rng(k+119).random(ok.shape)*ok).argmax(1)]
    return np.concatenate([x,np.c_[v,0*v][:,None],np.zeros_like(x[:,:1])],1)
def array(s,t):
    ids=np.load(W/'train_ids.npy')
    k=60000000+s*100+t
    return equip(layouts(np.random.default_rng(k).choice(ids,B,replace=False),k+58463),profile(s))
def split():
    p=W.parent/'craft_coop_p3'
    ids=np.load(p/'train_ids.npy')
    used=set()
    for s in list(range(23101,23117))+list(range(7100,7104)):
        for t in range(32):
            used.update(np.random.default_rng(50000000+s*100+t).choice(ids,B,replace=False))
    pool=np.setdiff1d(ids,list(used))
    ev=np.random.default_rng(241123).permutation(pool)[:4096]
    assert len(np.unique(ev))==4096
    np.save(W/'eval_ids.npy',ev)
    np.save(W/'train_ids.npy',np.setdiff1d(ids,ev))
    for tag,x,k in [('pilot',ev[:B],715),('dev',ev[B:2*B],716),('test',ev[2*B:],717)]:
        a=layouts(x,k)
        np.save(W/(tag+'.npy'),a)
        print(tag,a.shape)
    np.save(W/'ood.npy',equip(a,np.random.default_rng(241888).permutation(np.tile([1,2,4,7],len(a)//4))))
if __name__=='__main__':split()
