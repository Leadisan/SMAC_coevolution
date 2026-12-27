from data2 import sample,sha,load,digest,save_json,np,Path,json,B
V=Path(__file__).resolve().parent
W=V.parents[1]/'runs/bicoskill_p9/craft'
SEEDS=list(range(32101,32113))
def parent(s):return s
def root(s):return W/str(s)
T=18
ACT='wait left right up down do askW askI giveW forge giveM upgrade'.split()
NATIVE=[0,1,2,3,4,5,45,47,52,16,53,12]
NAMES=('ty tx ly lx fy fx my mx dt dl df dm faceT faceL faceF faceM near wood iron fw mi cut win reqW reqI '
       'wdir fdir mdir wleft wright wup wdown fleft fright fup fdown mleft mright mup mdown '
       'uy ux by bx db bench mw pick reqM fc slowF slowM reserve fReady mMove wQty mwQty').split()
assert len(NAMES)==57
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
    k=135000000+parent(s)*100+t
    return equip(layouts(np.random.default_rng(k).choice(ids,B,replace=False),k+58463),0)

def split():
    prev=W.parents[1]/'craft_coop_p8'
    ids=np.load(prev/'train_ids.npy')
    used=np.unique(np.concatenate([np.random.default_rng(95000000+s*100+t).choice(ids,B,replace=False) for s in [30201,30202] for t in range(41)]))
    pool=np.setdiff1d(ids,used)
    ev=np.random.default_rng(3210222).permutation(pool)[:3*B]
    assert len(np.unique(ev))==3*B
    np.save(W/'eval_ids.npy',ev)
    np.save(W/'train_ids.npy',np.setdiff1d(ids,ev))
    for tag,x,k in [('dev',ev[:B],1116),('test',ev[B:],1117)]:
        a=layouts(x,k)
        np.save(W/(tag+'.npy'),a)
    np.save(W/'ood.npy',equip(a,np.random.default_rng(322888).permutation(np.tile([1,2,3,4],len(a)//4))))
if __name__=='__main__':split()
