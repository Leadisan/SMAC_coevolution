from data2 import sample,sha,load,digest,save_json,np,Path,json,B
V=Path(__file__).resolve().parent
W=V.parent/'runs/craft_coop_p6'
PAIRS=list(range(26101,26117))
SEEDS=[s+a for s in PAIRS for a in (0,100)]
def parent(s):return s if s in PAIRS else s-100
def other(s):return parent(s)+(100 if s in PAIRS else 0)
T=18
ACT='wait left right up down do askW askI giveW forge giveM upgrade'.split()
NATIVE=[0,1,2,3,4,5,45,47,52,16,53,12]
NAMES=('ty tx ly lx fy fx my mx dt dl df dm faceT faceL faceF faceM near wood iron fw mi cut win reqW reqI '
       'wdir fdir mdir wleft wright wup wdown fleft fright fup fdown mleft mright mup mdown '
       'uy ux by bx db bench mw pick reqM fc slowF slowM reserve fReady mMove wQty mwQty').split()
assert len(NAMES)==57
FACTOR=['f00','f01','f10','f11']
PLAN=FACTOR+['foreign']
REPLAY=['m00','m01','m10','m11','otherstage','twin']
ARMS=PLAN+REPLAY+['ppo','stats']
def root(s):return W/str(s)
def key(arm,r):
    if r==0:return 'base'
    if arm in PLAN:
        if r==1:return 'init1'
        if r==2 and arm in FACTOR:return arm[:2]+'2'
    if arm[:1]=='m':
        if r==1:return 'mstart1'
        if r==2:return arm[:2]+'2'
    return arm+str(r)
def steps(r):return range(32+(r-1)*3,32+r*3)
def profile(s):return 0
def donor(s):
    return PAIRS[(PAIRS.index(parent(s))+1)%len(PAIRS)]+s-parent(s)
def replay_source(s,arm):
    if arm=='twin':return other(s),'f11'
    if arm=='otherstage':return other(donor(s)),'f11'
    return donor(s),'f'+arm[1:]
def jobs(arms=ARMS):
    seen=set()
    for r in (1,2,3):
        for arm in arms:
            k=key(arm,r)
            if k not in seen:
                seen.add(k)
                yield arm,r,k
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
    k=80000000+parent(s)*100+t
    return equip(layouts(np.random.default_rng(k).choice(ids,B,replace=False),k+58463),profile(s))
def split():
    p=W.parent/'craft_coop_p5'
    ids=np.load(p/'train_ids.npy')
    used=set()
    for s in range(25101,25117):
        for t in range(51):
            used.update(np.random.default_rng(70000000+s*100+t).choice(ids,B,replace=False))
    pool=np.setdiff1d(ids,list(used))
    ev=np.random.default_rng(261123).permutation(pool)[:5120]
    assert len(np.unique(ev))==5120
    np.save(W/'eval_ids.npy',ev)
    np.save(W/'train_ids.npy',np.setdiff1d(ids,ev))
    for tag,x,k in [('probe',ev[:B],915),('dev',ev[B:2*B],916),('confirm',ev[2*B:3*B],918),('test',ev[3*B:],917)]:
        a=layouts(x,k)
        np.save(W/(tag+'.npy'),a)
        print(tag,a.shape)
    np.save(W/'ood.npy',equip(a,np.random.default_rng(261888).permutation(np.tile([1,2,3,4],len(a)//4))))
if __name__=='__main__':split()
