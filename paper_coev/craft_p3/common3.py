from data2 import sample,sha,load,digest,save_json,contexts,np,Path,json,B,T
import data2
V=Path(__file__).resolve().parent
W=V.parent/'runs/craft_coop_p3'
SEEDS=list(range(23101,23117))
ACT='wait left right up down do askW askS give craft'.split()
NATIVE=[0,1,2,3,4,5,45,46,52,15]
agents=['warrior','forager','miner']
def root(s):return W/str(s)
def array(s,t):
    ids=np.load(W/'train_ids.npy')
    k=50000000+s*100+t
    return sample(np.random.default_rng(k).choice(ids,B,replace=False),k+58463)
def key(arm,r):
    if r==0:return 'base'
    if r==1 and arm in ('full','late','neutral'):arm='open'
    if arm=='late' and r<4:arm='open'
    return arm+str(r)
def split():
    ids=np.load(data2.OUT/'train_ids.npy')
    used=set()
    for s in data2.SEEDS+[101,102,103,104]:
        for t in range(10 if s>1000 else 14):
            used.update(np.random.default_rng(s*1000+t).choice(ids,B,replace=False))
    pool=np.setdiff1d(ids,list(used))
    for s in range(19101,19117):
        for p in [0,100,200]:
            for t in range(2 if not p else 4):
                used.update(np.random.default_rng(s*1000+p+t).choice(np.load(data2.P1/'train.npy'),B,replace=False))
    pool=np.setdiff1d(pool,list(used))
    print('fresh',len(pool))
    ev=np.random.default_rng(231123).permutation(pool)[:6144]
    assert len(ev)==len(np.unique(ev))==6144
    np.save(W/'eval_ids.npy',ev)
    np.save(W/'train_ids.npy',np.setdiff1d(ids,ev))
    for tag,x,k in [('pilot',ev[:B],451),('dev',ev[B:2*B],452),('test',ev[2*B:],453)]:
        arr=sample(x,k)
        np.save(W/(tag+'.npy'),arr)
        print(tag,arr.shape,np.bincount(contexts(arr)))
if __name__=='__main__':split()
ARMS=['open','full','ppo','stats','stats0','late','yoked']
def steps(r):return range(4) if not r else range(4+(r-1)*3,4+r*3)
def sibling(s):return SEEDS[(SEEDS.index(s)+1)%len(SEEDS)]
