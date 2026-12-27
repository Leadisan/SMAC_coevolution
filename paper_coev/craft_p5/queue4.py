from choices import *
import sys,time
def done(s,k):return (root(s)/(k+'.json')).is_file()
def planned(s,k):return (root(s)/'plans'/(k+'.json')).is_file()
def jobs():
    for arm in ARMS+DIAG:
        for r in range(1,4):
            if key(arm,r)!=arm+str(r) or arm in DIAG and r>1:continue
            yield arm,r
def gpu(g):
    from train4 import train,template,jax
    assert jax.default_backend()=='gpu'
    print(jax.devices(),time.time(),flush=True)
    env=template()
    dev=np.load(W/'dev.npy')
    teams=[i for s in PAIRS[g::4] for i in [s,s+100]]
    work=[(s,arm,r)for arm,r in jobs() for s in teams]
    def ready(s,arm,r):
        if not done(s,key(arm,r-1)):return False
        if not all(planned(i,'rank') for i in (s,other(s))):return False
        if arm in DIAG or arm in ['stats','ppo']:return True
        if arm in ['matched','cross']:return planned(sibling(s,arm),key('full',r))
        if arm=='open':return planned(s,'open3')
        return planned(s,key(arm,r))
    priority=['full','open','late','ppo','stats']+DIAG+['cross','matched']
    t=time.time()
    while True:
        pending=[v for v in work if not done(v[0],key(v[1],v[2]))]
        if not pending:break
        if time.time()-t>14400:raise TimeoutError(pending)
        feasible=[v for v in pending if ready(*v)]
        if not feasible:
            time.sleep(2)
            continue
        s,arm,r=min(feasible,key=lambda v:(priority.index(v[1]),v[2]))
        train(env,s,arm,r,dev)
    print('complete',time.time(),flush=True)
def coach():
    from coach5 import ask,rank,concurrent
    tasks=[(s,'rank')for s in PAIRS]+[(s,k)for k in ['pre','full2','late3','full3']for s in SEEDS]
    t=time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        active={}
        while tasks or active:
            for v,f in list(active.items()):
                if f.done():
                    f.result()
                    del active[v]
            if time.time()-t>14400:raise TimeoutError(tasks)
            for s,k in tasks.copy():
                if len(active)>=16:break
                if k in ('pre','rank'):ok=all(planned(i,'open1') for i in (s,other(s)))
                else:ok=done(s,key(k[:-1],int(k[-1])-1))
                if not ok:continue
                tasks.remove((s,k))
                if k=='rank':
                    if all(planned(i,'rank')for i in (s,other(s))):continue
                    active[s,k]=pool.submit(rank,s)
                else:
                    if planned(s,'open3' if k=='pre'else k):continue
                    active[s,k]=pool.submit(ask,s,k)
            time.sleep(2)
    print('complete',time.time(),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='coach':coach()
    else:gpu(int(sys.argv[1]))
