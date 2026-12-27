"""Independent asynchronous workers. Each team's open curriculum is committed before it starts."""
import sys,time,os
from common4 import *
def done(s,k):return (root(s)/(k+'.json')).is_file()
def planned(s,k):return (root(s)/'plans'/(k+'.json')).is_file()
def gpu(g):
    from train4 import train,template,jax
    assert jax.default_backend()=='gpu'
    print(jax.devices(),time.time(),flush=True)
    env=template()
    dev=np.load(W/'dev.npy')
    teams=SEEDS[g::4]
    work=[(s,arm,r) for arm in ['base']+ARMS for r in ([0] if arm=='base' else ([4] if arm=='late' else range(2 if arm=='full' else 1,5))) for s in teams]
    def ready(s,arm,r):
        if r==0:return True
        if not done(s,key(arm,r-1)):return False
        if arm in ['stats','ppo']:return True
        if arm in ['matched','yoked']:return planned(sibling(s,arm),key('full',r))
        if arm=='open':return planned(s,'open4')
        return planned(s,key(arm,r))
    priority={'base':0,'full':1,'open':2,'late':3,'stats':4,'ppo':5,'matched':6,'yoked':7}
    start=time.time()
    while True:
        pending=[v for v in work if not done(v[0],key(v[1],v[2]))]
        if not pending:break
        if (W/'failed').exists():raise RuntimeError('peer failed')
        if time.time()-start>10800:raise TimeoutError(pending)
        feasible=[v for v in pending if ready(*v)]
        if not feasible:
            time.sleep(2)
            continue
        s,arm,r=min(feasible,key=lambda v:(priority[v[1]],v[2]))
        train(env,s,arm,r,dev)
    print('complete',time.time(),flush=True)
def coach():
    from upper4 import concurrent,ask
    tasks=[(s,arm,r)for s in SEEDS for arm in ('open','full','late') for r in range({'open':1,'full':2,'late':4}[arm],5)]
    start=time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        active={}
        while tasks or active:
            for v,f in list(active.items()):
                if f.done():
                    f.result()
                    del active[v]
            if (W/'failed').exists():raise RuntimeError('peer failed')
            if time.time()-start>10800:raise TimeoutError(tasks)
            for s,arm,r in tasks.copy():
                if len(active)>=16:break
                if arm=='open':
                    ok=done(s,'base') and (r==1 or planned(s,key(arm,r-1)))
                else:ok=done(s,key(arm,r-1))
                if not ok:continue
                tasks.remove((s,arm,r))
                if planned(s,key(arm,r)):continue
                active[s,arm,r]=pool.submit(ask,s,arm,r)
            time.sleep(2)
    print('complete',time.time(),flush=True)
if __name__=='__main__':
    try:
        if sys.argv[1]=='coach':coach()
        else:gpu(int(sys.argv[1]))
    except BaseException:
        (W/'failed').touch()
        raise
