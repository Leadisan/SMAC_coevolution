from choices import *
import sys,time
def done(i,k):return (root(i)/(k+'.json')).is_file()
def planned(i,k):return (root(i)/'plans'/(k+'.json')).is_file()
def ready(s,arm,r,k):
    if not done(s,key(arm,r-1)):return False
    if arm in ['ppo','stats']:return True
    if arm in REPLAY:s,arm=replay_source(s,arm)
    return planned(s,key(arm,r))
def gpu(g):
    from train4 import train,template,jax
    assert jax.default_backend()=='gpu'
    st=template()
    print(jax.devices(),time.time(),flush=True)
    dev=np.load(W/'dev.npy')
    teams=[i for s in PAIRS[g::4] for i in (s,s+100)]
    tasks=[(s,arm,r,k)for arm,r,k in jobs()for s in teams]
    start=time.time()
    while tasks:
        if time.time()-start>18000:raise TimeoutError(tasks)
        tasks=[t for t in tasks if not done(t[0],t[-1])]
        feasible=[t for t in tasks if ready(*t)]
        if not feasible:time.sleep(2);continue
        s,arm,r,k=min(feasible,key=lambda t:(0 if t[1] in PLAN else 1,t[2]))
        train(st,s,arm,r,dev)
    print('complete',time.time(),flush=True)
def coach():
    from upper4 import ask,concurrent,source,visible
    todo=[]
    rng=np.random.default_rng(261519)
    for r in (1,2,3):
        stage=[(s,a,t,k)for a,t,k in jobs(PLAN) if t==r for s in SEEDS]
        rng.shuffle(stage)
        todo+=stage
    start=time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
        active={}
        while todo or active:
            for task,f in list(active.items()):
                if f.done():f.result();del active[task]
            if time.time()-start>18000:raise TimeoutError(todo)
            for task in todo.copy():
                if len(active)>=24:break
                s,a,r,k=task
                if planned(s,k):todo.remove(task);continue
                if not done(s,key(a,r-1)):continue
                if not all(done(*source(s,a,t))for t in range(visible(a,r)+1)):continue
                todo.remove(task)
                active[task]=pool.submit(ask,s,a,r)
            time.sleep(2)
    print('complete',time.time(),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='coach':coach()
    else:gpu(int(sys.argv[1]))
