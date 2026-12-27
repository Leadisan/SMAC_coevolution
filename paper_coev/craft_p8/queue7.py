from choices import *
import sys,time
def done(i,k):return (root(i)/(k+'.json')).is_file()
def planned(i,k):return (root(i)/'plans'/(k+'.json')).is_file()
def ready(s,arm,r,k):
    if not done(s,key(arm,r-1)):return False
    if arm in ['ppo','stats'] or (arm=='f00' and r==3):return True
    return planned(s,node(arm,r))
def gpu(g):
    from train7 import train,template,jax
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

if __name__=="__main__":gpu(int(sys.argv[1]))
