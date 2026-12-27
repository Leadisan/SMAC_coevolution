from upper7 import *
todo=[]
rng=np.random.default_rng(281409)
for r in [1,2,3]:
    stage=[(s,a,r)for a,t in calls()if t==r for s in SEEDS]
    rng.shuffle(stage);todo+=stage
start=time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=26)as pool:
    active={}
    while todo or active:
        assert time.time()-start<18000
        for task,f in list(active.items()):
            if f.done():f.result();del active[task]
        for task in todo.copy():
            if len(active)>=26:break
            s,a,r=task
            if not (root(s)/(key(a,r-1)+'.json')).exists():continue
            todo.remove(task)
            if (root(s)/'plans'/(node(a,r)+'.json')).exists():continue
            active[task]=pool.submit(ask,s,a,r)
        time.sleep(2)
print('complete',time.time(),flush=True)
