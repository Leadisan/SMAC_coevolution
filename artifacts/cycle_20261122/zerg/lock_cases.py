from macro_branches import *
from locking import traits,DurationPulse
def one(row):
 s='train';i=row['idx'];t=row['t'];dest=HOME/'lockbranches/train'/f'{i:03d}'/f'{t:03d}.json'
 if dest.exists():return
 ref=row['reference'];r4=next((z for z in row['options'] if z['mode']=='release'),None)
 if r4 is None:return
 if not flags.FLAGS.is_parsed():flags.FLAGS(['lock'])
 m=env.read(HOME/'train.json');ep=m['episodes'][i];cfg=copy.deepcopy(m['env_args']);cfg['seed']=ep['sc2_seed'];tr=trace(s,'forecast',i);observations=[]
 for n in (0,1,3):
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);w=env.ReplayableEnv(copy.deepcopy(cfg))
    try:
        w.reset_record(ep);w.env.scenario_brief=env.public_brief(cfg);dd=w._controller.data();mm=(Policy('forecast'),0,{},{},{},None);arr=[]
        for j in range(t):
            s0=observe(w,dd,mm);ac,_=mm[0].act(s0,None);assert ac==tr[j][3];arr.append([state_id(w),ac]);mm,end,_=fire(w,mm,s0,ac);assert not end
        arr.append(state_id(w));assert sig(arr)==row['prefix'];ss=observe(w,dd,mm);act,_=copy.deepcopy(mm[0]).act(ss,None);role=r4['roles'];ft=traits(ss,act,role)
        if n==0:
            test=continuation(w,dd,mm,history=True);assert test==ref
        else:
            mm=(DurationPulse(mm[0],role,n,early=n==3),*mm[1:]);v=continuation(w,dd,mm);observations.append(dict(duration=n,v=v))
    finally:w.close()
 dest.parent.mkdir(exist_ok=True,parents=True);put(dest,dict(seed=row['seed'],idx=i,t=t,alive=row['alive'],roles=r4['roles'],features=ft,reference=ref,options=[*observations,dict(duration=4,v=r4['val'])]))
def worker(chunk):
 j,files=chunk
 with (HOME/'slots'/str((j*7+2)%15)).open('a') as f:
    fcntl.flock(f,fcntl.LOCK_EX)
    with engine():
        for path in files:one(env.read(path))
if __name__=='__main__':
 n=int(sys.argv[1]);nw=int(sys.argv[2]);seen=0
 for rep in range(1000):
    files=[p for p in sorted((HOME/'macrobranches/train').glob('*/*.json')) if any(z['mode']=='release' for z in env.read(p)['options']) and not (HOME/'lockbranches/train'/p.parent.name/p.name).exists()]
    if files:
        files=files[:n-seen]
        with ProcessPoolExecutor(nw) as pool:list(pool.map(worker,[(i//3+rep*nw,files[i:i+3]) for i in range(0,len(files),3)]))
        seen+=len(files)
    if seen>=n or len(list((HOME/'macrobranches/train').glob('*/*.json')))>=149 and not files:break
    if not files:time.sleep(6)
