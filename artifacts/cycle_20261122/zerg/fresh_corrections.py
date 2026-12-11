"""Keep quickload data as a negative engineering record. Recompute each alternate from a new independent CreateGame."""
from macro_branches import *
from warmpool import engine
def actual(path,category):
    row=env.read(path);s='train';idx=row['idx'];t=row['t'];dest=HOME/'repaired'/category/'train'/f'{idx:03d}'/f'{t:03d}.json'
    if dest.exists():return
    if not flags.FLAGS.is_parsed():flags.FLAGS(['correction'])
    m=env.read(HOME/'train.json');ep=m['episodes'][idx];cfg=copy.deepcopy(m['env_args']);cfg['seed']=ep['sc2_seed'];tr=trace(s,'forecast',idx);expected=None
    def at(override):
        nonlocal expected
        random.seed(cfg['seed']);np.random.seed(cfg['seed']);w=env.ReplayableEnv(copy.deepcopy(cfg))
        try:
            w.reset_record(ep);w.env.scenario_brief=env.public_brief(cfg);dd=w._controller.data();mm=(Policy('forecast'),0,{},{},{},None);parts=[]
            for j in range(t):
                ss=observe(w,dd,mm);aa,_=mm[0].act(ss,None);assert aa==tr[j][3];parts.append((state_id(w),aa));mm,end,_=fire(w,mm,ss,aa);assert not end
            parts.append(state_id(w));key=sig(parts)
            if expected is None:expected=key
            else:assert key==expected
            if override is None:return continuation(w,dd,mm,history=True)
            if category=='branches':return continuation(w,dd,mm,first=override['a'])
            mm=(Pulse(mm[0],override['mode'],override['roles']),*mm[1:]);return continuation(w,dd,mm)
        finally:w.close()
    reference=at(None);assert reference==row['reference'],('original compare',idx,t)
    opts=[];ab=[]
    for o in row['options']:
        old=o['v'] if category=='branches' else o['val'];fresh=at(o);new=dict(o);new['v' if category=='branches' else 'val']=fresh;opts.append(new);ab.append([old['out'],fresh['out'],old['h8'],fresh['h8']])
    row['options']=opts;row['comparison_to_archived_quickload']=ab
    if category=='branches':row['acquired']='fresh_native'
    else:row['source']='fresh_seeded_CreateGame'
    row['correction']='reconstructed_every_action_from_initial_seed';dest.parent.mkdir(parents=True,exist_ok=True);put(dest,row)
def worker(chunk):
 j,jobs=chunk
 with (HOME/'slots'/str((j*7+6)%15)).open('a') as f:
    fcntl.flock(f,fcntl.LOCK_EX)
    with engine():
        for p,cat in jobs:actual(p,cat)
if __name__=='__main__':
 jobs=[]
 for cat in ('macrobranches','branches'):
    for p in sorted((HOME/cat/'train').glob('*/*.json')):
        row=env.read(p)
        if row.get('source',row.get('acquired'))=='verified_quickload':jobs.append((p,cat))
 with ProcessPoolExecutor(5) as pool:list(pool.map(worker,[(k//2,jobs[k:k+2]) for k in range(0,len(jobs),2)]))
