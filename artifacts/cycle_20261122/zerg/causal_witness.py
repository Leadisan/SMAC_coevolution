"""Attribute development endgame result changes by isolating the first actual joint action and its actor subsets."""
from native_branches import *
from warmpool import engine
from data import get
from itertools import combinations
def witness(job):
 split,i=job;arm='trained_end_17';a=trace(split,'forecast',i);b=trace(split,arm,i);refgame=get(split,'forecast')[i];candgame=get(split,arm)[i];p=HOME/'causal'/split/f'{i:03d}.json'
 if p.exists():return
 t=next((k for k,(x,y) in enumerate(zip(a,b)) if x[3]!=y[3]),None)
 if t is None:return
 assert all(x[1:4]==y[1:4] for x,y in zip(a[:t],b[:t])) and a[t][1:3]==b[t][1:3]
 la,lb=a[t][3],b[t][3];ids=[j for j,(x,y) in enumerate(zip(la,lb)) if x!=y];subsets=[(),*((j,) for j in ids),*(combinations(ids,2) if len(ids)>=2 else []),tuple(ids)];subsets=list(dict.fromkeys(subsets))
 if not flags.FLAGS.is_parsed():flags.FLAGS(['attribution'])
 m=env.read(HOME/(split+'.json'));ep=m['episodes'][i];cfg=copy.deepcopy(m['env_args']);cfg['seed']=ep['sc2_seed'];expected=None;cases=[]
 for group in subsets:
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);w=env.ReplayableEnv(copy.deepcopy(cfg))
    try:
        w.reset_record(ep);w.env.scenario_brief=env.public_brief(cfg);dd=w._controller.data();mm=(Policy('forecast'),0,{},{},{},None);parts=[]
        for k in range(t):
            ss=observe(w,dd,mm);act,_=mm[0].act(ss,None);assert act==a[k][3];parts.append([state_id(w),act]);mm,end,_=fire(w,mm,ss,act);assert not end
        parts.append(state_id(w));px=sig(parts)
        if expected is None:expected=px
        else:assert expected==px
        x=la.copy()
        for j in group:x[j]=lb[j]
        result=continuation(w,dd,mm,first=x,window=200)
        if not group:assert result['out']==refgame['outcome']
        cases.append(dict(changed_actors=group,actions=x,out=result))
    finally:w.close()
 p.parent.mkdir(parents=True,exist_ok=True);put(p,dict(seed=ep['sc2_seed'],idx=i,first=t,prefix=expected,original_terminal=refgame['outcome'],ongoing_learned_terminal=candgame['outcome'],branches=cases))
def worker(job):
 j,args=job
 with (HOME/'slots'/str((j*7+11)%15)).open('a') as f:
    fcntl.flock(f,fcntl.LOCK_EX)
    with engine():
        for z in args:witness(z)
if __name__=='__main__':
 jobs=[]
 for s in ('dev','blinddev','refine'):
    x=get(s,'forecast');y=get(s,'trained_end_17');jobs += [(s,i) for i in sorted(set(x)&set(y)) if x[i]['outcome']!=y[i]['outcome']]
 if jobs:
    with ProcessPoolExecutor(2) as pool:list(pool.map(worker,[(i//3,jobs[i:i+3]) for i in range(0,len(jobs),3)]))
