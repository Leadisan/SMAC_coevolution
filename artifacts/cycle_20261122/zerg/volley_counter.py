"""Fresh seeded episodes at the first actual divergence of the candidate; compare continue, one tick and four."""
from native_branches import *
from warmpool import engine
from volley_pulse import Pulse,_f
from salvo import Salvo
from data import get
def one(job):
 s,i=job;p=HOME/'volleybranches'/s/f'{i:03d}.json'
 if p.exists():return
 x=trace(s,'forecast',i);y=trace(s,'salvo_edge_17',i);ev=next((r[0] for r,v in zip(x,y) if r[3]!=v[3]),None)
 if ev is None:return
 assert all(r[1:4]==v[1:4] for r,v in zip(x[:ev],y[:ev])) and x[ev][1:3]==y[ev][1:3]
 if not flags.FLAGS.is_parsed():flags.FLAGS(['volley'])
 m=env.read(HOME/(s+'.json'));ep=m['episodes'][i];cfg=copy.deepcopy(m['env_args']);cfg['seed']=ep['sc2_seed'];options=[];aa=None;ref=None
 for dur in (0,1,4):
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);w=env.ReplayableEnv(copy.deepcopy(cfg))
    try:
        w.reset_record(ep);w.env.scenario_brief=env.public_brief(cfg);dd=w._controller.data();actor=Pulse('pulse_'+('one' if dur==1 else 'four')+'_17');mm=(actor,0,{},{},{},None);keys=[]
        for j in range(ev):
            ss=observe(w,dd,mm);ac,_=actor.act(ss,None);assert ac==x[j][3];keys.append((state_id(w),ac));mm,end,_=fire(w,mm,ss,ac);assert not end
        keys.append(state_id(w));prefix=sig(keys)
        ss=observe(w,dd,mm);base,_=copy.deepcopy(actor.base).act(ss,None);candidate,cl=copy.deepcopy(actor.cand,{id(actor.cand.model):actor.cand.model}).act(ss,None);assert base==x[ev][3] and candidate==y[ev][3];ft=_f(ss,base,candidate,cl)
        if dur==0:
            aa=prefix;mm=(actor.base,*mm[1:]);ref=continuation(w,dd,mm,history=True);assert ref['out'] in (get(s,'forecast')[i]['outcome'],'censored')
        else:
            assert prefix==aa;v=continuation(w,dd,mm,history=False);options.append(dict(duration=dur,v=v))
    finally:w.close()
 p.parent.mkdir(exist_ok=True,parents=True);put(p,dict(seed=ep['sc2_seed'],idx=i,split=s,t=ev,prefix=aa,original=base,changed=candidate,features=ft,reference=ref,options=options))
def worker(chunk):
 i,jobs=chunk
 with (HOME/'slots'/str((i*7+4)%15)).open('a') as f:
    fcntl.flock(f,fcntl.LOCK_EX)
    with engine():
      for j in jobs:one(j)
if __name__=='__main__':
 jobs=[(s,i) for s in ('refine','blinddev') for i in sorted(set(get(s,'forecast'))&set(get(s,'salvo_edge_17')))]
 with ProcessPoolExecutor(5) as pool:list(pool.map(worker,[(k//3,jobs[k:k+3]) for k in range(0,len(jobs),3)]))
