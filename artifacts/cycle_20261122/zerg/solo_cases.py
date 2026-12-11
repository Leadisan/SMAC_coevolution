"""Measure real lone-survivor skills in development endings, including unwinnable and no-differing-action cases."""
from native_branches import *
from warmpool import engine
from macros import bind,perform
from cycle_policy import *
from forecast import Policy
class SoloPulse:
 def __init__(self,base,mode):self.base=base;self.mode=mode;self.t=0;self.roles=None
 def act(self,s,old):
    original,log=self.base.act(s,None);self.t+=1;aa={a:u for a,u in s['allies'].items() if u['alive']};en=s['visible_enemies']
    if self.t>4 or len(aa)!=1 or not en:return original,log
    a,u=next(iter(aa.items()));j=index(a);r=s['relations'][a];e=min(en,key=lambda f:(en[f]['health']/(DAMAGE[typ(u)]+.1))+.35*r[f]['distance']);q=xy(en[e]);out=original.copy()
    if self.mode=='bind':
        if self.roles is None:self.roles=bind(s,'duel')
        if self.roles:out,_=perform(s,out,'duel',self.roles,self.t-1)
    elif self.mode=='close':
        if r[e]['smac_attack_available']:out[j]=attack(e)
        elif typ(u)==HYDRA and r[e]['in_weapon_range'] is True:out[j]=1
        else:out[j]=toward(s,a,q)
    elif self.mode=='auto':
        if r[e]['smac_attack_available']:out[j]=attack(e)
        elif r[e]['distance']< (7.4 if typ(u)==HYDRA else 5.4):out[j]=1
        else:out[j]=toward(s,a,q)
    return out,log
def scene(job):
 s,i,t=job;dest=HOME/'solo_trials'/s/f'{i:03d}.json'
 if dest.exists():return
 if not flags.FLAGS.is_parsed():flags.FLAGS(['solo'])
 m=env.read(HOME/(s+'.json'));ep=m['episodes'][i];cfg=copy.deepcopy(m['env_args']);cfg['seed']=ep['sc2_seed'];tr=trace(s,'forecast',i);initial=None;cases={}
 for mode in ('original','bind','auto','close'):
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);w=env.ReplayableEnv(copy.deepcopy(cfg))
    try:
        w.reset_record(ep);w.env.scenario_brief=env.public_brief(cfg);dd=w._controller.data();mm=(Policy('forecast'),0,{},{},{},None);parts=[]
        for k in range(t):
            state=observe(w,dd,mm);ac,_=mm[0].act(state,None);assert ac==tr[k][3];parts.append((state_id(w),ac));mm,end,_=fire(w,mm,state,ac);assert not end
        parts.append(state_id(w));key=sig(parts)
        if initial is None:initial=key
        else:assert initial==key
        if mode!='original':mm=(SoloPulse(mm[0],mode),*mm[1:])
        outcome=continuation(w,dd,mm,window=200);cases[mode]=outcome
    finally:w.close()
 dest.parent.mkdir(parents=True,exist_ok=True);put(dest,dict(seed=ep['sc2_seed'],i=i,t=t,prefix=initial,own=tr[t][1],enemy=tr[t][2],trials=cases))
def worker(chunk):
 j,work=chunk
 with (HOME/'slots'/str((j*7+1)%15)).open('a') as f:
    fcntl.flock(f,fcntl.LOCK_EX)
    with engine():
        for game in work:scene(game)
if __name__=='__main__':
 assert Policy.__module__=='forecast'
 from data import get
 jobs=[]
 for s in ['refine','dev']:
    for i in sorted(get(s,'forecast')):
        tr=trace(s,'forecast',i);t=next((r[0] for r in tr if len(r[1])==1 and r[2] and len(r[2])<=2 and r[0]<=len(tr)-3 and min(dist(next(iter(r[1].values()))[1],v[1]) for v in r[2].values())<8),None)
        if t is not None:jobs.append((s,i,t))
 with ProcessPoolExecutor(3) as ex:list(ex.map(worker,[(j//3,jobs[j:j+3]) for j in range(0,len(jobs),3)]))
