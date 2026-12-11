"""Check whether a new seeded CreateGame in the same engine matches the original entire held-in trace."""
from native_branches import *
from pysc2 import run_configs
from pysc2.run_configs.platforms import Linux
from bridge.environment import ReplayableEnv
import time
def check():
 if not flags.FLAGS.is_parsed():flags.FLAGS(['warm'])
 m=env.read(HOME/'train.json');raw_start=Linux.start;proc=[None];times=[]
 def start(obj,*args,**kw):
    if proc[0] is None:proc[0]=raw_start(obj,*args,**kw)
    return proc[0]
 Linux.start=start
 try:
    for idx in (10,3,6,10,4):
        t0=time.perf_counter();ep=m['episodes'][idx];cfg=copy.deepcopy(m['env_args']);cfg['seed']=ep['sc2_seed'];random.seed(cfg['seed']);np.random.seed(cfg['seed'])
        v=ReplayableEnv(cfg);v.reset_record(ep);v.env.scenario_brief=env.public_brief(cfg);d=v._controller.data();baseline=trace('train','forecast',idx);mem=(Policy('forecast'),0,{},{},{},None);drift=None
        started=time.perf_counter()
        for i,row in enumerate(baseline):
            s=observe(v,d,mem);act,_=mem[0].act(s,None)
            thin=lambda u:[u['unit_type_id'],u['position'],u['health'],u.get('weapon_cooldown_loops')]
            al={a:thin(u) for a,u in s['allies'].items() if u['alive']};ee={e:thin(u) for e,u in s['visible_enemies'].items()}
            if [al,ee,act]!=row[1:4]:drift=i;break
            mem,end,info=fire(v,mem,s,act)
            if end:assert i==len(baseline)-1
        lat=time.perf_counter()-t0
        times.append(dict(idx=idx,exact=drift is None,first_drift=drift,launch=started-t0,total=lat))
        print(times[-1],flush=True)
        v.env._sc2_proc=None
 finally:
    Linux.start=raw_start
    if proc[0] is not None:proc[0].close()
 put(HOME/'warm_validation.json',times)
if __name__=='__main__':
 with (HOME/'slots'/'7').open('a') as f:fcntl.flock(f,fcntl.LOCK_EX);check()
