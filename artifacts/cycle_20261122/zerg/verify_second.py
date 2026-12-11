from native_branches import *
from warmpool import engine
from frozen.r2 import controller
from cycle_policy import make
CAND=['clean_end_17','finish_weak_17','finish_ready_17','finish_last_17']
def check(i):
 if not flags.FLAGS.is_parsed():flags.FLAGS(['r2parity'])
 m=env.read(HOME/'train.json');ep=m['episodes'][i];cfg=copy.deepcopy(m['env_args']);cfg['seed']=ep['sc2_seed'];random.seed(cfg['seed']);np.random.seed(cfg['seed']);v=env.ReplayableEnv(cfg)
 try:
    v.reset_record(ep);v.env.scenario_brief=env.public_brief(cfg);d=v._controller.data();mem=(Policy('forecast'),0,{},{},{},None);logic={n:(make(n),controller(n)) for n in CAND};chg=Counter()
    for t in range(200):
        ss=observe(v,d,mem);baseline,lg=mem[0].act(ss,None)
        for n,(a,b) in logic.items():
            ax=a.act(ss,None);bx=b.act(ss,None);assert ax==bx,(n,i,t);chg[n]+=int(ax[0]!=baseline)
        mem,end,_=fire(v,mem,ss,baseline)
        if end:return dict(index=i,n=t+1,changed_from_baseline=chg)
 finally:v.close()
if __name__=='__main__':
 from collections import Counter
 with (HOME/'slots'/'0').open('a') as f:
    fcntl.flock(f,fcntl.LOCK_EX)
    with engine():rows=[check(i) for i in (0,1,2,3,18,35)]
 put(HOME/'second_pack_parity.json',rows)
