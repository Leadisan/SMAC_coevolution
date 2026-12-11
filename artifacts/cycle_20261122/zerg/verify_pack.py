from native_branches import *
from warmpool import engine
from salvo import Salvo
from frozen.r1.policy import Salvo as Frozen
def probe(i):
 if not flags.FLAGS.is_parsed():flags.FLAGS(['packing'])
 m=env.read(HOME/'train.json');ep=m['episodes'][i];cfg=copy.deepcopy(m['env_args']);cfg['seed']=ep['sc2_seed'];random.seed(cfg['seed']);np.random.seed(cfg['seed'])
 v=env.ReplayableEnv(cfg)
 try:
    v.reset_record(ep);v.env.scenario_brief=env.public_brief(cfg);d=v._controller.data();mem=(Policy('forecast'),0,{},{},{},None);a=Salvo('salvo_edge_17');b=Frozen('salvo_edge_17')
    for t in range(200):
        s=observe(v,d,mem);x,l=a.act(s,None);y,k=b.act(s,None);assert x==y and l==k,(i,t);mem,end,info=fire(v,mem,s,x)
        if end:return dict(i=i,steps=t+1,action_and_controller_log_equal=True)
 finally:v.close()
if __name__=='__main__':
 with (HOME/'slots'/'14').open('a') as f:
    fcntl.flock(f,fcntl.LOCK_EX)
    with engine():out=[probe(i) for i in (0,2,3,8)]
 put(HOME/'frozen_pack_parity.json',out);print(out)
