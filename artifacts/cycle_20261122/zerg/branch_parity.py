"""Repeat changed-action quickload trials from a fresh, seeded CreateGame, including every observed win flip."""
from native_branches import *
from warmpool import engine
def check(tup):
    p,ids=tup;r0=env.read(p);s='train';i=r0['idx'];t=r0['t'];m=env.read(HOME/'train.json');ep=m['episodes'][i];cfg=copy.deepcopy(m['env_args']);cfg['seed']=ep['sc2_seed'];tr=trace(s,'forecast',i);res=[]
    if not flags.FLAGS.is_parsed():flags.FLAGS(['parity'])
    for id0 in ids:
        o=r0['options'][id0];random.seed(cfg['seed']);np.random.seed(cfg['seed']);w=env.ReplayableEnv(copy.deepcopy(cfg))
        try:
            w.reset_record(ep);w.env.scenario_brief=env.public_brief(cfg);dd=w._controller.data();mm=(Policy('forecast'),0,{},{},{},None)
            for j in range(t):
                ss=observe(w,dd,mm);ac,_=mm[0].act(ss,None);assert ac==tr[j][3];mm,end,_=fire(w,mm,ss,ac);assert not end
            fresh=continuation(w,dd,mm,first=o['a']);v=o['v'];same=fresh==v
            res.append(dict(seed=r0['seed'],idx=i,t=t,mode=o['option'],matched=same,changed_turnover=v['out']!=r0['reference']['out'],reused=v['out'],fresh=fresh['out'],local_after8_pair=[v['h8'],fresh['h8']]))
        finally:w.close()
    return res
def worker(job):
 i,paths=job
 with (HOME/'slots'/str((i*5+3)%15)).open('a') as f:
    fcntl.flock(f,fcntl.LOCK_EX)
    with engine():return [a for p in paths for a in check(p)]
if __name__=='__main__':
 chosen=[]
 for p in sorted((HOME/'branches/train').glob('*/*.json')):
    v=env.read(p)
    if v.get('acquired')!='verified_quickload':continue
    ids=[k for k,o in enumerate(v['options']) if o['v']['out']!=v['reference']['out'] or (v['idx']*31+v['t']*7+k*13)%11==0]
    if ids:chosen.append([p,ids])
 with ProcessPoolExecutor(3) as ex:
    data=[z for batch in ex.map(worker,[(i//4,chosen[i:i+4]) for i in range(0,len(chosen),4)]) for z in batch]
 put(HOME/'branch_fresh_parity.json',dict(n=len(data),exact=sum(z['matched'] for z in data),trials=data))
