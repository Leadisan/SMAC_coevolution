"""Raw health/order audit only after choosing the action from the public development policy."""
from native_branches import *
from warmpool import engine
def case(i,t,subsets):
 split='dev';x=trace(split,'forecast',i);y=trace(split,'trained_end_17',i)
 if not flags.FLAGS.is_parsed():flags.FLAGS(['health'])
 m=env.read(HOME/'dev.json');ep=m['episodes'][i];cfg=copy.deepcopy(m['env_args']);cfg['seed']=ep['sc2_seed'];out=[]
 def rawside(us):
    return {str(j):[round(float(u.health),4),round(float(u.weapon_cooldown),4),[round(u.pos.x,4),round(u.pos.y,4)]] for j,u in us.items()}
 for ids in subsets:
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);w=env.ReplayableEnv(copy.deepcopy(cfg))
    try:
        w.reset_record(ep);w.env.scenario_brief=env.public_brief(cfg);dd=w._controller.data();mm=(Policy('forecast'),0,{},{},{},None);history=[]
        for j in range(t+5):
            s=observe(w,dd,mm);ac,_=mm[0].act(s,None)
            if j<t:assert ac==x[j][3]
            if j==t:
                assert ac==x[t][3]
                for a in ids:ac[a]=y[t][3][a]
            if j>=t:history.append(dict(t=j,ally=rawside(w.agents),enemy=rawside(w.enemies),emitted=ac))
            mm,done,_=fire(w,mm,s,ac)
            if done:break
        out.append(dict(changed=ids,five_ticks=history))
    finally:w.close()
 return dict(seed=ep['sc2_seed'],t=t,branches=out)
if __name__=='__main__':
 with (HOME/'slots'/'5').open('a') as f:
    fcntl.flock(f,fcntl.LOCK_EX)
    with engine():rec=[case(24,9,[[],[2]]),case(32,8,[[],[3],[4],[3,4]])]
 put(HOME/'witness_native_health.json',rec)
