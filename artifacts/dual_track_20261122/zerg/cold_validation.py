"""Fresh SC2 process for two solved developmental cases; compare with archived warm starts."""
import sys
sys.dont_write_bytecode=True
from run_dual import native,stock,factory,HERE
from audit_dual import load,save
from pysc2.run_configs.platforms import Linux
real_start=Linux.start
def cold_factory(name):
    return factory(name[5:]) if name.startswith('cold_') else factory(name)
if __name__=='__main__':
    stock.make_policy=cold_factory
    starts=[]
    def counting_start(obj,*args,**kwargs):
        proc=real_start(obj,*args,**kwargs)
        child=getattr(proc,'_proc',None)
        starts.append(getattr(child,'pid',None))
        return proc
    Linux.start=counting_start
    results=[]
    for i,arm in [(16,'forecast'),(23,'refined_both')]:
        dest='cold_'+arm
        native.native(('develop',dest,i))
        old,tr,p=load('develop',arm,i);new,tt,q=load('develop',dest,i)
        assert all(old[k]==new[k] for k in ['seed','initial','scenario','steps','outcome','terminal','enemy_terminal'])
        assert [x[:4] for x in tr]==[x[:4] for x in tt]
        results.append({'seed':old['seed'],'warm':str(p.relative_to(HERE)),'cold':str(q.relative_to(HERE)),
                        'initial':new['initial'],'scenario':new['scenario'],'outcome':new['outcome'],'steps':len(tr),
                        'same_public_state_positions_health_cooldowns':True,'same_full_joint_actions':True,
                        'same_final_allied_and_enemy_health':True,'same_policy_telemetry':all(r[4]==s[4] for r,s in zip(tr,tt))})
    save(HERE/'cold_warm_validation.json',{'separate_native_launches_this_run':len(starts),'pids':starts,'cases':results})
