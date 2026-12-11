"""Train a trigger on exact complete native continuation of a bounded 4-decision skill."""
from native_branches import *
from warmpool import engine
import macros
class Pulse:
    def __init__(self,base,mode,role):self.base=base;self.mode=mode;self.role=role;self.t=0
    def act(self,s,old):
        out,log=self.base.act(s,None);self.t+=1
        if self.t<=4:
            a,valid=macros.perform(s,out,self.mode,self.role,self.t-1)
            if not valid:self.t=5
            return a,log
        return out,log
def probes(task):
 s,idx,t,_=task;rec=HOME/'macrobranches'/s/f'{idx:03d}'/f'{t:03d}.json'
 if rec.exists():return
 if not flags.FLAGS.is_parsed():flags.FLAGS(['macro'])
 m=env.read(HOME/(s+'.json'));ep=m['episodes'][idx];cfg=copy.deepcopy(m['env_args']);cfg['seed']=ep['sc2_seed'];tr=trace(s,'forecast',idx)
 def restart():
    random.seed(cfg['seed']);np.random.seed(cfg['seed']);w=env.ReplayableEnv(copy.deepcopy(cfg));w.reset_record(ep);w.env.scenario_brief=env.public_brief(cfg);dd=w._controller.data();mm=(Policy('forecast'),0,{},{},{},None);arr=[]
    for j in range(t):
        ss=observe(w,dd,mm);ac,_=mm[0].act(ss,None);assert ac==tr[j][3];arr.append([state_id(w),ac]);mm,end,_=fire(w,mm,ss,ac);assert not end
    arr.append(state_id(w));return w,dd,mm,sig(arr)
 w,d,mem,prefix=restart();ss=observe(w,d,mem);opts=[(n,v) for n in macros.NAMES if (v:=macros.bind(ss,n)) is not None];ft=macros.encode(ss);ally=tr[t][1];enemy=tr[t][2]
 if not opts:w.close();return
 w._controller._client.send(quick_save=sc.RequestQuickSave());pv=savepv(w);base=continuation(w,d,copy.deepcopy(mem),history=True);restore(w,pv);sm=copy.deepcopy(mem);ref=continuation(w,d,sm,history=True);quick=ref==base
 if not quick:
    w.close();w,d,mm,prefix2=restart();assert prefix==prefix2;ref=continuation(w,d,mm,history=True);assert ref==base;source='fresh_seeded_CreateGame'
 else:source='verified_quickload'
 rows=[];acts,_=copy.deepcopy(mem[0]).act(ss,None)
 for n,roles in opts:
    if quick:
        restore(w,pv);mm=copy.deepcopy(mem)
    else:
        w.close();w,d,mm,sg=restart();assert sg==prefix
    mm=(Pulse(mm[0],n,roles),*mm[1:]);v=continuation(w,d,mm)
    altered=[(item[0],[i for i,(aa,bb) in enumerate(zip(item[3],b[3])) if aa!=bb]) for item,b in zip(v['brief'][:4],base['brief'][:4])]
    rows.append(dict(mode=n,roles=roles,val=v,action_divergence=altered))
 w.close();rec.parent.mkdir(exist_ok=True,parents=True)
 put(rec,dict(seed=ep['sc2_seed'],idx=idx,t=t,alive=len(ally),features=ft,allies=ally,enemies=enemy,source=source,prefix=prefix,reference=base,options=rows))
def work(chunk):
 chunknum,jobs=chunk
 with (HOME/'slots'/str((chunknum*7+1)%15)).open('a') as f:
    fcntl.flock(f,fcntl.LOCK_EX)
    with engine():
        for task in jobs:probes(task)
if __name__=='__main__':
 s=sys.argv[1];start,end,n,ch,nw=map(int,sys.argv[2:]);tasks=[t for i in range(start,end) for t in pick(s,i,n,6)]
 with ProcessPoolExecutor(nw) as pool:list(pool.map(work,[(k//ch,tasks[k:k+ch]) for k in range(0,len(tasks),ch)]))
