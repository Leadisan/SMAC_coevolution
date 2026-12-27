"""Same budget, same first proposal, trained actor, first replan and validation effort.
Precommitted skills are trained with the starting team. Their plans cannot change training.
"""
import concurrent.futures as cf
from .common import DIR,run_dir,exact,read,sha,digest,require
from .contracts import KEYS,uniform,add,retain,selected
from .panels import EXP,UNIT
from .jobs import submit,job_for,batch,log
from .upper import demand,replan
from .evidence import codes,diagnosis,pairs,matrix,route
from paper_coev.coev_v10.study import base_model as archived_base
ARMS=('full','precommit')

def base_model(s):return archived_base(s-1000)
def path(s):return run_dir(s)/'decisions'
def make_training(s,base,lib,plan,r,task):
    k=task['skill']
    return job_for(s,base,{**lib,k:dict(task=task)},add(plan,k),'train',r)
def entry(task,rec):
    return dict(task=task,**rec['snapshots']['late'])
def plan_from(a):
    return {c:k if k!='base' else '' for c,k in a['deploy'].items()}
def demand_key(s,arm,r):
    return f"demand_s{s}_{'shared' if r==1 else arm}_r{r}"
def plan_key(s,arm,r):
    return f"replan_s{s}_{'shared' if r==1 else arm}_p{r}"
def measure_jobs(s,base,lib,old,r,k):
    grid={code:job_for(s,base,lib,uniform(code),'dev',EXP) for code in codes(lib)}
    unit={z:job_for(s,base,lib,x,'dev',UNIT[r-1]) for z,x in [('new',add(old,k)),('old',old)]}
    return grid,unit
def plans_for(full,pre):
    out={}
    for a,x in [('full',full),('precommit',pre)]:
        out[a]=dict(plan=x['plan'],lib=x['lib'])
    out['base']=dict(plan=uniform(),lib={})
    out['r1']=dict(plan=full['history'][0]['plan'],lib=full['lib'])
    out['r2']=dict(plan=full['history'][1]['plan'],lib=full['lib'])
    for mask in codes(KEYS):
        out['keep_'+(mask or 'base')]=dict(plan=retain(full['plan'],mask),lib=full['lib'])
    out['replay']=dict(plan=full['plan'],lib=full['replay'])
    return out

def screen(s,base,arm,r,k,lib,plan,history,rec):
    probes,units=measure_jobs(s,base,lib,plan,r,k)
    exp={c:submit(j) for c,j in probes.items()}
    ur=batch(units)
    grid={c:read(f.result()) for c,f in exp.items()}
    unit=pairs(ur['new'],ur['old'],skill=k)
    adm=unit['active_unit'].get('active',0)>=8 and unit['active_unit'].get('changed',0)>=3
    # Admission here establishes a measurable behavior, not improved wins.
    eligible=[row['skill'] for row in history if row['measurable']]+([k] if adm else [])
    inc=route(grid,plan)
    evidence=matrix(grid,plan,k)
    ctx=dict(current=plan,current_losses=diagnosis(inc),tasks={a:v['task'] for a,v in lib.items()},
        new=k,eligible=eligible,history=history,training_coverage=rec['stats'],unit=unit,exploration=evidence)
    key=plan_key(s,arm,r)
    ans=replan(key,ctx,codes(eligible))
    after=plan_from(ans)
    team=route(grid,after)
    delta=pairs(team,inc)
    current=diagnosis(team)
    h=dict(skill=k,measurable=adm,plan=after,previous=plan,unit=unit['groups']['all'],active=unit['active_unit'],
        from_prior=delta['groups']['all'],replan=ans)
    feedback=dict(last_unit=unit,paired_cases=delta,prior_combinations=evidence,actual_team=after,losses=current)
    val=dict(ctx=digest(ctx),call=key,grid={a:j['tag'] for a,j in probes.items()},unit={a:j['tag'] for a,j in units.items()},
             history=h,feedback=feedback)
    exact(path(s)/f'{arm}_plan{r}.json',val)
    return h,feedback

def run_arm(s,base,arm,initial,pre):
    full=arm=='full'
    plan=uniform()
    history=[]
    tasks=[]
    lib={}
    replay={}
    pending={}
    feedback=initial
    if not full:
        for r,task in enumerate(pre,1):
            j=make_training(s,base,{},uniform(),r,task)
            pending[r]=submit(j)
        # A planning stage has no information path to the already trained actors.
        for f in pending.values():f.result()
    for r in [1,2,3]:
        if not full or r==1:task=pre[r-1]
        else:
            available=[k for k in 'FR' if k not in lib]
            ctx=dict(phase='Adaptive training. Diagnose the newly deployed team.',feedback=feedback,
                history=history,tasks=tasks)
            task=demand(demand_key(s,arm,r),ctx,available)
        tasks.append(task)
        k=task['skill']
        j=make_training(s,base,lib if full else {},plan if full else uniform(),r,task)
        shadow=make_training(s,base,{},uniform(),r,task)
        exact(path(s)/f'{arm}_r{r}_job.json',dict(training=j,shadow=shadow,feedback=digest(feedback) if full else None))
        f=submit(j)
        if full:replay[k]=(task,submit(shadow))
        rec=read(f.result())
        lib[k]=entry(task,rec)
        h,feedback=screen(s,base,arm,r,k,lib,plan,history,rec)
        history.append(h)
        plan=h['plan']
        log('plan',seed=s,arm=arm,round=r,skill=k,uses=selected(plan),measured=h['measurable'])
    archive={k:entry(t,read(q.result())) for k,(t,q) in replay.items()}
    data=dict(plan=plan,lib=lib,history=history,replay=archive)
    exact(path(s)/f'{arm}_final.json',data)
    return data

def seed_run(s):
    base=base_model(s)
    j=job_for(s,base,{},uniform(),'dev',EXP)
    ref=read(submit(j).result())
    initial=diagnosis(ref)
    exact(path(s)/'initial.json',dict(eval=j['tag'],base=base,diagnosis=initial))
    pre=[]
    for r in [1,2,3]:
        ctx=dict(phase='Initial forecast only. No learned skill results are available.',base=initial,forecasts=pre)
        available=['M'] if r==1 else [k for k in 'FR' if k not in [t['skill'] for t in pre]]
        pre.append(demand(demand_key(s,'precommit',r),ctx,available))
    exact(path(s)/'precommit.json',pre)
    # Common first actor. Finish its first proposal just once to eliminate LLM resampling noise.
    t=pre[0]
    job=make_training(s,base,{},uniform(),1,t)
    rec=read(submit(job).result())
    screen(s,base,'full',1,'M',{'M':entry(t,rec)},uniform(),[],rec)
    with cf.ThreadPoolExecutor(2) as p:
        fut=[p.submit(run_arm,s,base,a,initial,pre) for a in ARMS]
        full,pc=[f.result() for f in fut]
    exact(run_dir(s)/'plans.json',plans_for(full,pc))
