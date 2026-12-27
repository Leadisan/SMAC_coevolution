"""Matched 2x2 trial. The exact same path reconstructs every prompt without issuing calls in audit mode."""
import concurrent.futures as cf
from contextlib import contextmanager
from threading import BoundedSemaphore
from paper_coev.coev_v10.study import base_model as archived
from .common import DIR,run_dir,read,exact,digest,require
from .contracts import overlay,retain,selected
from .evidence import diagnosis,pairs
from . import atlas,upper
from .panels import EXP,UNIT
from .jobs import job_for,submit,JOBS,log

ARMS='ABCD'
MEM=BoundedSemaphore(4)
GAMES=192+3*(7*192+2*128)
def base_model(s):return archived(s-2000)
def path(s):return run_dir(s)/'decisions'
def request_key(s,a,r):
    branch='forecast' if r==1 or a in 'AB' else ('adaptive' if r==2 else a)
    return f'demand_s{s}_{branch}_{r}'
def plan_key(s,a,r):return f"deploy_s{s}_{'common' if r==1 else a}_{r}"
def call_keys(s,a):
    keys=[]
    for r in (1,2,3):
        k=request_key(s,a,r)
        p=plan_key(s,a,r)
        keys.extend(['survey_'+k,k,'survey_'+p,p,'select_'+p])
    return keys

def make_training(s,base,lib,plan,r,task):
    k=str(r)
    return job_for(s,base,{**lib,k:dict(task=task)},overlay(plan,k,task),'train',r)

def plans_for(arms):
    out={a:dict(plan=v['plan'],lib=v['lib']) for a,v in arms.items()}
    full=arms['D']
    lib=full['lib']
    rules=full['plan']
    first,second=[q['plan'] for q in full['history'][:2]]
    out['base']=dict(plan=[],lib={})
    for a,program in [('r1',first),('r2',second),('add_only',overlay(second,'3',lib['3']['task'])),
                      ('old_only',retain(rules,'12')),('drop1',retain(rules,'23')),('drop2',retain(rules,'13'))]:
        out[a]=dict(plan=program,lib=lib)
    return out

def record(f,data,replay):
    if replay:
        require(f.exists() and digest(read(f))==digest(data),'lineage drift '+str(f))
    else:exact(f,data)

def dispatch(jobs,replay):
    if replay:
        for j in jobs.values():
            require(j['kind']!='test' and read(JOBS/j['tag']/'job.json')==j,'development job changed')
    else:
        fs=[submit(j) for j in jobs.values()]
        for f in fs:f.result()
    return {k:j['tag'] for k,j in jobs.items()}

@contextmanager
def records(tags):
    # Bound memory in the scheduler even when all four arms request all trajectories.
    with MEM:
        unique={}
        for tag in set(tags.values()):
            require('_test_' not in tag and ('_dev_' in tag or '_train_' in tag),'invalid evidence source')
            unique[tag]=read(JOBS/tag/'result.json')
        rows={k:unique[t] for k,t in tags.items()}
        try:yield rows
        finally:rows.clear();unique.clear()

def inspect(label,context,sources,training,previous,replay):
    # The model chooses records itself. No outcome filtering, rankings or cherry-picked wins.
    with records({**sources,**training}) as values:
        index=atlas.catalog({k:values[k] for k in sources},{k:values[k] for k in training})
    sizes=dict(index['lengths'])
    sizes.update({k:(128 if '_unit_' in k else 192) for k in previous})
    request=upper.survey('survey_'+label,dict(context=context,trajectory_index=index,
        earlier_sources='Earlier IDs prefixed with r and round. Unit indices refer to that round only. EXP indices shared.'),
        sizes,replay=replay)
    archive={**sources,**training,**previous}
    with records({q['source']:archive[q['source']] for q in request['requests']}) as subset:
        examples=atlas.retrieve({k:v for k,v in subset.items() if k not in training},
                                {k:v for k,v in subset.items() if k in training},request['requests'])
    return dict(analysis=request,requested_public_trajectories=examples)

def idea(label,ctx,sources,training,previous,replay):
    findings=inspect(label,ctx,sources,training,previous,replay)
    return upper.demand(label,dict(ctx,investigation=findings),replay=replay)

def short_history(history):
    return [dict(skill=h['skill'],choice=h['choice'],plan=h['plan'],change=h['from_prior'],unit=h['unit'],
                 selection=h['selection']) for h in history]

def brief(a,b):
    return pairs(a,b,brief=True)['groups']

def screen(s,arm,r,base,lib,plan,history,training,previous,replay):
    k=str(r)
    task=lib[k]['task']
    default=overlay([],k,task)
    options=dict(base=[],old=plan,new=default+plan,solo=default,backfill=plan+default)
    def job(program,panel=EXP):return job_for(s,base,lib,program,'dev',panel)
    probes={a:job(p) for a,p in options.items()}
    probes.update({'unit_'+a:job(options[a],UNIT[r-1]) for a in ('old','new')})
    sources=dispatch(probes,replay)
    with records(sources) as v:
        unit=pairs(v['unit_new'],v['unit_old'],skill=k,metric=task['metric'])
        prior=diagnosis(v['old'])
        changes={a:brief(v[a],v['old']) for a in options}
        changes['solo_vs_base']=brief(v['solo'],v['base'])
        changes['old_vs_base']=brief(v['old'],v['base'])
        broad=pairs(v['new'],v['old'])
    stats=read(JOBS/training['train'+k]/'result.json')['stats']
    ctx=dict(current_deployment=plan,current_performance=prior,learned_tasks={a:item['task'] for a,item in lib.items()},
        newest=k,prior_rounds=short_history(history),training_coverage=stats,paired_unit=unit,
        deployment_differences=changes,overlay_details=broad,
        definitions='old = current, new = insert new task before old, backfill = after old, solo = new only. EXP same 192. unit_old and unit_new on separate 128 starts.')
    label=plan_key(s,arm,r)
    review=inspect(label,ctx,sources,training,previous,replay)
    proposal=upper.propose(label,dict(ctx,investigation=review),sorted(lib),replay=replay)
    options.update({p:proposal[p] for p in ('p','q')})
    sources.update(dispatch({p:job(options[p]) for p in ('p','q')},replay))
    with records(sources) as v:
        new_tests={p:pairs(v[p],v['old']) for p in ('p','q')}
        table=atlas.catalog(v,{})
    select_ctx=dict(evidence=ctx,proposal=proposal,paired_candidates=new_tests,trajectory_index=table,
                    investigation=review['analysis'])
    selection=upper.choose('select_'+label,select_ctx,list(options),replay=replay)
    choice=selection['choice']
    after=options[choice]
    with records({a:sources[a] for a in (choice,'old')}) as v:
        delta=pairs(v[choice],v['old'])
        performance=diagnosis(v[choice])
    h=dict(skill=k,plan=after,previous=plan,unit=unit['groups']['all'],active=unit['active_unit'],
        from_prior=delta['groups']['all'],replan=proposal,selection=selection,choice=choice)
    feedback=dict(actual_deployment=after,selected=choice,actual_performance=performance,paired_change=delta,
        alternatives={**changes,**{a:b['groups'] for a,b in new_tests.items()}},unit=unit,coverage=stats,
        measured_skill_interaction=review['analysis'],hypothesis=selection)
    decision=dict(call=label,sources=sources,training=training,history=h,feedback=feedback,review_sha=digest(review))
    return decision

def seed_run(s,replay=False):
    base=base_model(s)
    d=path(s)
    first=dispatch({'base':job_for(s,base,{},[],'dev',EXP)},replay)
    with records(first) as values:initial=diagnosis(values['base'])
    record(d/'initial.json',dict(base=base,sources=first,diagnosis=initial),replay)
    pre=[]
    pending=[]
    frozen={}
    for r in (1,2,3):
        ctx=dict(phase='Initial forecast from base trajectories. No later outcomes are available.',initial=initial,forecasts=pre)
        pre.append(idea(request_key(s,'A',r),ctx,first,{}, {},replay))
        frozen[r]=make_training(s,base,{},[],r,pre[-1])
        if not replay:pending.append(submit(frozen[r]))
    record(d/'precommit.json',pre,replay)
    # All initial-team forecast jobs are dispatched before any replan. A's own selection
    # can be reconstructed after training; the first selection is common and hidden from A's training.
    j1=frozen[1]
    shared=dispatch({'train1':j1},replay)
    def entry(j,task):
        receipt=read(JOBS/j['tag']/'result.json')
        return dict(task=task,**receipt['snapshots']['late'])
    common={'1':entry(j1,pre[0])}
    initial_decision=screen(s,'A',1,base,common,[],[],shared,{},replay)
    h=initial_decision['history']
    for arm in ARMS:
        record(d/f'{arm}_r1_job.json',dict(training=j1,feedback=digest(initial),call=request_key(s,arm,1)),replay)
        record(d/f'{arm}_plan1.json',initial_decision,replay)
    def adaptive(a,r,history,tasks,decision,training,earlier):
        ctx=dict(phase='Explore the next opportunity from the actual replanned team and the entire available history.',
                 history=short_history(history),tasks=tasks,feedback=decision['feedback'])
        return idea(request_key(s,a,r),ctx,decision['sources'],training,earlier,replay)
    shared2=adaptive('D',2,[h],pre[:1],initial_decision,shared,{})
    def arm_run(a):
        if a=='A' and not replay:
            for f in pending:f.result()
        current=a in 'BD'
        reactive=a in 'CD'
        lib=dict(common)
        train=dict(shared)
        history=[h]
        tasks=pre[:1]
        plan=h['plan']
        previous=initial_decision
        earlier={}
        for r in (2,3):
            k=str(r)
            if not reactive:task=pre[r-1]
            elif r==2:task=shared2
            else:task=adaptive(a,r,history,tasks,previous,train,earlier)
            tasks.append(task)
            j=make_training(s,base,lib if current else {},plan if current else [],r,task)
            record(d/f'{a}_r{r}_job.json',dict(training=j,call=request_key(s,a,r),
                feedback=digest(previous['feedback'] if reactive else initial)),replay)
            train.update(dispatch({'train'+k:j},replay))
            lib[k]=entry(j,task)
            earlier.update({f'r{r-1}_'+name:tag for name,tag in previous['sources'].items()})
            previous=screen(s,a,r,base,lib,plan,history,dict(train),earlier,replay)
            record(d/f'{a}_plan{r}.json',previous,replay)
            history.append(previous['history'])
            plan=history[-1]['plan']
            if not replay:log('plan',seed=s,arm=a,round=r,uses=selected(plan),choice=history[-1]['choice'])
        val=dict(plan=plan,lib=lib,history=history)
        record(d/f'{a}_final.json',val,replay)
        return val
    if replay:arms={a:arm_run(a) for a in ARMS}
    else:
        with cf.ThreadPoolExecutor(4) as p:
            fs={a:p.submit(arm_run,a) for a in ARMS}
            arms={a:f.result() for a,f in fs.items()}
    record(run_dir(s)/'plans.json',plans_for(arms),replay)

