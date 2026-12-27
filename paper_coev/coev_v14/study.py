"""Matched trial. Replaying builds the exact same decisions without consuming the network."""
import concurrent.futures as cf
from contextlib import contextmanager
from threading import BoundedSemaphore
from paper_coev.coev_v10.study import base_model as archived
from .common import run_dir,read,exact,digest,require
from .contracts import overlay,retain,selected
from .evidence import diagnosis,pairs
from . import atlas,upper,legacy,viability,treefit,windows,opportunities
from .panels import EXP,UNIT,PILOT,CONF,FIT
from .jobs import job_for,submit,JOBS,log

ARMS='ABCD'
MEM=BoundedSemaphore(4)
GAMES=2*192+2*(3*128+6*256+10*192+2*128+2*192)
def base_model(s):return archived(s-4000)
def path(s):return run_dir(s)/'decisions'
def request_key(s,a,r):
    branch='forecast' if a in 'AB' else 'adaptive'
    return f'demand_s{s}_{branch}_{r}'
def plan_key(s,a,r):return f"deploy_s{s}_{a}_{r}"
def call_keys(s,a):
    keys=[]
    for r in (2,3):
        k=request_key(s,a,r)
        p=plan_key(s,a,r)
        keys.extend(['survey_'+k,'draft_'+k,k,'continue_'+p,'survey_'+p,p,'select_'+p])
    return keys

def with_gate(lib,k,gate):
    return {**lib,k:dict(lib[k],router=gate)}

def plans_for(arms):
    out={a:dict(plan=v['plan'],lib=v['lib']) for a,v in arms.items()}
    full=arms['D']
    lib=full['lib']
    rules=full['plan']
    out['base']=dict(plan=[],lib={})
    def bound(program):return dict(plan=program,lib=lib)
    for h in full['history']:
        k=h['skill']
        before=h['previous']
        out['r'+str(int(k)-1)]=bound(before)
        for name,program in h['probe'].items():
            out[f'probe{k}_{name}']=bound(program)
        for mode,gate in h['gates'].items():
            out[mode+k]=dict(plan=overlay(before,k,lib[k]['task']),lib=with_gate(lib,k,gate))
    prog=retain(rules,'3')
    second=out['r2']['plan']
    add=(second+prog if full['history'][-1]['choice']=='backfill' else prog+second)
    for name,program in [('add_only',add),('old_only',retain(rules,'12')),('drop1',retain(rules,'23')),('drop2',retain(rules,'13'))]:
        out[name]=bound(program)
    return out

def record(f,data,replay):
    if replay:require(f.exists() and digest(read(f))==digest(data),'lineage drift '+str(f))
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
    with MEM:
        unique={}
        for tag in set(tags.values()):
            require('_test_' not in tag and ('_dev_' in tag or '_train_' in tag),'invalid evidence source')
            unique[tag]=read(JOBS/tag/'result.json')
        rows={k:unique[t] for k,t in tags.items()}
        try:yield rows
        finally:rows.clear();unique.clear()

def inspect(label,ctx,sources,training,replay):
    # The menu is the complete list of available rollouts up to this decision.
    with records({**sources,**training}) as v:
        train={k:v[k] for k in training}
        index=atlas.catalog({k:v[k] for k in sources},train)
        automatic=windows.supplements(train)
    request=upper.survey('survey_'+label,dict(context=ctx,trajectory_index=index,
        note='Compare W/W and L/L command changes as well as outcome flips. You may also choose any PPO episode.'),
        index['lengths'],replay=replay)
    archive={**sources,**training}
    with records({q['source']:archive[q['source']] for q in request['requests']}) as subset:
        examples=atlas.retrieve({k:v for k,v in subset.items() if k not in training},
                                {k:v for k,v in subset.items() if k in training},request['requests'])
    return dict(analysis=request,requested_public_trajectories=examples,
                supplementary_middle_active_PPO_by_outcome=automatic)

def ideas(label,ctx,sources,training,reference,plan,lib,k,replay,base_tag=None):
    review=inspect(label,ctx,sources,training,replay)
    cover={}
    def check(menu):
        with records({'old':reference}) as v:
            for name in 'ab':
                item=menu[name]
                data=viability.validate_new(v['old'],overlay(plan,k,item),{**lib,k:dict(task=item)},k)
                require(data['exact_inputs'],'missing unrounded inputs')
                cover[name]=data
    def final_check(menu):
        check(menu)
        previous=[] if base_tag else [dict(q,skill='1') for q in lib['1']['task']['rules']]
        # Precommitted candidates are checked only on base histories, including
        # a simulation of the already specified skill-1 assignment rules.
        with records({'base':base_tag or reference}) as v:
            counts={n:viability.measure(v['base'],overlay(previous,k,t),{'1':lib['1'],k:dict(task=t)})
                      ['skills'][k]['games'] for n,t in menu.items()}
        require(max(counts.values())>=viability.MIN_NEW,
                f'Alternative team replay on base histories activates on {counts}. Need one candidate with 8 such games.')
    draft=upper.demand('draft_'+label,dict(ctx,investigation=review,newest=k),check,replay=replay)
    revision=dict(phase=ctx['phase'],newest=k,proposed=draft,partners=plan,partner_contracts={
        q:a['task'] for q,a in lib.items()},inspection=review['analysis'],replayed=dict(cover),
        check="""Review both training proposals before committing. Retain or revise either. Exposure by
        friendly composition s/z/g and geometry from replay counts active games for new, oldX and bothX,
        priorX when X starts before new, closeX for different members acting within four steps, displaceX
        for taking X's original slot. No actions changed. Compare sampler to teammate windows. Correct
        avoidable misses. Disjoint opportunities can be useful for independent or sequential hypotheses.
        Do not optimize overlap. State how replay changed your decision.""")
    a=upper.demand(label,revision,final_check,replay=replay)
    return a,dict(replay=cover,evidence=digest(review),context=digest(ctx),revision=digest(revision))

def brief(a,b):return pairs(a,b,brief=True)['groups']

def train_round(s,arm,r,base,lib,plan,menu,validation,replay):
    k=str(r)
    def make(n,snap=None):
        task=menu[n]
        actor=dict(task=task,**(snap or {}))
        return job_for(s,base,{**lib,k:actor},overlay(plan,k,task),'train',r,phase='finish' if snap else 'pilot')
    jobs={n:make(n) for n in 'ab'}
    tags=dispatch(jobs,replay)
    with records(tags) as v:
        stats={n:v[n]['stats'] for n in 'ab'}
        snaps={n:v[n]['snapshots']['late'] for n in 'ab'}
        practice={n:opportunities.training_summary(v[n],k) for n in 'ab'}
    pilots={'ref':job_for(s,base,lib,plan,'dev',PILOT[r-1])}
    for n in 'ab':
        pilots[n]=job_for(s,base,{**lib,k:dict(task=menu[n],**snaps[n])},jobs[n]['plan'],'dev',PILOT[r-1])
    tests=dispatch(pilots,replay)
    with records(tests) as v:
        diff={n:brief(v[n],v['ref']) for n in 'ab'}
        evidence={n:dict(local=pairs(v[n],v['ref'],skill=k,metric=menu[n]['metric'])['active_unit'],
                    outcomes=diff[n],opportunities=opportunities.summarize(v['ref'],v[n],k)) for n in 'ab'}
        require(all(e['local']['primary']=='at8' and 'exit4' in e['local'] for e in evidence.values()),'pilot evidence')
    valid=[n for n in 'ab' if not stats[n]['inactive']]
    decision=upper.continue_one('continue_'+plan_key(s,arm,r),
        dict(proposals=menu,prior=plan,practice=practice,stats=stats,paired=evidence,
             both_inactive=not valid),valid or ['a','b'],replay)
    chosen=decision['choice']
    finish=make(chosen,snaps[chosen])
    done=dispatch({'train'+k:finish},replay)
    with records(done) as v:
        fin=v['train'+k]
        learned=dict(task=menu[chosen],**fin['snapshots']['late'])
        progress=fin['stats']
        contact=opportunities.training_summary(fin,k)
    installed={**lib,k:learned}
    fit_jobs={m:job_for(s,base,with_gate(installed,k,dict(mode=m)),finish['plan'],'dev',FIT[r-1])
              for m in treefit.MODES}
    fits=dispatch(fit_jobs,replay)
    with records(fits) as v:fit=treefit.fit(v,k)
    training={**{'pilot'+k+n:t for n,t in tags.items()},**done}
    record_job=dict(training=finish,pilots=jobs,call=request_key(s,arm,r),validation=validation,
                    chosen=chosen,decision=decision,screen=tests,fit=fits,estimates=fit,paired=diff)
    details=dict(trials=menu,pilot_results=diff,pilot_stats=stats,continued=chosen,final_training=progress,
                 decision=decision,practice=practice,continuation_contact=contact,
                 fit_results=fit,opportunities=validation['replay'])
    sources={**{'pilot'+k+'_'+n:t for n,t in tests.items()},**{'fit'+k+'_'+n:t for n,t in fits.items()}}
    return learned,training,sources,record_job,details

def gate_choice(routing):
    # A constant skip leaves no usable new actor. The incumbent already provides this action.
    valid=[n for n in ('tree','constant','direct') if routing[n]['active']>=8]
    return max(valid,key=lambda n:routing[n]['paired']['all']['wins']) if valid else 'direct'

def screen(s,arm,r,base,oldlib,plan,history,training,sources,learned,details,replay):
    k=str(r)
    ungated={**oldlib,k:learned}
    task=learned['task']
    default=overlay([],k,task)
    gates=dict(tree=details['fit_results']['tree'],constant=details['fit_results']['best'],direct=dict(mode='direct'))
    # Compare routing policies on EXP using identical teammates and intervention program.
    def job(lib,program,panel=EXP):return job_for(s,base,lib,program,'dev',panel)
    test={'old':job(oldlib,plan),'base':job({},[])}
    test.update({n:job(with_gate(ungated,k,g),default+plan) for n,g in gates.items()})
    ids=dispatch(test,replay)
    with records(ids) as v:
        routes={n:dict(paired=brief(v[n],v['old']),active=sum(k in e['planner_telemetry']['entries']
                          for e in v[n]['episodes'])) for n in gates}
        gate=gate_choice(routes)
        current=diagnosis(v['old'])
        profile={n:windows.profile(v[n]) for n in ('old',gate)}
    lib=with_gate(ungated,k,gates[gate])
    options=dict(old=plan,base=[],new=default+plan,solo=default,backfill=plan+default)
    ids.update(dispatch({a:job(lib,options[a]) for a in ('solo','backfill')},replay))
    ids.update(dispatch({'unit_'+a:job(lib,options[a],UNIT[r-1]) for a in ('old','new')},replay))
    # new aliases one of three tested variants and contributes no extra budget.
    with records(ids) as v:
        unit=pairs(v['unit_new'],v['unit_old'],skill=k,metric=task['metric'])
        changes={a:brief(v[gate if a=='new' else a],v['old']) for a in options}
        changes['solo_vs_base']=brief(v['solo'],v['base'])
        broad=pairs(v[gate],v['old'])
        access=opportunities.summarize(v['old'],v[gate],k)
    ctx=dict(current_deployment=plan,current_performance=current,learned_tasks={a:item['task'] for a,item in lib.items()},
        newest=k,training=details,installed_routers={a:q['router'] for a,q in lib.items() if 'router' in q},
        prior_decisions=[dict(choice=h['choice'],reason=h['selection'],confirm=h['confirm'],
                              practice_plan=h['practice_plan']) for h in history],state_changes=access,
        router_comparison=routes,selected_router=gate,paired_unit=unit,all_episode_statistics=profile,
        deployment_differences=changes,overlay_details=broad,
        definitions='old=current. new is the indicated selected router with original task rules inserted first. backfill after old. solo no older actors. Unit uses separate 128 starts. Fit is six matched lower interventions at first eligibility, separate from EXP. Pilot and fit may use earlier partners. All pilot/fit/training results exploratory.')
    label=plan_key(s,arm,r)
    public={**sources,**ids}
    review=inspect(label,ctx,public,training,replay)
    checked={}
    def validate(p):
        insert=[dict(q,skill=k) for q in p['insert']]
        with records({'old':ids['old']}) as v:
            info=viability.validate_edit(v['old'],insert+p['edited'],lib,insert+plan,sorted(oldlib),newkey=k)
            require(info['exact_inputs'],'missing unrounded inputs')
            checked.update(info)
    p=upper.propose(label,dict(ctx,investigation=review),sorted(oldlib),validate,replay=replay)
    insertion=[dict(q,skill=k) for q in p['insert']]
    probe=dict(add=insertion+plan,edit=p['edited'],both=insertion+p['edited'])
    options.update(probe)
    ids.update(dispatch({n:job(lib,prog) for n,prog in probe.items()},replay))
    with records(ids) as v:
        tests={n:brief(v[n],v['old']) for n in probe}
        tests.update(both_vs_add=brief(v['both'],v['add']),both_vs_edit=brief(v['both'],v['edit']))
        practice={n:sum(k in e['planner_telemetry']['entries'] for e in v[gate if n=='new' else n]['episodes'])
                  for n in ('new','backfill','add','both')}
        eligible=[n for n,count in practice.items() if count>=8] if r==2 else []
        if r==2 and not eligible:eligible=['old']
        opportunities_by_plan={n:opportunities.summarize(v['old'],v[n],k) for n in ('add','both')}
        table=atlas.catalog({n:v[n] for n in ids if not n.startswith('unit_')},{})
    select_ctx=dict(measured=ctx,proposal=p,assignment_replay=checked,paired_candidates=tests,trajectory_index=table,
        definitions='add=same new insertion+incumbent; edit=edited old only; both=same insertion+edited old. new=selected router with original task before incumbent. One chosen plan is checked on fresh starts, net loss there returns incumbent.',
        investigation=review['analysis'],opportunities=opportunities_by_plan,active_with_prior=practice)
    selection=upper.choose('select_'+label,select_ctx,list(options),replay=replay,experimental=eligible)
    nominated=selection['choice']
    ids.update(dispatch({'confirm_'+n:job(lib,options[q],CONF[r-1]) for n,q in [('ref','old'),('choice',nominated)]},replay))
    with records({'ref':ids['confirm_ref'],'pick':ids['confirm_choice']}) as v:
        confirmation=brief(v['pick'],v['ref'])
    choice=nominated if confirmation['all']['net']>=0 else 'old'
    after=options[choice]
    finaltag=ids[gate if choice=='new' else choice]
    with records({'deployed':finaltag,'ref':ids['old']}) as v:
        delta=pairs(v['deployed'],v['ref'])
        performance=diagnosis(v['deployed'])
        effects=windows.profile(v['deployed'])
    h=dict(skill=k,plan=after,previous=plan,unit=unit['groups']['all'],active=unit['active_unit'],
        from_prior=delta['groups']['all'],replan=p,selection=selection,choice=choice,probe=probe,
        gates=gates,gate=gate,confirm=confirmation['all'])
    feedback=dict(actual_deployment=after,selected=choice,selected_tag_label=gate if choice=='new' else choice,
        actual_performance=performance,paired_change=delta,new_profile=effects,
        interaction_proposal=p,tests=tests,prior_evidence=ctx,unit=unit,hypothesis=selection,confirmation=confirmation)
    decision=dict(call=label,sources=ids,training=training,history=h,feedback=feedback,
                  review_sha=digest(review),checked=checked,finaltag=finaltag)
    if r==2:
        source=selection['practice']
        practice_tag=ids[gate if source=='new' else source]
        h.update(practice_plan=options[source],practice_tag=practice_tag)
        with records({'previous':ids['old'],'practice':practice_tag}) as v:
            feedback['practice']=dict(plan=options[source],source=source,
                change=opportunities.summarize(v['previous'],v['practice'],k),
                performance=brief(v['practice'],v['previous']))
    return lib,decision


def seed_run(s,replay=False):
    base=base_model(s)
    start,plan=legacy.initial(s)
    d=path(s)
    first=dispatch({'base':job_for(s,base,{},[],'dev',EXP),'incumbent':job_for(s,base,start,plan,'dev',EXP)},replay)
    with records(first) as v:
        baseline=dict(initial=diagnosis(v['base']),behavior=windows.profile(v['base']),
                      available_contract=start['1']['task'])
        initial=dict(starting_deployment=plan,common_skill=start['1']['task'],
            initial=diagnosis(v['incumbent']),paired_effect=pairs(v['incumbent'],v['base']),
            whole_trajectories={n:windows.profile(v[n]) for n in first},
            opportunities=opportunities.summarize(v['base'],v['incumbent'],'1'))
    record(d/'initial.json',dict(base=base,sources=first,diagnosis=initial),replay)
    menus={}
    checks={}
    for k in '23':
        ctx=dict(phase='Commit before opening-skill outcomes or subsequent training are visible. Predict useful tasks from base trajectories and common knowledge of the opening contract only.',
                 base=baseline,forecasts=menus)
        menus[k],checks[k]=ideas(request_key(s,'A',int(k)),ctx,{'base':first['base']},{},
                                first['base'],[],start,k,replay)
    record(d/'precommit.json',menus,replay)
    record(d/'feasibility.json',checks,replay)
    adaptive2,measured2=ideas(request_key(s,'D',2),dict(phase='Decide what to train after measuring how opening skill 1 changed reachable states and teamwork. No prescribed tactic.',
                              actual_performance=initial),first,{},first['incumbent'],plan,start,'2',replay,first['base'])
    record(d/'after_opening.json',dict(menu=adaptive2,validation=measured2),replay)

    def run_all(fn):
        if replay:return {a:fn(a) for a in ARMS}
        with cf.ThreadPoolExecutor(4) as pool:
            fs={a:pool.submit(fn,a) for a in ARMS}
            return {a:f.result() for a,f in fs.items()}

    def second_round(a):
        menu,valid=(adaptive2,measured2) if a in 'CD' else (menus['2'],checks['2'])
        partner=plan if a in 'BD' else []
        model2,train2,roll2,j2,details=train_round(s,a,2,base,start,partner,menu,valid,replay)
        record(d/f'{a}_r2_job.json',j2,replay)
        sources2={**{'initial_'+n:t for n,t in first.items()},**roll2}
        lib2,second=screen(s,a,2,base,start,plan,[],train2,sources2,model2,details,replay)
        record(d/f'{a}_plan2.json',second,replay)
        h=second['history']
        if not replay:log('plan',seed=s,arm=a,round=2,choice=h['choice'],practice=h['selection']['practice'])
        all2={**sources2,**{'r2_'+n:t for n,t in second['sources'].items()}}
        return lib2,second,train2,all2

    previous=run_all(second_round)
    library,origin,training,sources=previous['D']
    hist=origin['history']
    ctx=dict(phase='Use the paired opening and round 2 effects, including nonwins, to decide what to train next. Practice partners may differ from the actual deployment. A past rejection does not preclude a new use. Consider how a teammate can exploit newly reached situations.',
             warm=initial,feedback=origin['feedback'])
    adaptive,measured=ideas(request_key(s,'D',3),ctx,sources,training,hist['practice_tag'],
                            hist['practice_plan'],library,'3',replay,first['base'])
    record(d/'updated.json',dict(menu=adaptive,validation=measured),replay)

    def arm_run(a):
        lib2,second,train2,all2=previous[a]
        h=second['history']
        current=h['plan']
        team,partner=(lib2,h['practice_plan']) if a in 'BD' else (start,[])
        menu,valid=(adaptive,measured) if a in 'CD' else (menus['3'],checks['3'])
        model3,t3,roll3,j3,brief3=train_round(s,a,3,base,team,partner,menu,valid,replay)
        record(d/f'{a}_r3_job.json',j3,replay)
        lib3,third=screen(s,a,3,base,lib2,current,[h],{**train2,**t3},{**all2,**roll3},model3,brief3,replay)
        record(d/f'{a}_plan3.json',third,replay)
        latest=third['history']
        if not replay:log('plan',seed=s,arm=a,round=3,uses=selected(latest['plan']),choice=latest['choice'],gate=latest['gate'])
        value=dict(plan=latest['plan'],lib=lib3,history=[h,latest])
        record(d/f'{a}_final.json',value,replay)
        return value
    arms=run_all(arm_run)
    record(run_dir(s)/'plans.json',plans_for(arms),replay)
