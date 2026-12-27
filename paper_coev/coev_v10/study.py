"""Development only. No test results enter the planning or training APIs."""
import concurrent.futures as cf
import time
from copy import deepcopy
from .common import DIR,run_dir,sha,read,digest,require,exact
from .contracts import EMPTY,overlay,parents,selected
from .panels import EXP,UNIT,CONF
from .jobs import batch,job_for,submit,log,budget
from .evidence import summary,pairs,windows,admit,examples
from . import upper

ARMS=('full','precommit')
KEYS=('r1','r2','r3')

def base_model(seed):
    d=run_dir(seed)/'stage1_kbase'
    demo=read(d/'bc_init/bc_receipt.json')
    a=read(d/'s1a_atomic/receipt.json')
    b=read(d/'s1b_coop/receipt.json')
    require(sha(demo['v9_bc_ckpt'])==demo['v9_bc_sha']==a['init_sha'] and
            sha(a['ckpt'])==a['final_sha']==b['init_sha'] and sha(b['ckpt'])==b['final_sha'],'base chain')
    require(demo['demo_steps']==20000 and a['total_native_steps']==180000 and b['total_native_steps']==250000,'base budget')
    return dict(ckpt=b['ckpt'],sha=b['final_sha'])

def path(seed):return run_dir(seed)/'decisions'

def context(active,plan,tasks,cards,history,stage):
    return dict(diagnosis=summary(active),current=plan,tasks=tasks,cards=cards,
                history=history,stage=stage)

def training_job(seed,base,lib,plan,r,task):
    k=KEYS[r-1]
    q=overlay(plan,k,task)
    return job_for(seed,base,{**lib,k:dict(task=task)},q,'train',r)

def evaluate_skill(seed,base,lib,plan,ref,r,task,job):
    k=KEYS[r-1]
    rec=read(submit(job).result())
    option=overlay(plan,k,task)
    control=parents(option,k)
    variants={lbl:{**lib,k:dict(task=task,**item)} for lbl,item in rec['snapshots'].items()}
    tests={lbl:job_for(seed,base,v,option,'dev',EXP) for lbl,v in variants.items()}
    tests['parent']=job_for(seed,base,variants['late'],control,'dev',EXP)
    probe=batch(tests)
    # Select by full wins only, breaking ties in favor of the later actor. The unit panel is untouched.
    best=max(('late','early'),key=lambda v:probe[v]['wins'])
    lib=variants[best]
    units={lbl:job_for(seed,base,lib,p,'dev',UNIT[r-1]) for lbl,p in [('new',option),('parent',control)]}
    unit=batch(units)
    w=windows(unit['new'],unit['parent'],k)
    passed=admit(w)
    cand=probe[best]
    parent=probe['parent']
    card=dict(admitted=passed,unit=w,chosen=best,version_wins={s:p['wins'] for s,p in probe.items()},
              prior_wins=ref['wins'],vs_active=pairs(cand,ref),vs_parent=pairs(cand,parent),
              parents_vs_active=pairs(parent,ref),examples=examples(cand,parent,k),
              active_agent_steps=rec['stats']['active'],helper_steps=rec['stats']['support'],
              measurement_context=plan)
    cost=dict(train=job['tag'],probes={k:j['tag'] for k,j in tests.items()},unit={k:j['tag'] for k,j in units.items()},
              reference=ref['job_sha'])
    return lib,card,cost

def choose(seed,arm,base,r,lib,plan,active,tasks,cards,history):
    label=f's{seed}_{arm}_p{r}'
    ctx=context(active,plan,tasks,cards,history,
          'Replan between learning rounds' if arm=='full' else 'Final deployment optimization. All training has ended.')
    ans=upper.replan(label,ctx)
    options={str(i):dict(layers=c['layers'],background=c['background']) for i,c in enumerate(ans['candidates'])}
    # An automatic contract probe supplies a common fourth candidate, even if GPT proposes no layer.
    k=KEYS[r-1]
    options['probe']=overlay(plan,k,tasks[k],cards[k]['admitted'])
    screen={i:job_for(seed,base,lib,p,'dev',EXP) for i,p in options.items()}
    exp=batch(screen)
    best=max(options,key=lambda i:exp[i]['wins'])
    proposal=options[best]
    old=parents(proposal)
    control=job_for(seed,base,lib,old,'dev',EXP)
    ep=read(submit(control).result())
    # Freeze the candidate on discovery, including whether to keep the learned modules.
    use_parent=ep['wins']>exp[best]['wins']
    proposed,chosen=(old,ep) if use_parent else (proposal,exp[best])
    conf={label:job_for(seed,base,lib,p,'dev',CONF[r-1]) for label,p in
          [('anchor',plan),('candidate',proposal),('parent',old)]}
    v=batch(conf)
    on=v['parent' if use_parent else 'candidate']
    d=chosen['wins']-active['wins']
    delta=pairs(on,v['anchor'])
    inc=pairs(on,v['parent'])
    adopted=d>0 and delta['net']>0 and inc['net']>=0
    newplan,ev=(proposed,chosen) if adopted else (plan,active)
    h=dict(round=r,adopted=adopted,exp_delta=d,confirmation=delta,vs_same_roles=inc,
           used_parent_instead=use_parent,reason=ans['candidates'][int(best)]['reason'] if best!='probe' else 'trial',
           best_plan=proposed,next_gap=ans['next_gap'],actual_plan=newplan,
           assignments={x:sum(e['planner_telemetry']['skill_step_counts'].get(x,0)>0 for e in ev['episodes'])
                        for x in KEYS})
    receipt=dict(inputs=digest(ctx),call='replan_'+label,candidates=options,best=best,
                 screen={i:j['tag'] for i,j in screen.items()},control=control['tag'],
                 confirm={i:j['tag'] for i,j in conf.items()},incumbent=plan,incumbent_eval=active['job_sha'],
                 chosen_eval=ev['job_sha'],history=h)
    exact(path(seed)/f'{arm}_plan{r}.json',receipt)
    log('plan',seed=seed,arm=arm,r=r,adopted=adopted,learned=selected(newplan),delta=delta['net'])
    return newplan,ev,h

def run_arm(seed,arm,base,initial,upfront,initial_jobs):
    full=arm=='full'
    plan,active=EMPTY,initial
    lib,cards,tasks,states,shadow={},{},{},{},{}
    history=[]
    for r,k in enumerate(KEYS,1):
        if full and r>1:
            ctx=context(active,plan,tasks,cards,history,'Learning request after actual tactical and skill feedback')
            task=upper.demand(f's{seed}_full_{k}',ctx)
            exact(path(seed)/(k+'_feedback.json'),dict(context=ctx,digest=digest(ctx),task=task))
            j=training_job(seed,base,lib,plan,r,task)
            # Same task, seed, duration, and reward, but all background teammates use the initial plan.
            other=training_job(seed,base,{},EMPTY,r,task)
            submit(j)
            submit(other)
        else:
            task=upfront[k]
            j=initial_jobs[k]
            other=j
        tasks[k]=task
        exact(path(seed)/f'{arm}_{k}_job.json',dict(training=j,shadow=other))
        lib,card,cost=evaluate_skill(seed,base,lib,plan,active,r,task,j)
        cards[k]=card
        shadow[k]=(other,card['chosen'])
        exact(path(seed)/f'{arm}_{k}_card.json',dict(cost=cost,task=task,card=card,lib=lib))
        log('card',seed=seed,arm=arm,r=r,admitted=card['admitted'],task=task['name'],net=card['vs_parent']['net'])
        if full:
            plan,active,h=choose(seed,arm,base,r,lib,plan,active,tasks,cards,history)
            history.append(h)
            states[k]=dict(plan=plan,lib=lib)
    if not full:
        # No training request after the base. All three replans occur after all three trainings.
        for r in range(1,4):
            plan,active,h=choose(seed,arm,base,r,lib,plan,active,tasks,cards,history)
            history.append(h)
    plans={arm:dict(plan=plan,lib=lib),arm+'_parent':dict(plan=parents(plan),lib=lib)}
    if full:
        shadowlib={k:dict(task=tasks[k],**read(submit(job).result())['snapshots'][version])
                    for k,(job,version) in shadow.items()}
        plans.update(replay=dict(plan=plan,lib=shadowlib),r1=states['r1'],r2=states['r2'])
        for k in KEYS:
            plans['without_'+k]=dict(plan=parents(plan,k),lib=lib)
    exact(path(seed)/f'{arm}_final.json',dict(history=history,tasks=tasks,plans=plans,lib=lib))
    return plans

def seed_run(seed):
    f=run_dir(seed)/'stage1.exit'
    while not f.exists() or f.read_text().strip() in ('','running'):time.sleep(12)
    require(f.read_text().strip()=='0','base failure')
    base=base_model(seed)
    start=job_for(seed,base,{},EMPTY,'dev',EXP)
    initial=read(submit(start).result())
    exact(path(seed)/'initial.json',dict(base=base,eval=start['tag'],diagnosis=summary(initial)))
    upfront={}
    for r,k in enumerate(KEYS,1):
        stage='Initial independent learning request' if r==1 else 'Precommit using only the base and prior untested forecasts. No new feedback.'
        ctx=context(initial,EMPTY,upfront,{},[],stage)
        label=f's{seed}_shared_r1' if r==1 else f's{seed}_precommit_{k}'
        upfront[k]=upper.demand(label,ctx)
    exact(path(seed)/'precommit.json',upfront)
    initial_jobs={k:training_job(seed,base,{},EMPTY,r,upfront[k]) for r,k in enumerate(KEYS,1)}
    for j in initial_jobs.values():submit(j)
    plans=dict(base=dict(lib={},plan=EMPTY))
    with cf.ThreadPoolExecutor(2) as executor:
        fs=[executor.submit(run_arm,seed,arm,base,initial,upfront,initial_jobs) for arm in ARMS]
        for w in cf.as_completed(fs):plans.update(w.result())
    exact(run_dir(seed)/'plans.json',plans)
    return plans
