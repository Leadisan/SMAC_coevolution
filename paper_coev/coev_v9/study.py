"""Three paired curricula. No interface from held-out evaluation back into these functions."""
from copy import deepcopy
from pathlib import Path
import time
from .stage1 import (DIR, BASE_ARCHETYPES, BASE_NEURAL_SKILLS_V9, ROUND_EXPLORE_STEPS, ROUND_HANDOVER_STEPS,
                     read, save_json, sha, digest, require, assert_paired, default_neural_kbase_program_v9,
                     insert_trial_rule_into_program_v9, task_to_trial_rule_v9, statistical_tactical_selector_v9)
from .replicas import STARTS, run_dir
from .paired import EXP, CONF, UNIT
from .feedback import capability, substitute, effect
from .measure import admission, opportunities
from .exploration import propose_auto
from .dispatch import batch, exact, eval_job, submit, path_for
from . import upper

BASE=default_neural_kbase_program_v9()
ARMS=('full','decoupled','precommit')
SIDS=['new_1','new_2','new_3']
SLOTS={sid:i for i,sid in enumerate(BASE_NEURAL_SKILLS_V9)}
META={sid:dict(slot=i,source='K_base',archetype=BASE_ARCHETYPES[sid],admitted=True) for sid,i in SLOTS.items()}

def focus_program():
    prog=deepcopy(BASE)
    prog.update(plan_name='kbase_focus_only',tactical_rules=[],
                default_fallback=dict(skill_id='sk_focus_fire',role='primary',goal_mode='weakest_enemy'))
    return prog

def compact(obj):
    if isinstance(obj,dict):
        return {k:compact(v) for k,v in obj.items() if k!='close_losses_ret12p'}
    if isinstance(obj,list):
        return [compact(x) for x in obj]
    return obj

def evidence(prog,ev,others,cards,meta,history):
    data=compact(upper.evidence(prog,ev,others,cards,meta))
    examples={}
    starts={}
    for ep in ev['episodes']:
        t=ep['planner_telemetry']
        cell=t['opening_cell']
        if 'switch_trace' not in t:
            continue
        trace=t['switch_trace']
        key=cell+('_immediate_contact' if trace[0]['visible'] else '_no_contact_yet')
        group=starts.setdefault(key,dict(n=0,wins=0,isolated=0))
        group['n']+=1
        group['wins']+=int(ep['won'])
        group['isolated']+=int(trace[0]['isolated'])
        if not ep['won'] and cell not in examples:
            death=ep['diag']['first_death_step']
            i=next((k for k,a in enumerate(trace) if a['t']>=death),len(trace)-1)
            examples[cell]=dict(first_death_step=death,near_first_loss=trace[max(0,i-1):i+1])
    data.update(opening_contact=starts,failure_examples=examples,history=history)
    return data

def decision_dir(seed):
    return run_dir(seed)/'decisions'

def base_for(seed):
    base=run_dir(seed)/'stage1_kbase'
    rec=read(base/'s1b_coop/receipt.json')
    auth=read(base/'s1a_atomic/receipt.json')
    bc=read(base/'bc_init/bc_receipt.json')
    require(sha(bc['v9_bc_ckpt'])==bc['v9_bc_sha']==auth['init_sha'] and
            sha(auth['ckpt'])==auth['final_sha']==rec['init_sha'] and sha(rec['ckpt'])==rec['final_sha'],
            'base lineage mismatch')
    require((bc['demo_steps'],auth['total_native_steps'],rec['total_native_steps'])==(20000,180000,250000),'base steps')
    return dict(ckpt=rec['ckpt'],ckpt_sha=rec['final_sha'],slots=SLOTS)

def prepare(seed):
    base=run_dir(seed)/'stage1_kbase'
    while not (base/'s1b_coop/receipt.json').exists():
        status=base.parent/'stage1.exit'
        require(not status.exists() or int(status.read_text())==0,'base training stopped')
        time.sleep(15)
    model=base_for(seed)
    jobs={k:eval_job(f's{seed}_base_{k}',p,prog,model) for k,p,prog in
          [('exp',EXP,BASE),('focus',EXP,focus_program()),('p0','p0_audit_48',BASE)]}
    result=batch(jobs)
    p0=result['p0']
    parallel=sum(e['planner_telemetry']['parallel_group_rate'] for e in p0['episodes'])/p0['n']
    repeats=0
    for ep in p0['episodes']:
        seen,last=set(),{}
        repeated=False
        for frame in ep['planner_telemetry']['switch_trace']:
            for i,sid,_,_ in frame['assignment']:
                if last.get(i)!=sid and (i,sid) in seen:
                    repeated=True
                seen.add((i,sid))
                last[i]=sid
        repeats+=repeated
    require(parallel>.15 and repeats>0,'no actual parallelism or re-entry')
    start=evidence(BASE,result['exp'],{'focus_only':result['focus']},{},META,[])
    exact(decision_dir(seed)/'base.json',dict(model=model,parallel=parallel,episodes_reentered=repeats,evidence=start))
    return model,result['exp'],start

def initial_tasks(seed,active,initial):
    # Commit all three open-loop requests before the first guided gradient update.
    tomorrow=deepcopy(initial)
    tasks=[]
    for r in range(1,4):
        if r>1:
            tomorrow['instruction']='precommit. No new training or feedback. Previously requested skills are untested.'
        name=f's{seed}_shared_r1' if r==1 else f's{seed}_precommit_r{r}'
        task=upper.demand(name,tomorrow,list(SLOTS),active)
        tasks.append(task)
        tomorrow['skill_library'][SIDS[r-1]]=dict(task=task,admitted=False,source='planned_only')
    exact(decision_dir(seed)/'precommit.json',dict(tasks=tasks,initial_digest=digest(initial)))
    return tasks

def train_round(seed,arm,r,model,meta,prog):
    sid=SIDS[r-1]
    key='shared' if arm!='decoupled' and r==1 else arm
    tag=f's{seed}_{key}_r{r}'
    model=dict(model,slots={k:m['slot'] for k,m in meta.items()})
    receipts={}
    for phase,steps in [('explore',ROUND_EXPLORE_STEPS[r-1]),('joint',ROUND_HANDOVER_STEPS[r-1])]:
        job=dict(kind='train',tag=tag+'_'+phase,seed=seed,round=r,phase=phase,sid=sid,
                 meta=meta,program=prog,**model)
        rec=read(submit(job).result())
        require(rec['total_native_steps']==steps and rec['dead_slots_in_mask']==0 and
                rec['actor_updates']>0 and rec['trainable_max_delta']>0 and
                (phase=='joint' or rec['max_frozen_skill_drift']==0),'actor/lineage failure')
        model=dict(model,ckpt=rec['ckpt'],ckpt_sha=rec['final_sha'])
        receipts[phase]={k:rec[k] for k in ('init_sha','final_sha','total_native_steps','actor_updates',
            'trainable_agent_steps_total','trainable_max_delta','dead_slots_in_mask','max_frozen_skill_drift')}
        receipts[phase]['new_skill_live_steps']=rec['skill_steps_total'][sid]
    return model,receipts

def probe(seed,arm,r,program,model,meta):
    """Never compare a stale checkpoint to infer a newly trained slot's value."""
    tag=f's{seed}_{"shared" if arm!="decoupled" and r==1 else arm}_r{r}'
    sid=SIDS[r-1]
    unit_ids=SIDS if r==3 else [sid]
    jobs={}
    for name in unit_ids:
        task=meta[name]['task']
        rule=insert_trial_rule_into_program_v9(BASE,name,task)
        parent=substitute(rule,{name:task['parent_skill_id']})
        for kind,p in [('new',rule),('parent',parent)]:
            label='unit_'+name+'_'+kind
            jobs[label]=eval_job(tag+'_'+label,UNIT[r-1],p,model,task)
    local=batch(jobs)
    for name in unit_ids:
        gate=admission(local['unit_'+name+'_new'],local['unit_'+name+'_parent'],name)
        meta[name].update(admitted=gate['admitted'],unit=gate,unit_round=r)
    # If re-verification fails when joint training changes an older slot, fall back to its parent.
    blocked={s:m['task']['parent_skill_id'] for s,m in meta.items() if not m['admitted']}
    active=substitute(program,blocked)
    tasks={'active':active}
    for name in unit_ids:
        task=meta[name]['task']
        ref=active if name==sid else BASE
        p=insert_trial_rule_into_program_v9(ref,name,task)
        tasks[name]=p
        tasks[name+'_parent']=substitute(p,{name:task['parent_skill_id']})
    if r==3:
        tasks['default']=BASE
    results=batch({k:eval_job(tag+'_probe_'+k,EXP,p,model) for k,p in tasks.items()})
    cards={}
    for name in unit_ids:
        ref=results['active' if name==sid else 'default']
        cards[name]=capability(ref,results[name+'_parent'],results[name],name,meta[name],Path(model['ckpt']))
        cards[name]['reference_program']='current' if name==sid else 'kbase_default'
        cards[name]['local_check']=meta[name]['unit']
    return active,results,cards,tasks

def compare_plans(ev,active):
    return dict(wins=ev['wins'],**effect(ev,active),
                actions_changed=sum(a['planner_telemetry']['actions_sha256']!=b['planner_telemetry']['actions_sha256']
                                    for a,b in zip(ev['episodes'],active['episodes'])))

def choose(seed,arm,r,model,meta,active,ev,context):
    tag=f's{seed}_{arm}_plan{r}'
    allowed=[k for k,m in meta.items() if m['admitted']]
    proposals=upper.replan(tag,context,allowed,guided=(arm!='decoupled'))
    require(len(proposals)==3,'planning budget')
    options={str(i):p for i,p in enumerate(proposals)}
    exp=batch({k:eval_job(tag+'_exp'+k,EXP,p,model) for k,p in options.items()})
    # With a tie on discovery prefer the first proposal. Keep the incumbent if either test ties.
    winner=max(options,key=lambda k:exp[k]['wins'])
    conf=batch({k:eval_job(tag+'_conf_'+k,CONF,p,model)
                for k,p in [('anchor',active),('winner',options[winner])]})
    trial=compare_plans(conf['winner'],conf['anchor'])
    delta={k:compare_plans(e,ev) for k,e in exp.items()}
    accept=bool(delta[winner]['net']>0 and trial['net']>0)
    chosen,after=(options[winner],exp[winner]) if accept else (active,ev)
    record=dict(round=r,ckpt_sha=model['ckpt_sha'],context_sha=digest(context),available=allowed,
                anchor=active,proposals=options,discovery=delta,winner=winner,confirmation=trial,
                adopted=accept,chosen=chosen,anchor_wins=ev['wins'],chosen_wins=after['wins'])
    exact(decision_dir(seed)/(tag+'.json'),record)
    print('[dev decision]',tag,'adopted',accept,'discovery',ev['wins'],after['wins'],
          'confirmation',trial['saved'],trial['lost'],flush=True)
    history=dict(round=r,adopted=accept,explore=delta[winner],calibration=trial,
                 best_attempt=options[winner]['rationale'],current=chosen['plan_name'])
    return chosen,after,history,{'prior':ev,**{'alternative_'+k:e for k,e in exp.items()}}

def plan_only(seed,model,active,initial):
    history=[]
    ctx=initial
    prog=BASE
    for r in range(1,4):
        prog,active,record,others=choose(seed,'planning',r,model,META,prog,active,ctx)
        history.append(record)
        ctx=evidence(prog,active,others,{},META,history)
    exact(decision_dir(seed)/'planning.json',dict(model=model,program=prog,history=history))
    return dict(model=model,program=prog)

def run_arm(seed,arm,base,initial_eval,initial,planned=None):
    require(arm in ARMS,'arm')
    meta=deepcopy(META)
    current,active,ctx=BASE,initial_eval,initial
    model=base
    history,used,card_archive=[],[],{}
    plans={}
    programs=[]
    for r,sid in enumerate(SIDS,1):
        if arm=='decoupled':
            task,scores=propose_auto(active,list(SLOTS),used)
        else:
            task=planned[r-1] if (arm=='precommit' or r==1) else upper.demand(f's{seed}_full_r{r}',ctx,list(SLOTS),active)
            scores=None
        used.append(task['behavior_archetype'])
        meta[sid]=dict(slot=len(meta),task=task,archetype=task['behavior_archetype'],source=f'round_{r}',admitted=False)
        trial=insert_trial_rule_into_program_v9(current,sid,task)
        req=dict(task=task,anchor=current,training_program=trial,model_before=model,scores=scores,
                 demand_context_sha=digest(ctx) if arm=='full' else None,
                 forecast=opportunities(task,initial_eval if arm=='precommit' else active))
        exact(decision_dir(seed)/f'{arm}_r{r}_request.json',req)
        # Do not allow future mutations of meta to alter a queued optimizer call.
        model,receipts=train_round(seed,arm,r,model,deepcopy(meta),trial)
        current,probes,cards,probe_plans=probe(seed,arm,r,current,model,meta)
        active=probes['active']
        for s,card in cards.items():
            card['measured_round']=r
            card_archive[s]=card
        cards[sid]['training']=receipts
        diagnostic={k:v for k,v in probes.items() if k!='active'}
        ctx=evidence(current,active,diagnostic,deepcopy(card_archive),deepcopy(meta),list(history))
        exact(decision_dir(seed)/f'{arm}_r{r}_evidence.json',ctx)
        before=current
        if arm=='full':
            current,active,h,others=choose(seed,arm,r,model,meta,current,active,ctx)
            h.update(new_skill=sid,admitted=meta[sid]['admitted'],paired_slot=cards[sid]['learned_slot']['paired_vs_reference'])
            history.append(h)
            ctx=evidence(current,active,others,deepcopy(card_archive),deepcopy(meta),list(history))
            if r==1:
                plans['full_r1']=dict(model=model,program=current)
        else:
            history.append(dict(training_round=r,skill=sid,unit=meta[sid]['unit'],
                effect=cards[sid]['learned_slot']['paired_vs_reference'],current=current['plan_name']))
        programs.append(current)
        exact(decision_dir(seed)/f'{arm}_r{r}_state.json',dict(model=model,meta=meta,history=history,
              program=current,training=receipts,active_wins=active['wins'],round=r))
    if arm=='decoupled':
        # The nonlanguage selector sees the final auto library and the same local admission gate.
        entries={s:(probes[s],probe_plans[s]['tactical_rules'][0]) for s in SIDS if meta[s]['admitted']}
        stat=statistical_tactical_selector_v9(BASE,probes['active'],entries)
        plans['explore_only']=dict(model=model,program=stat)
    if arm!='full':
        for r in range(1,4):
            before=current
            ctx=evidence(current,active,diagnostic,deepcopy(card_archive),deepcopy(meta),list(history))
            current,active,h,diagnostic=choose(seed,arm,r,model,meta,current,active,ctx)
            history.append(h)
    parents={s:meta[s]['task']['parent_skill_id'] for s in SIDS}
    plans[arm]=dict(model=model,program=current)
    plans[arm+'_default']=dict(model=model,program=BASE)
    plans[arm+'_parent']=dict(model=model,program=substitute(current,parents))
    if arm=='full':
        plans['full_prior']=dict(model=model,program=before)
        # The round-one deployment on the final library, with declined slots safely substituted.
        plans['full_r1_latest']=dict(model=model,program=substitute(programs[0],{s:v for s,v in parents.items() if not meta[s]['admitted']}))
    exact(decision_dir(seed)/(arm+'_final.json'),dict(plans=plans,meta=meta,history=history))
    return plans
