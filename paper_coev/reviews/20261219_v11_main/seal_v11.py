"""Audit lineage and native costs for all arms before sealing independent tests."""
from collections import Counter
import json
from pathlib import Path
from paper_coev.coev_v5.llm_driver import EventAudit,parse_json
from paper_coev.coev_v9.stage1 import assert_paired
from paper_coev.coev_v11.common import DIR,STARTS,sha,digest,read,require,exact,run_dir,MODEL
from paper_coev.coev_v11.contracts import uniform,KEYS,selected,retain
from paper_coev.coev_v11.study import ARMS,path,make_training,base_model,entry,demand_key,plan_key,measure_jobs,plan_from,plans_for
from paper_coev.coev_v11.jobs import audit,budget,JOBS,job_for
from paper_coev.coev_v11.panels import identities,TEST,MAIN,EXP,UNIT
from paper_coev.coev_v11.evidence import pairs,matrix,diagnosis,route
from paper_coev.coev_v10.common import run_dir as v10_run_dir

def call_keys(seed,arm):
    return [demand_key(seed,arm,r) for r in (1,2,3)]+[plan_key(seed,arm,r) for r in (1,2,3)]

def model_audit():
    keys={k for s in STARTS for arm in ARMS for k in call_keys(s,arm)}
    require(keys=={f.name for f in (DIR/'calls').iterdir()} and len(keys)==80,'calls')
    sessions=set()
    info={}
    for k in sorted(keys):
        folder=DIR/'calls'/k
        a=read(folder/'accepted.json')
        f=folder/a['attempt']
        q,m=read(f/'request.json'),read(f/'result.json')
        args=q['argv']
        require(args[args.index('--model')+1]==MODEL==q['model_requested']==a['model_requested']
            and 'model_reasoning_effort="high"' in args and a['effort']==m['effort']=='high'
            and m['status']=='complete' and m['returncode']==0 and m['provider']=='codex'
            and m['model_reported'] in (None,MODEL),'model mismatch')
        schema=read(f/'schema.json')
        require(sha(f/'prompt.txt')==m['prompt_sha256']==q['prompt_sha256'] and
            digest(schema)==m['schema_sha256'] and sha(f/'events.jsonl')==m['events_sha256']
            and digest(a['answer'])==m['response_sha256'],'inference drift')
        stream=EventAudit('codex',MODEL,Path(m['cwd']),schema)
        for line in (f/'events.jsonl').read_text().splitlines():stream.feed(parse_json(line))
        require(stream.result()==a['answer']==read(f/'response.json') and stream.session==m['conversation_id']
            and stream.session not in sessions and stream.usage==a['usage']==m['usage'],'invalid event stream')
        sessions.add(stream.session)
        info[k]=dict(sha=sha(folder/'accepted.json'),prompt=m['prompt_sha256'],usage=a['usage'],
             attempts=len(list(folder.glob('attempt_*'))),reported=m['model_reported'])
    return info

def audit_records(jobs,excluded):
    matched={}
    checks={}
    first={}
    for j in jobs:
        tag=j['tag']
        rec=audit(j,True)
        if j['kind']=='train':
            require(not excluded.intersection(x for group in rec['resets'] for x in group),'overlapping training config')
            signature=(rec['first'],rec['initial_net'])
            require(first.setdefault((j['seed'],j['round']),signature)==signature,'worker or actor start drift')
        else:
            rows=[{k:e[k] for k in ['case_id','seed','strict_restart','initial_state_hash']} for e in rec['episodes']]
            ref=matched.setdefault(j['panel'],dict(episodes=rows))
            assert_paired(ref,rec)
        checks[tag]=dict(sha=sha(JOBS/tag/'result.json'),n=rec.get('n',0),steps=sum(rec['steps'].values()),
                         job=digest(j))
    return checks

def answer(label):return read(DIR/'calls'/label/'accepted.json')['answer']
def result(tag):return read(JOBS/tag/'result.json')
def recorded(tag):return read(JOBS/tag/'job.json')

def audit_seed(s,checks,calls,excluded):
    root=v10_run_dir(s-1000)
    base=base_model(s)
    require((root/'stage1.exit').read_text().strip()=='0','stage1 incomplete')
    for phase,name,units,column in [('bc_init','bc_receipt',20000,'demo'),('s1a_atomic','receipt',180000,'skill_train'),
                                    ('s1b_coop','receipt',250000,'skill_train')]:
        q=read(root/'stage1_kbase'/phase/(name+'.json'))
        require(budget(q['journal'],8)==Counter({column:units}) and
                not excluded.intersection(x for b in q['resets'] for x in b),'base journals')
    d=path(s)
    pre=read(d/'precommit.json')
    plans=read(run_dir(s)/'plans.json')
    init=read(d/'initial.json')
    def check(job):
        tag=job['tag']
        require(checks[tag]['job']==digest(job),'bad job pointer '+tag)
        return tag
    base_job=check(job_for(s,base,{},uniform(),'dev',EXP))
    diag=diagnosis(result(base_job))
    require(init==dict(base=base,eval=base_job,diagnosis=diag),'initial inputs')
    require(len(pre)==3 and {t['skill'] for t in pre}==set(KEYS),'incomplete precommit')
    costs={}
    final={}
    for arm in ARMS:
        keys=call_keys(s,arm)
        full=arm=='full'
        plan=uniform()
        lib={}
        replay={}
        history=[]
        train=[]
        dev=[base_job]
        feedback=diag
        for r in (1,2,3):
            k0=keys[r-1]
            task=answer(k0)
            k=task['skill']
            require(k not in lib and (r>1 or k=='M'),'duplicate task')
            if not full or r==1:require(task==pre[r-1],'precommit')
            prompt_dir=DIR/'calls'/k0
            attempt=read(prompt_dir/'accepted.json')['attempt']
            prompt=(prompt_dir/attempt/'prompt.txt').read_text()
            if full and r>1:
                require(json.dumps(feedback,sort_keys=True) in prompt,'measured feedback missing')
            else:
                require(json.dumps(diag,sort_keys=True) in prompt and '"last_unit"' not in prompt,'premature feedback')
            old=read(d/f'{arm}_r{r}_job.json')
            j=make_training(s,base,lib if full else {},plan if full else uniform(),r,task)
            control=make_training(s,base,{},uniform(),r,task)
            require(old==dict(training=j,shadow=control,feedback=digest(feedback) if full else None),'training lineage')
            train.append(check(j))
            tr=result(j['tag'])
            require(tr['stats']['agents']==tr['stats']['active'] and tr['stats']['active']>0,'inactive')
            lib[k]=entry(task,tr)
            if full:replay[k]=entry(task,result(check(control)))
            probes,units=measure_jobs(s,base,lib,plan,r,k)
            grid={a:check(v) for a,v in probes.items()}
            unit={a:check(v) for a,v in units.items()}
            dev.extend([*grid.values(),*unit.values()])
            # Reconstruct actual plan, feedback and counterfactuals from raw trajectories.
            rr=read(d/f'{arm}_plan{r}.json')
            values={a:result(tag) for a,tag in grid.items()}
            test=pairs(result(unit['new']),result(unit['old']),skill=k)
            adm=test['active_unit'].get('active',0)>=8 and test['active_unit'].get('changed',0)>=3
            eligible=[x['skill'] for x in history if x['measurable']]+([k] if adm else [])
            before=route(values,plan)
            evidence=matrix(values,plan,k)
            ctx=dict(current=plan,current_losses=diagnosis(before),tasks={a:v['task'] for a,v in lib.items()},
                new=k,eligible=eligible,history=history,training_coverage=tr['stats'],unit=test,exploration=evidence)
            call=keys[r+2]
            p=DIR/'calls'/call
            require(json.dumps(ctx,sort_keys=True) in (p/read(p/'accepted.json')['attempt']/'prompt.txt').read_text(),'replan input')
            ans=answer(call)
            after=plan_from(ans)
            require(set(selected(after))<=set(eligible),'unmeasured role deployed')
            out=route(values,after)
            delta=pairs(out,before)
            h=dict(skill=k,measurable=adm,plan=after,previous=plan,unit=test['groups']['all'],active=test['active_unit'],
                from_prior=delta['groups']['all'],replan=ans)
            feedback=dict(last_unit=test,paired_cases=delta,prior_combinations=evidence,actual_team=after,losses=diagnosis(out))
            require(digest(rr)==digest(dict(ctx=digest(ctx),call=call,grid=grid,unit=unit,history=h,feedback=feedback)),'feedback mismatch')
            history.append(h)
            plan=after
        final[arm]=dict(plan=plan,lib=lib,history=history,replay=replay)
        require(digest(read(d/f'{arm}_final.json'))==digest(final[arm]),'uncommitted plan')
        games=sum(checks[tag]['n'] for tag in dev)
        steps=450000+sum(checks[tag]['steps'] for tag in train)
        require(games==3648 and steps==1000000 and len(keys)==6,'cost')
        costs[arm]=dict(steps=steps,dev_games=games,dev_steps=sum(checks[tag]['steps'] for tag in dev),
                 tokens={k:sum(calls[name]['usage'][k] for name in keys) for k in ['input_tokens','output_tokens']})
    require(digest(plans)==digest(plans_for(final['full'],final['precommit'])),'mapping changed')
    return costs
def audit_dev():
    calls=model_audit()
    disjoint=identities()
    jobs=[read(p) for p in sorted(JOBS.glob('s*/job.json')) if '_test_' not in p.parent.name]
    checks=audit_records(jobs,disjoint)
    costs={str(s):audit_seed(s,checks,calls,disjoint) for s in STARTS}
    return dict(calls=calls,checks=checks,costs=costs,plans={str(s):sha(run_dir(s)/'plans.json') for s in STARTS},
             decisions={str(f.relative_to(DIR)):sha(f) for f in DIR.glob('seeds/s*/decisions/*.json')})

def seal():
    a=audit_dev()
    exact(DIR/'dev_audit.json',a)
    unique={}
    index={}
    for panel in TEST:
        index[panel]={}
        for seed in STARTS:
            plans=read(run_dir(seed)/'plans.json')
            base=base_model(seed)
            mapping={}
            for name,p in sorted(plans.items()):
                if panel!=MAIN and name not in ('full','precommit','base','r1'):continue
                j=job_for(seed,base,p['lib'],p['plan'],'test',panel)
                unique[j['tag']]=j
                mapping[name]=j['tag']
            index[panel][str(seed)]=mapping
    lock=dict(jobs=list(unique.values()),index=index,dev_sha=sha(DIR/'dev_audit.json'),code_sha=sha(DIR/'study.sha256'))
    exact(DIR/'test_lock.json',lock)
    return lock
