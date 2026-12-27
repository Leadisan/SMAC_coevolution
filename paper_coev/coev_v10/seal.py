"""Audit lineage and native costs for all arms before sealing independent tests."""
from collections import Counter
import json
from pathlib import Path
from paper_coev.coev_v5.llm_driver import EventAudit,parse_json
from paper_coev.coev_v9.stage1 import assert_paired
from .common import DIR,STARTS,sha,digest,read,require,exact,run_dir,MODEL
from .contracts import EMPTY,selected,parents
from .evidence import admit,windows,pairs
from .study import ARMS,KEYS,path,training_job,base_model
from .jobs import audit,budget,JOBS,job_for
from .panels import identities,TEST,MAIN,EXP,UNIT,CONF

def call_keys(seed,arm):
    d=[f'demand_s{seed}_shared_r1',f'demand_s{seed}_{arm}_r2',f'demand_s{seed}_{arm}_r3']
    return d+[f'replan_s{seed}_{arm}_p{i}' for i in (1,2,3)]

def model_audit():
    keys={k for s in STARTS for arm in ARMS for k in call_keys(s,arm)}
    require(keys=={f.name for f in (DIR/'calls').iterdir()} and len(keys)==88,'calls')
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
    root=run_dir(s)
    base=base_model(s)
    require((root/'stage1.exit').read_text().strip()=='0','stage1 incomplete')
    for phase,name,units,column in [('bc_init','bc_receipt',20000,'demo'),('s1a_atomic','receipt',180000,'skill_train'),
                                    ('s1b_coop','receipt',250000,'skill_train')]:
        q=read(root/'stage1_kbase'/phase/(name+'.json'))
        require(budget(q['journal'],8)==Counter({column:units}) and
                not excluded.intersection(x for b in q['resets'] for x in b),'base journals')
    d=path(s)
    pre=read(d/'precommit.json')
    plans=read(root/'plans.json')
    init=read(d/'initial.json')
    require(init['base']==base and init['eval']==job_for(s,base,{},EMPTY,'dev',EXP)['tag'],'different initialization')
    costs={}
    for arm in ARMS:
        keys=call_keys(s,arm)
        full=arm=='full'
        final=read(d/f'{arm}_final.json')
        lib,plan={},EMPTY
        start=init['eval']
        train=[]
        dev=[]
        shadows={}
        for r,k in enumerate(KEYS,1):
            task=answer(keys[r-1])
            if not full or r==1:require(task==pre[k],'uncommitted task')
            else:
                feedback=read(d/f'{k}_feedback.json')
                require(feedback['context']['current']==plan and feedback['task']==task and
                    feedback['context']['history']==final['history'][:r-1] and
                    feedback['context']['cards'][KEYS[r-2]]==read(d/f'{arm}_r{r-1}_card.json')['card'],
                    'missing actual feedback')
                prompt=DIR/'calls'/keys[r-1]
                require(json.dumps(feedback['context'],sort_keys=True) in
                        (prompt/read(prompt/'accepted.json')['attempt']/'prompt.txt').read_text(),'feedback not delivered')
            assignment=read(d/f'{arm}_{k}_job.json')
            tj=training_job(s,base,lib,plan,r,task)
            shadow=training_job(s,base,{},EMPTY,r,task)
            require(tj==assignment['training']==recorded(tj['tag']) and shadow==assignment['shadow']==recorded(shadow['tag']),
                    'different training contract')
            train.append(tj['tag'])
            meta=read(d/f'{arm}_{k}_card.json')
            c,cost=meta['card'],meta['cost']
            require(task==meta['task']==final['tasks'][k] and cost['reference']==checks[start]['job']
                    and cost['train']==tj['tag'],'card lineage')
            best=max(('late','early'),key=lambda z:result(cost['probes'][z])['wins'])
            require(best==c['chosen'] and c['measurement_context']==plan,'checkpoint selection')
            lib[k]=dict(task=task,**result(tj['tag'])['snapshots'][best])
            shadows[k]=dict(task=task,**result(shadow['tag'])['snapshots'][best])
            require(lib==meta['lib'],'library mutation')
            probe=tj['plan']
            for j,tag in cost['probes'].items():
                stage=lib if j=='parent' else {**lib,k:dict(task=task,**result(tj['tag'])['snapshots'][j])}
                require(tag==job_for(s,base,stage,parents(probe,k) if j=='parent' else probe,'dev',EXP)['tag'],'probe')
            for j,tag in cost['unit'].items():
                require(tag==job_for(s,base,lib,parents(probe,k) if j=='parent' else probe,'dev',UNIT[r-1])['tag'],'unit')
            w=windows(result(cost['unit']['new']),result(cost['unit']['parent']),k)
            require(w==c['unit'] and c['admitted']==admit(w),'gate mismatch')
            dev.extend([*cost['probes'].values(),*cost['unit'].values()])
            if full:
                plan,start=check_plan(s,arm,r,base,plan,start,lib,dev,checks)
        if not full:
            for r in range(1,4):
                plan,start=check_plan(s,arm,r,base,plan,start,lib,dev,checks)
        require(plans[arm]==dict(plan=plan,lib=lib) and plans[arm+'_parent']==dict(plan=parents(plan),lib=lib)
              and final['lib']==lib and final['plans']=={k:plans[k] for k in final['plans']},'final mismatch')
        if full:
            require(plans['replay']==dict(plan=plan,lib=shadows),'shadow mismatch')
            for k in KEYS:
                require(plans['without_'+k]==dict(plan=parents(plan,k),lib=lib),'skill replacement mismatch')
        n=sum(checks[t]['n'] for t in dev)
        steps=sum(checks[t]['steps'] for t in train)+450000
        require(steps==1000000 and n==7104 and len(keys)==6,'cost mismatch')
        costs[arm]=dict(train=steps,games=n,dev_steps=sum(checks[t]['steps'] for t in dev),
             common_steps=checks[init['eval']]['steps'],accepted=len(keys),attempts=sum(calls[k]['attempts'] for k in keys),
             tokens={f:sum(calls[k]['usage'][f] for k in keys) for f in ('input_tokens','output_tokens')})
    return costs

def check_plan(s,arm,r,base,plan,start,lib,dev,checks):
    d=path(s)
    a=read(d/f'{arm}_plan{r}.json')
    ans=answer(a['call'])
    require(a['incumbent']==plan and a['incumbent_eval']==checks[start]['job'] and
           a['call']==f'replan_s{s}_{arm}_p{r}','broken incumbent')
    for j,c in enumerate(ans['candidates']):
        require(a['candidates'][str(j)]==dict(layers=c['layers'],background=c['background']),'plan proposal')
    for j,p in a['candidates'].items():
        require(all(read(d/f'{arm}_{k}_card.json')['card']['admitted'] for k in selected(p)),'unadmitted option')
        require(a['screen'][j]==job_for(s,base,lib,p,'dev',EXP)['tag'],'screen')
    best=max(('0','1','2','probe'),key=lambda j:result(a['screen'][j])['wins'])
    p=a['candidates'][best]
    require(a['best']==best and a['control']==job_for(s,base,lib,parents(p),'dev',EXP)['tag'],'selection')
    for name,prog in [('anchor',plan),('candidate',p),('parent',parents(p))]:
        require(a['confirm'][name]==job_for(s,base,lib,prog,'dev',CONF[r-1])['tag'],'confirmation')
    use_parent=result(a['control'])['wins']>result(a['screen'][best])['wins']
    pick=a['control'] if use_parent else a['screen'][best]
    on=result(a['confirm']['parent' if use_parent else 'candidate'])
    delta=pairs(on,result(a['confirm']['anchor']))
    inc=pairs(on,result(a['confirm']['parent']))
    keep=result(pick)['wins']>result(start)['wins'] and delta['net']>0 and inc['net']>=0
    if keep:plan,start=(parents(p) if use_parent else p),pick
    h=a['history']
    require(a['chosen_eval']==checks[start]['job'] and h['actual_plan']==plan and h['adopted']==keep and
            h['confirmation']==delta and h['vs_same_roles']==inc,'decision mismatch')
    dev.extend([*a['screen'].values(),a['control'],*a['confirm'].values()])
    return plan,start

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
                if panel!=MAIN and name not in ('full','precommit','full_parent'):continue
                j=job_for(seed,base,p['lib'],p['plan'],'test',panel)
                unique[j['tag']]=j
                mapping[name]=j['tag']
            index[panel][str(seed)]=mapping
    lock=dict(jobs=list(unique.values()),index=index,dev_sha=sha(DIR/'dev_audit.json'),code_sha=sha(DIR/'study.sha256'))
    exact(DIR/'test_lock.json',lock)
    return lock
