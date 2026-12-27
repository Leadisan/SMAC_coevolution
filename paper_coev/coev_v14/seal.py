"""Audit lineage and native costs for all arms before sealing independent tests."""
from collections import Counter
import json
from pathlib import Path
from paper_coev.coev_v5.llm_driver import EventAudit,parse_json
from paper_coev.coev_v9.stage1 import assert_paired
from .common import DIR,STARTS,sha,digest,read,require,exact,run_dir,MODEL
from .study import ARMS,path,base_model,call_keys,seed_run,GAMES
from .jobs import audit,budget,JOBS,job_for
from .panels import identities,TEST,MAIN,EXP,UNIT
from .contracts import selected
from paper_coev.coev_v10.common import run_dir as v10_run_dir

def model_audit():
    keys={k for s in STARTS for arm in ARMS for k in call_keys(s,arm)}
    require(keys=={f.name for f in (DIR/'calls').iterdir()} and len(keys)==352,'calls')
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
            signature=(rec['first'],rec['initial_net'] if j['phase']=='pilot' else None)
            require(first.setdefault((j['seed'],j['round'],j['phase']),signature)==signature,'worker or actor start drift')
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
    root=v10_run_dir(s-4000)
    base=base_model(s)
    require((root/'stage1.exit').read_text().strip()=='0','stage1 incomplete')
    for phase,name,units,column in [('bc_init','bc_receipt',20000,'demo'),('s1a_atomic','receipt',180000,'skill_train'),
                                    ('s1b_coop','receipt',250000,'skill_train')]:
        q=read(root/'stage1_kbase'/phase/(name+'.json'))
        require(budget(q['journal'],8)==Counter({column:units}) and
                not excluded.intersection(x for b in q['resets'] for x in b),'base journals')
    from . import legacy
    from .jobs import pilot_for
    lib,prior=legacy.initial(s)
    old=legacy.inputs(s)
    archived=read(old[4])
    require(read(old[0])['training']['base']==base and
            budget(archived['journal'],8)==Counter(skill_train=183336)
            and not excluded.intersection(x for g in archived['resets'] for x in g),'inherited round drift')
    seed_run(s,replay=True)
    d=path(s)
    initial=read(d/'initial.json')['sources']
    costs={}
    for arm in ARMS:
        keys=call_keys(s,arm)
        train=[]
        dev=list(initial.values())
        fit=[]
        for r in (2,3):
            rec=read(d/f'{arm}_r{r}_job.json')
            j=rec['training']
            pilots=rec['pilots']
            require(pilot_for(j)==pilots[rec['chosen']],'pilot selection drift')
            menu=answer(rec['call'])
            previous=[] if arm in 'AC' else prior if r==2 else read(d/f'{arm}_plan2.json')['history']['practice_plan']
            for n,q in pilots.items():
                require(q['learner']==str(r) and q['seed']==s and q['base']==base and
                        q['lib'][str(r)]['task']==menu[n] and q['plan'][len(menu[n]['rules']):]==previous,
                        'task or partner intervention drift')
                train.append(q['tag'])
            train.append(j['tag'])
            fit.extend(rec['fit'].values())
            dev.extend(rec['screen'].values())
            item=read(d/f'{arm}_plan{r}.json')
            dev.extend(item['sources'].values())
            require(set(item['training'].values())==set(train),'unexpected training evidence')
        steps=633336+sum(checks[t]['steps'] for t in train)
        games=sum(checks[t]['n'] for t in dev+fit)
        require(steps==1000000 and games==GAMES==9344 and len(set(keys))==14,'budget')
        costs[arm]=dict(steps=steps,dev_games=games,dev_steps=sum(checks[t]['steps'] for t in dev+fit),
                        routing_steps=sum(checks[t]['steps'] for t in fit),
                        tokens={k:sum(calls[n]['usage'][k] for n in keys) for k in ('input_tokens','output_tokens')})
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
                if panel!=MAIN and name not in ('A','B','C','D','base','r1'):continue
                j=job_for(seed,base,p['lib'],p['plan'],'test',panel)
                unique[j['tag']]=j
                mapping[name]=j['tag']
            index[panel][str(seed)]=mapping
    lock=dict(jobs=list(unique.values()),index=index,dev_sha=sha(DIR/'dev_audit.json'),code_sha=sha(DIR/'study.sha256'))
    exact(DIR/'test_lock.json',lock)
    return lock
