"""Rebuild provenance, check budgets, and lock all model / deployment pairs before blind evaluation."""
from collections import Counter
import json
from pathlib import Path
from paper_coev.coev_v5.ledger_env import read_journal
from paper_coev.coev_v5.llm_driver import EventAudit, parse_json
from paper_coev.coev_v5.protocol_v5 import _identity
from paper_coev.protocol import case_to_spec
from .stage1 import (DIR, MODEL, ROOT, require, read, digest, sha, assert_paired, insert_trial_rule_into_program_v9)
from .dispatch import check, exact, eval_job, JOBS, path_for
from .paired import DEV, TEST, PRETEST, panel_for
from .replicas import STARTS, run_dir
from .study import ARMS, BASE, SIDS, base_for, decision_dir

def journals(path,n):
    counts=Counter()
    workers=sorted(Path(path).glob('worker_*.steps'))
    require(len(workers)==n,'missing journals '+str(path))
    for p in workers:
        counts.update(read_journal(p))
    return counts

def audit_calls():
    sessions=set()
    totals={}
    for folder in sorted((DIR/'calls').glob('*')):
        a=read(folder/'accepted.json')
        d=folder/a['attempt']
        req=read(d/'request.json')
        m=read(d/'result.json')
        args=req['argv']
        schema=read(d/'schema.json')
        require(args[args.index('--model')+1]==MODEL==req['model_requested']==a['model_requested'] and
                'model_reasoning_effort="high"' in args and m['effort']==a['effort']=='high' and
                m['status']=='complete' and m['returncode']==0 and m['provider']=='codex' and
                m['model_reported'] in (None,MODEL) and m['usage']==a['usage'],'LLM request provenance')
        require(req['prompt_sha256']==sha(d/'prompt.txt') and m['schema_sha256']==digest(schema) and
                sha(d/'events.jsonl')==m['events_sha256'] and digest(a['answer'])==m['response_sha256'],
                'LLM artifact changed')
        audit=EventAudit('codex',MODEL,Path(m['cwd']),schema)
        for line in (d/'events.jsonl').read_text().splitlines():
            audit.feed(parse_json(line))
        require(audit.result()==a['answer']==read(d/'response.json') and audit.session==m['conversation_id']
                and audit.session not in sessions and audit.usage==m['usage'],'LLM stream mismatch')
        sessions.add(audit.session)
        totals[folder.name]=dict(attempts=len(list(folder.glob('attempt_*'))),usage=a['usage'],
            accepted_sha=sha(folder/'accepted.json'),prompt_sha=m['prompt_sha256'],model_reported=m['model_reported'])
    return totals

def calls_for(seed,arm):
    names=[]
    for r in (1,2,3):
        key=f's{seed}_{arm}_plan{r}'
        if arm=='decoupled':
            names.append('analysis_'+key)
        elif arm!='planning':
            names.append(f'demand_s{seed}_{"shared" if r==1 else arm}_r{r}')
        names.append('replan_'+key)
    return names

def tags_for(seed,arm):
    tags=[]
    for r in (1,2,3):
        key=f's{seed}_{"shared" if r==1 and arm!="decoupled" else arm}_r{r}'
        for sid in (SIDS if r==3 else [SIDS[r-1]]):
            tags.extend([key+'_unit_'+sid+'_'+mode for mode in ('new','parent')])
        ks=['active',SIDS[r-1],SIDS[r-1]+'_parent']
        if r==3:
            ks+=['default',SIDS[0],SIDS[0]+'_parent',SIDS[1],SIDS[1]+'_parent']
        tags.extend([key+'_probe_'+name for name in ks])
        tags.extend([f's{seed}_{arm}_plan{r}_'+mode for mode in ('exp0','exp1','exp2','conf_anchor','conf_winner')])
    require(len(tags)==39 and len(set(tags))==39,'development cost accounting')
    return tags

def audit_job(root,pairs):
    job=read(root/'input.json')
    rec=check(job,read(root/'result.json'))
    mark=read(root/'success.json')
    require(job['tag']==root.name and sha(job['ckpt'])==job['ckpt_sha'] and mark['code']==0 and
            mark['receipt_sha']==sha(root/'result.json') and mark['job_sha']==digest(job),'job receipt integrity')
    training=job['kind']=='train'
    counts=journals(rec['journal'],8 if training else 16)
    require(counts==Counter(rec['ledger' if training else 'steps']),'journal mismatch')
    if not training:
        panel=job['panel']
        ref=pairs.setdefault(panel,{'episodes':[dict(case_id=e['case_id'],seed=e['seed'],
                initial_state_hash=e['initial_state_hash'],strict_restart=e['strict_restart']) for e in rec['episodes']]})
        assert_paired(ref,rec)
    return dict(n=rec.get('n',0),steps=sum(counts.values()),sha=mark['receipt_sha'],input=mark['job_sha'])

def train_lineage(seed,arm,panels,starts):
    d=decision_dir(seed)
    prev=base_for(seed)['ckpt_sha']
    steps=450000
    metrics=[]
    for r,sid in enumerate(SIDS,1):
        key=f's{seed}_{"shared" if r==1 and arm!="decoupled" else arm}_r{r}'
        req=read(d/f'{arm}_r{r}_request.json')
        require(req['model_before']['ckpt_sha']==prev and
                req['training_program']==insert_trial_rule_into_program_v9(req['anchor'],sid,req['task']),'task not deployed')
        if arm!='full':
            require(req['anchor']==BASE,'tactical update before final planning')
        elif r>1:
            require(req['anchor']==read(d/f'full_r{r-1}_state.json')['program'],'lost feedback')
        if arm!='decoupled':
            name=f'demand_s{seed}_{"shared" if r==1 else arm}_r{r}'
            require(req['task']==read(DIR/'calls'/name/'accepted.json')['answer'],'task producer mismatch')
        for phase in ('explore','joint'):
            root=JOBS/(key+'_'+phase)
            job,rec=read(root/'input.json'),read(root/'result.json')
            require(job['meta'][sid]['task']==req['task'] and job['program']==req['training_program']
                    and rec['init_sha']==prev and rec['dead_slots_in_mask']==0 and rec['actor_updates']>0
                    and rec['trainable_max_delta']>0 and rec['skill_steps_total'][sid]>0,'training mismatch')
            if phase=='explore':
                require(rec['max_frozen_skill_drift']==0 and rec['trainable_skill_ids']==[sid],'frozen skill drift')
            ids=rec['initial_state_hashes']
            require(len(ids)==8 and all(ids) and starts.setdefault((r,phase),ids)==ids,'first roster mismatch')
            require(not panels.intersection(x for worker in rec['reset_config_digests'] for x in worker),'train/eval overlap')
            prev=rec['final_sha']
            steps+=rec['total_native_steps']
            metrics.append(dict(round=r,phase=phase,actor_updates=rec['actor_updates'],
                     new_agent_steps=rec['skill_steps_total'][sid],sha=prev,steps=rec['total_native_steps']))
        state=read(d/f'{arm}_r{r}_state.json')
        require(state['model']['ckpt_sha']==prev,'wrong round state')
    require(steps==1000000 and prev==read(d/f'{arm}_final.json')['plans'][arm]['model']['ckpt_sha'],'bad final model')
    return metrics

def audit_dev():
    calls=audit_calls()
    pairs={}
    jobs={}
    panels={_identity(case_to_spec(c)) for p in DEV+TEST+(PRETEST,) for c in panel_for(p)['cases']}
    needed=set()
    for seed in STARTS:
        for arm in ARMS+('planning',):
            needed.update(calls_for(seed,arm))
    require(set(calls)==needed and len(needed)==60,'unexpected number of accepted calls')
    for root in sorted(JOBS.iterdir()):
        if root.name.startswith('test_'):
            continue
        jobs[root.name]=audit_job(root,pairs)
    budgets={}
    for seed in STARTS:
        b=run_dir(seed)
        starts={}
        stage_one=0
        for name,col,n in [('s1_bc_demo','demo',20000),('s1a_atomic','skill_train',180000),('s1b_coop','skill_train',250000)]:
            require(journals(b/'ledgers'/name,8)==Counter({col:n}),'stage one budget')
            stage_one+=n
        require(int((b/'stage1.exit').read_text())==0 and stage_one==450000,'base exit')
        common=sum(jobs[f's{seed}_base_{k}']['steps'] for k in ('p0','exp','focus'))
        budgets[str(seed)]={}
        for arm in ARMS:
            metrics=train_lineage(seed,arm,panels,starts)
            c=[calls[k] for k in calls_for(seed,arm)]
            dev=[jobs[k] for k in tags_for(seed,arm)]
            cost=sum(x['steps'] for x in dev)
            require(sum(x['n'] for x in dev)==5150 and len(c)==6,'different measurement budget')
            budgets[str(seed)][arm]=dict(train=1000000,dev_games=5150,dev_steps=cost,
                common_diagnostic_steps=common,total_before_test=1000000+common+cost,
                accepted=len(c),attempts=sum(x['attempts'] for x in c),training_receipts=metrics,
                input_tokens=sum(x['usage']['input_tokens'] for x in c),
                output_tokens=sum(x['usage']['output_tokens'] for x in c))
    out=dict(budgets=budgets,calls=calls,jobs=jobs,panels={k:digest(v) for k,v in pairs.items()})
    exact(DIR/'dev_audit.json',out)
    return out

def lock(plans):
    audit=audit_dev()
    jobs=[]
    index={}
    cache={}
    for panel in (*TEST,PRETEST):
        index[panel]={}
        for seed in STARTS:
            index[panel][str(seed)]={}
            for arm,plan in sorted(plans[str(seed)].items()):
                if panel!='blind_300' and arm not in ARMS:
                    continue
                job=eval_job('test_'+panel+f'_s{seed}_'+arm,panel,plan['program'],plan['model'],test=True)
                key=digest({k:v for k,v in job.items() if k!='tag'})
                if key not in cache:
                    jobs.append(job)
                    cache[key]=job['tag']
                index[panel][str(seed)][arm]=cache[key]
    frozen=dict(audit_digest=digest(audit),plans=plans,jobs=jobs,index=index,
                primary='s2100 full vs decoupled, paired blind_300',code_lock_sha=sha(DIR/'study.sha256'))
    exact(DIR/'test_lock.json',frozen)
    return frozen
