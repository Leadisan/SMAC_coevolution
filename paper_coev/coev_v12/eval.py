from collections import Counter
from pathlib import Path
from paper_coev.coev_v9.paired import Pool
from paper_coev.coev_v9.stage1 import assert_paired,_next_ledger_dir,validate_panel
from .common import read,sha,require,digest,exact,DIR
from .arena import Engine,load_actors
from .panels import panel,TEST,DEV,SMOKE

def validate(job,r):
    p=panel(job['panel'])
    col='test_eval' if job['kind']=='test' else 'dev_eval'
    assert_paired(r,r)
    require(r['job_sha']==digest(job) and r['n']==p['n_episodes']==len(r['episodes'])
        and r['panel_sha256']==p['sha256'] and r['wins']==sum(r['outcomes'])
        and r['outcomes']==[e['won'] for e in r['episodes']],'evaluation mismatch')
    require(sum(e['ep_len'] for e in r['episodes'])==r['steps'][col]==sum(r['steps'].values()),'ledger')
    for e,c in zip(r['episodes'],p['cases']):
        t=e['planner_telemetry']
        require(e['case_id']==c['case_id'] and e['seed']==c['seed'] and e['strict_restart'] is True
            and t['total_episode_steps']==e['ep_len'] and e['won'] in (0,1),'case mismatch')
        frames=t['trace']
        require(len(frames)==e['ep_len']+1 and not frames[-1]['commands'] and t['final']['step']==e['ep_len'],'incomplete trace')
        require(all(f['step']==i and len(f['commands'])==5 and all(m & (1<<a) for m,a in zip(f['avail'],f['commands'],strict=True)) for i,f in enumerate(frames[:-1])),'invalid trace or masked action')
        require(t['total_alive_agent_steps']==sum(t['skill_step_counts'].values())==sum(t['guide_counts'].values())
            and len(t['actions_sha256'])==64,'invalid routing')
    return r

def evaluate(root,job,port,device,workers=16):
    test=job['kind']=='test'
    require(job['panel'] in (TEST if test else (SMOKE if job['kind']=='preflight' else DEV)),'split boundary')
    if test:require(job in read(DIR/'test_lock.json')['jobs'],'undeclared test')
    p=panel(job['panel'])
    base,actors=load_actors(job['base'],job['lib'],device)
    runner=Engine(job['plan'],job['lib'],base,actors,workers,device,n=p['n_units'])
    journal=_next_ledger_dir(root,'eval')
    vec=Pool(workers,journal,port,p['n_units'])
    try:
        r=vec.waves(p,runner,'test_eval' if test else 'dev_eval')
    finally:
        vec.close()
    r.update(job_sha=digest(job),journal=str(journal))
    validate(job,r)
    return r
