"""Resume only the four exhausted calls while unrelated simulations finish.
Use the original frozen plan function on audited cached evaluations. Never start a simulator.
"""
from concurrent.futures import ThreadPoolExecutor
import sys, time, json
from paper_coev.coev_v11 import study, upper, jobs, main
from paper_coev.coev_v11.common import read, require, DIR, digest
from paper_coev.coev_v11.evidence import codes
from paper_coev.coev_v9.upper import wire
FAILED=((4100,'full'),(4800,'full'),(4100,'precommit'),(4600,'precommit'))

def resume(s,a):
    d=study.path(s)
    key=study.plan_key(s,a,2)
    folder=DIR/'calls'/key
    require(not (DIR/'test_lock.json').exists(),'study sealed')
    for i in range(6):
        p=folder/f'attempt_{i:02d}'
        err=read(p/'rejection.json')
        event=json.loads((p/'events.jsonl').read_text().splitlines()[-1])
        require(err['error']=='unexpected Codex event' and event['type']=='error'
                and 'routing discovery failed' in event['message'],'non-transport failure')
    h1=read(d/f'{a}_plan1.json')['history']
    lib={}
    ts=[]
    for r in [1,2]:
        j=read(d/f'{a}_r{r}_job.json')['training']
        k=j['learner']
        rec=jobs.audit(j,True)
        t=j['lib'][k]['task']
        lib[k]=study.entry(t,rec)
        ts.append(t)
    base=study.base_model(s)
    grid,unit=study.measure_jobs(s,base,lib,h1['plan'],2,k)
    for j in [*grid.values(),*unit.values()]:
        require(j['kind']=='dev' and (jobs.JOBS/j['tag']/'ok.json').exists(),'pending dev receipt')
        jobs.audit(j,True)
    p=folder/'attempt_00'
    old=(p/'prompt.txt').read_text()
    context=json.loads(old.splitlines()[-1])
    def check(label,prompt,schema):
        require(label==key and prompt==old and digest(wire(schema))==digest(read(p/'schema.json')),'payload changed')
    from unittest.mock import patch
    if '--check' in sys.argv:
        with patch.object(upper,'infer',check):
            upper.replan(key,context,codes(context['eligible']))
        print('verified inputs',key,flush=True)
        return
    if not (folder/'accepted.json').exists():
        upper.replan(key,context,codes(context['eligible']))
    # Reconstruct inputs in full through the sealed code. query() accepts a stored response only on an exact match.
    h2,feedback=study.screen(s,base,a,2,k,lib,h1['plan'],[h1],rec)
    print('verified replan',key,h2['from_prior'],flush=True)
    if a=='full':
        ctx=dict(phase='Adaptive training. Diagnose the newly deployed team.',feedback=feedback,
                 history=[h1,h2],tasks=ts)
        name=study.demand_key(s,a,3)
        upper.demand(name,ctx,[k for k in 'FR' if k not in lib])
        print('verified demand',name,flush=True)

if __name__=='__main__':
    main.locked()
    if '--check' in sys.argv:
        for pair in FAILED:resume(*pair)
    else:
        with ThreadPoolExecutor(2) as pool:
            futures=[pool.submit(resume,*pair) for pair in FAILED]
            for f in futures:f.result()
