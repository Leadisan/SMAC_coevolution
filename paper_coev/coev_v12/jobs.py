"""Content-addressed evaluations and training with an ephemeral fair resource queue."""
import concurrent.futures as cf
import os
import sys
import time
import json
import subprocess as sp
import threading
from pathlib import Path
from collections import Counter
from paper_coev.coev_v5.ledger_env import read_journal
from .common import ROOT,DIR,STARTS,run_dir,sha,digest,read,require,exact
from .panels import DEV,TEST,panel
from .contracts import selected
from .train import train,STEPS
from .eval import evaluate,validate
from .archive import validate_archive

JOBS=DIR/'jobs'
POOL=cf.ThreadPoolExecutor(max_workers=24)
LOCK=threading.Lock()
FUTURES={}
ACTIVE={}
WAIT=[]
def log(event,**rest):
    line=json.dumps(dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),event=event,**rest))
    with (DIR/'queue.jsonl').open('a') as f:f.write(line+'\n')
    print(line,flush=True)

def budget(path,n):
    files=list(Path(path).glob('worker_*.steps'))
    require(len(files)==n,'lost journal')
    c=Counter()
    for f in files:c.update(read_journal(f))
    return c

def job_for(seed,base,lib,plan,kind,idx):
    train_job=kind=='train'
    if not train_job:
        require(idx in (DEV if kind=='dev' else TEST),'invalid panel')
    # Discard unused modules. This also lets exact controls share a single receipt.
    involved={k:lib[k] for k in selected(plan)}
    job=dict(seed=seed,base=base,lib=involved,plan=plan,kind=kind)
    if train_job:
        key,=[k for k,item in involved.items() if 'ckpt' not in item]
        job.update(round=idx,learner=key)
    else:job.update(panel=idx,panel_hash=panel(idx)['sha256'])
    tag=f's{seed}_{kind}_{idx}_'+digest(job)[:16]
    return dict(job,tag=tag)

def audit(job,deep=False):
    root=JOBS/job['tag']
    r=read(root/'result.json')
    require(job==read(root/'job.json') and r['job_sha']==digest(job),'wrong job')
    require(read(root/'ok.json')==dict(code=0,sha=sha(root/'result.json'),job=digest(job)),'no receipt')
    if job['kind']=='train':
        require(r['steps']['skill_train']==STEPS[job['round']-1]==r['stats']['steps'] and r['old_unchanged']
                and (r['inactive'] or (r['stats']['updates']>0 and r['stats']['active']>0)) and len(r['first'])==8 and all(r['first']),'training')
        validate_archive(r,deep)
        for name,q in r['snapshots'].items():
            require(sha(q['ckpt'])==q['sha'],'snapshot changed')
    else:
        validate(job,r)
    if deep:
        require(budget(r['journal'],8 if job['kind']=='train' else 16)==Counter(r['steps']),'native mismatch')
        for q in (job['base'],*job['lib'].values()):
            if 'ckpt' in q:require(sha(q['ckpt'])==q['sha'],'model hash mismatch')
    return r

def acquire(job):
    tag=job['tag']
    train_job=job['kind']=='train'
    size=8 if train_job else 16
    with LOCK:WAIT.append(tag)
    while True:
        with LOCK:
            if WAIT[0]==tag:
                taken=set()
                previous=DIR.parent/"bicoskill_v11_1m_s4100"/"main.exit"
                if not previous.exists() or previous.read_text().strip()!="0":raise RuntimeError("V11 still running")
                load=[0]*4
                fresh=0
                for a in ACTIVE.values():
                    taken.update(range(a['port'],a['port']+a['size']))
                    load[a['gpu']]+=2 if a['size']==8 else 1
                    if time.time()-a['started']<15:fresh+=a['size']
                ranges=range(152,-1,-8) if train_job else range(0,160,16)
                port=next((i for i in ranges if not taken.intersection(range(i,i+size))),None)
                ram=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/2**20
                if port is not None and len(taken)+size<=160 and ram>=20+1.1*(size+fresh):
                    output=sp.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
                    free={int(g):int(f) for g,f in (line.split(',') for line in output.splitlines())}
                    gpus=[g for g in range(4) if free[g]>4096 and load[g]<(9 if train_job else 10)]
                    if gpus:
                        gpu=min(gpus,key=lambda g:(load[g],-free[g],g))
                        a=dict(size=size,gpu=gpu,port=port,started=time.time())
                        ACTIVE[tag]=a
                        WAIT.pop(0)
                        log('start',tag=tag,**a)
                        return a
        time.sleep(1)

def execute(job):
    tag=job['tag']
    root=JOBS/tag
    exact(root/'job.json',job)
    output=root/'result.json'
    if output.exists() and not (root/'ok.json').exists():raise RuntimeError('missing exit receipt '+tag)
    if not output.exists():
        for attempt in range(2):
            a=acquire(job)
            try:
                cmd=[sys.executable,'-Bu','-m','paper_coev.coev_v12.jobs',tag,str(a['port']),str(a['gpu'])]
                with (root/'run.log').open('a') as f:
                    code=sp.run(cmd,cwd=ROOT,stdout=f,stderr=sp.STDOUT).returncode
                with LOCK:log('exit',tag=tag,code=code)
                if code==0:
                    exact(root/'ok.json',dict(code=0,sha=sha(output),job=digest(job)))
                    break
                require(not output.exists() and attempt==0,'worker error '+tag)
                time.sleep(6)
            finally:
                with LOCK:ACTIVE.pop(tag)
    audit(job)
    return output

def submit(job):
    require((job['kind']=='test')==(DIR/'test_lock.json').exists(),'phase mismatch')
    with LOCK:
        if job['tag'] not in FUTURES:
            FUTURES[job['tag']]=(digest(job),POOL.submit(execute,job))
        d,f=FUTURES[job['tag']]
        require(d==digest(job),'name collision')
        return f

def batch(mapping):
    futures={k:submit(j) for k,j in mapping.items()}
    return {k:read(f.result()) for k,f in futures.items()}

if __name__=='__main__':
    import torch
    torch.set_num_threads(1)
    tag,port,gpu=sys.argv[1:]
    root=JOBS/tag
    torch.cuda.set_device(int(gpu))
    dev=torch.device('cuda:'+gpu)
    job=read(root/'job.json')
    require(job['tag']==tag and not (root/'result.json').exists(),'bad input')
    if job['kind']!='test':require(not (DIR/'test_lock.json').exists(),'post-seal development')
    fn=train if job['kind']=='train' else evaluate
    exact(root/'result.json',fn(root,job,int(port),dev))
