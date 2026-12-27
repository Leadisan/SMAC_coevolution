"""Bounded SC2 process allocation. V8 owns the first three GPUs until its jobs exit."""
import concurrent.futures as cf
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from .stage1 import DIR, ROOT, read, save_json, require, sha, digest
from .replicas import STARTS, run_dir
from .paired import DEV, EXP, TEST, PRETEST, panel_for, verify

JOBS=DIR/'jobs'
POOL=cf.ThreadPoolExecutor(16,thread_name_prefix='sc2')
LOCK=threading.Lock()
ACTIVE={}
PROMISES={}
SCHEDULE=DIR/'dispatch.jsonl'
last_check=0.
devices={}
v8=True

def exact(path,data):
    if path.exists():
        require(digest(read(path))==digest(data),'immutable artifact changed '+str(path))
    else:
        save_json(path,data)

def event(action,**kwargs):
    import json
    row=dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),action=action,**kwargs)
    with SCHEDULE.open('a') as out:
        out.write(json.dumps(row,sort_keys=True)+'\n')
    print(row,flush=True)

def hardware():
    global last_check,devices,v8
    if time.monotonic()-last_check<4:
        return
    processes=subprocess.check_output(['ps','-eo','comm=,args='],text=True)
    v8=any(('coev_v8.' in line or 'bicoskill_v8_1m_s2000/ledgers/' in line)
           and line.split(None,1)[0].startswith('python') for line in processes.splitlines() if line.strip())
    output=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
    devices={int(g):int(f) for g,f in (line.split(',') for line in output.splitlines())}
    require(set(devices)==set(range(4)),'GPU inventory changed')
    last_check=time.monotonic()

def available_gib():
    return int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/(1024**2)

def acquire(tag,train):
    count=8 if train else 16
    while True:
        with LOCK:
            hardware()
            blocked=set(range(64)) if v8 else set()
            for i,s in enumerate(STARTS):
                if not (run_dir(s)/'stage1.exit').exists():
                    blocked.update(range(80+i*8,88+i*8))
            gpu_load={i:0 for i in range(4)}
            fresh=0
            for a in ACTIVE.values():
                blocked.update(range(a['port'],a['port']+a['workers']))
                if a['gpu']>=0:
                    gpu_load[a['gpu']]+=2 if a['train'] else 1
                if time.time()-a['started']<15:
                    fresh+=a['workers']
            possible=[g for g,f in devices.items() if (not v8 or g==3) and f>=4500 and gpu_load[g]<(16 if v8 else 8)]
            offsets=range(152,-1,-8) if train else range(0,160,16)
            port=next((i for i in offsets if not blocked.intersection(range(i,i+count))),None)
            workers=sum(a['workers'] for a in ACTIVE.values())
            enough=available_gib()>=24+1.15*(count+fresh)
            if (port is not None and enough and workers+count<=(96 if v8 else 144)
                and possible):
                gpu=min(possible,key=lambda g:(gpu_load[g],-devices[g],g)) if possible else -1
                allocation=dict(gpu=gpu,port=port,workers=count,train=train,started=time.time())
                ACTIVE[tag]=allocation
                event('start',tag=tag,v8_running=v8,**allocation)
                return allocation
        time.sleep(3)

def path_for(job):
    return JOBS/job['tag']

def check(job,data):
    if job['kind']=='train':
        require(data['job_sha']==digest(job) and sha(data['ckpt'])==data['final_sha'] and
                data['init_sha']==job['ckpt_sha'],'bad training receipt')
    else:
        sig=digest([panel_for(job['panel'])['sha256'],job['program'],job['slots'],
                    job['ckpt_sha'],job['kwargs'],'DiagnosticRunner'])
        require(data['signature']==sig,'wrong evaluation signature')
        verify(data,panel_for(job['panel']),job['slots'],'test_eval' if job['kind']=='test' else 'dev_eval')
    return data

def execute(job):
    tag=job['tag']
    root=path_for(job)
    exact(root/'input.json',job)
    out=root/'result.json'
    if not out.exists():
        a=acquire(tag,job['kind']=='train')
        try:
            cmd=[sys.executable,'-Bu','-m','paper_coev.coev_v9.worker',str(root),str(a['port']),str(a['gpu'])]
            with (root/'job.log').open('a') as log:
                proc=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                code=proc.wait()
            with LOCK:
                event('exit',tag=tag,code=code)
            require(code==0,'worker failed, inspect '+str(root/'job.log'))
            exact(root/'success.json',dict(job_sha=digest(job),receipt_sha=sha(out),code=code))
        finally:
            with LOCK:
                ACTIVE.pop(tag)
    mark=read(root/'success.json')
    require(mark==dict(job_sha=digest(job),receipt_sha=sha(out),code=0),'worker receipt drift')
    # Avoid retaining large result files in the future cache.
    check(job,read(out))
    return out

def submit(job):
    with LOCK:
        if job['tag'] in PROMISES:
            ident,f=PROMISES[job['tag']]
            require(ident==digest(job),'job name collision')
        else:
            f=POOL.submit(execute,job)
            PROMISES[job['tag']]=(digest(job),f)
    return f

def batch(jobs):
    requests={k:submit(j) for k,j in jobs.items()}
    return {k:read(f.result()) for k,f in requests.items()}

def eval_job(tag,panel,program,model,task=None,test=False):
    require(panel in ((*TEST,PRETEST) if test else DEV),'wrong evaluation split')
    return dict(tag=tag,kind='test' if test else 'dev',panel=panel,program=program,
                ckpt=model['ckpt'],ckpt_sha=model['ckpt_sha'],slots=model['slots'],
                kwargs=dict(task=task,eligibility=panel==EXP))
