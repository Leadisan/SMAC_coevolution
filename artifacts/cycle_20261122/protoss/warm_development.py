"""Complete queued development receipts with independently seeded CreateGame per scenario, under existing locks."""
from warm_dev_check import *
ALLOWED=('arch_D','arch_V','arch_X','arch_Y','learn','check','fresh','check2','learn2')
def batch(task):
    offset,jobs=task
    n=0
    with one_slot(),reuse_process():
        for j in range(len(jobs)):
            s,a,i=jobs[(j+offset)%len(jobs)];assert s in ALLOWED
            home=native.home(s,a,i)
            if (home/'completion.json').exists():continue
            with (HERE/'tmp/jobs'/f'{s}_{a}_{i}').open('a') as jf:
                try:fcntl.flock(jf,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if (home/'completion.json').exists():continue
                attempt=1
                while (home/str(attempt)).exists():attempt+=1
                folder=home/str(attempt);folder.mkdir(parents=True);start=native.utc()
                try:native.one(s,a,i,folder)
                except Exception as exc:
                    native.write(folder/'exit.json',dict(code=1,error=repr(exc),started=start,finished=native.utc(),runtime='warm_dev_seeded'));raise
                native.write(folder/'exit.json',dict(code=0,started=start,finished=native.utc(),runtime='warm_dev_seeded'));native.write(home/'completion.json',dict(attempt=attempt,sha=native.sha(folder/'result.json')));n+=1
            if n>=7:break
    return n
def complete(all_jobs,workers):
    with ProcessPoolExecutor(workers) as p:
        for group in range(200):
            missing=[x for x in all_jobs if not (native.home(*x)/'completion.json').exists()]
            if not missing:break
            counts=list(p.map(batch,[(j*len(missing)//workers,missing) for j in range(min(workers,len(missing)))]))
            print('warm',len(missing),counts,flush=True)
            if not sum(counts):time.sleep(1)
if __name__=='__main__':
    cfg=native.read(HERE/sys.argv[1]);complete([tuple(x) for x in cfg['jobs']],cfg['workers'])
