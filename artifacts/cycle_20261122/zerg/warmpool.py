"""Hold one Zerg slot and start a NEW fully seeded CreateGame per trial in a short-lived engine process."""
from cycle import *
from pysc2.run_configs.platforms import Linux
from contextlib import contextmanager
import zlib
@contextmanager
def engine():
 raw_start=Linux.start;raw_close=env.ReplayableEnv.close;proc=[None]
 def start(obj,*args,**kwargs):
    if proc[0] is None:proc[0]=raw_start(obj,*args,**kwargs)
    return proc[0]
 def close(wrapper):
    wrapper.env._sc2_proc=None
 Linux.start=start;env.ReplayableEnv.close=close
 try:yield
 finally:
    Linux.start=raw_start;env.ReplayableEnv.close=raw_close
    if proc[0] is not None:proc[0].close()
def worker(item):
 offset,jobs=item;idx0=(offset*17)%len(jobs)
 with (HOME/'slots'/str((offset*7+3)%15)).open('a') as slot:
  fcntl.flock(slot,fcntl.LOCK_EX)
  with engine():
    n=0
    for j in range(len(jobs)):
        s,a,i=jobs[(j+idx0)%len(jobs)];dest=HOME/'games'/s/a/f'{i:03d}'/'result.json';lockfile=HOME/'case_locks'/f'{s}_{a}_{i}'
        if dest.exists():continue
        with lockfile.open('a') as l:
            try:fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if dest.exists():continue
            env.run((s,a,i));n+=1
        if n==12:break
    return n
def warm(jobs,n):
 with ProcessPoolExecutor(n) as pool:
    for group in range(100):
        todo=[x for x in jobs if not (HOME/'games'/x[0]/x[1]/f'{x[2]:03d}'/'result.json').exists()]
        if not todo:break
        counts=list(pool.map(worker,[(group*n+j,todo) for j in range(min(n,len(todo)))]))
        print('completed',counts,'unwritten before batch',len(todo),flush=True)
        if sum(counts)==0:break
if __name__=='__main__':
 cfg=env.read(Path(sys.argv[1]));jobs=[]
 for split,arms,ids in cfg['batches']:
    for i in ids:
        for a in arms:jobs.append((split,a,i))
 warm(jobs,cfg['workers'])
