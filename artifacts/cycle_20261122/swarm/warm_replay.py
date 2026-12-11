"""Repeat native CreateGame/JoinGame for each seed, retaining only the SC2 executable between trials."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack,contextmanager
from pysc2.run_configs.platforms import Linux
import fcntl,sys,time
from replay import HERE,native
@contextmanager
def engine():
    start=Linux.start;close=native.ReplayableEnv.close;proc=None
    def reuse(obj,*args,**kwargs):
        nonlocal proc
        if proc is None:proc=start(obj,*args,**kwargs)
        return proc
    def release(wrapper):
        wrapper.env._sc2_proc=None
    Linux.start=reuse;native.ReplayableEnv.close=release
    try:yield
    finally:
        Linux.start=start;native.ReplayableEnv.close=close
        if proc is not None:proc.close()
def block(jobs):
    with ExitStack() as stack:
        locks=[stack.enter_context((HERE/'tmp'/f'slot_{i}').open('a+')) for i in range(7)]
        while True:
            for f in locks:
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                with engine():
                    for job in jobs:native.run(job)
                return
            time.sleep(.2)
def main(split,arms,begin,end):
    jobs=[(split,arm,i) for i in range(begin,end) for arm in arms.split(',') if not (native.gpath(split,arm,i)/'result.json').exists()]
    with ProcessPoolExecutor(7) as pool:list(pool.map(block,[jobs[i:i+8] for i in range(0,len(jobs),8)]))
if __name__=='__main__':main(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
