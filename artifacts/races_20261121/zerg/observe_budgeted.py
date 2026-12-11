"""Re-open a selected native development replay only when a shared native slot is free."""
import fcntl,time,sys
from concurrent.futures import ProcessPoolExecutor
from budgeted import HERE,occupied_old
from observer import measure
def observed(job):
    s,a,i=job
    assert s in ('dev','refine','devB')
    if not (HERE/'games'/s/a/f'{i:03d}'/'result.json').exists():return
    while True:
        for n in range(min(12,occupied_old()),12):
            with (HERE/'slots'/str(n)).open('a') as f:
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                return measure(job)
        time.sleep(2)
if __name__=='__main__':
    split,arms,idx=sys.argv[1:]
    jobs=[(split,a,int(i)) for i in idx.split(',') for a in arms.split(',')]
    with ProcessPoolExecutor(2) as p:list(p.map(observed,jobs))
