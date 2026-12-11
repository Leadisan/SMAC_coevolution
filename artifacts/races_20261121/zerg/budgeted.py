"""Share the 12 native slots with already active frozen-control, candidate and replay jobs."""
import fcntl,os,time,itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from run import HERE,run
def occupied_old():
    # /proc inside this explicitly authorized native process includes the launched studies.
    procs={}
    for p in Path('/proc').glob('[0-9]*'):
        try:
            a=(p/'cmdline').read_bytes().split(b'\0');x=(p/'stat').read_text().rsplit(')',1)[1].split()
            if len(a)>4 and a[1].endswith(b'zerg/run.py') and a[2]==b'batch' and a[3]==b'test':procs[int(p.name)]=(int(x[1]),a[4])
            elif len(a)>3 and a[1].endswith(b'zerg/observer.py'):procs[int(p.name)]=(int(x[1]),b'observer')
        except (FileNotFoundError,ProcessLookupError,PermissionError,IndexError):continue
    return sum(parent in procs for parent,k in procs.values())
def guarded(job):
    s,a,i=job
    if (HERE/'games'/s/a/f'{i:03d}'/'result.json').exists():return
    locks=HERE/'slots';locks.mkdir(exist_ok=True)
    while True:
        # Existing initial batch clients don't implement locks. Reserve prefix for them.
        floor=min(12,occupied_old())
        for n in range(floor,12):
            with (locks/str(n)).open('a') as f:
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                run(job);return
        time.sleep(3)
if __name__=='__main__':
    import sys
    s,arms,start,end=sys.argv[1:];jobs=[(s,a,i) for i in range(int(start),int(end)) for a in arms.split(',')]
    with ProcessPoolExecutor(12) as p:list(p.map(guarded,jobs))
