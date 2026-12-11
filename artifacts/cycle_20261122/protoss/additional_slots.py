"""Three dedicated extra native SC2 slots authorized by coordinator. Same native.one as the frozen protocol."""
from study import *
from previous_reference import MAP
EXTRA=range(12,15)
def run_one(x):
    s,a,i=x;home=native.home(s,a,i)
    if s.startswith('hold') and a!=BASE:
        lock=native.read(HERE/f'freeze_{s}.json');assert lock['arm']==a and lock['arm_sha']==native.sha(native.arm_path(a))
    if s in MAP.values():
        lock=native.read(HERE/'round2_previous_reference.json');assert lock['arm']==a and lock['arm_sha']==native.sha(native.arm_path(a))
    with (HERE/'tmp/jobs'/f'{s}_{a}_{i}').open('a') as jf:
        fcntl.flock(jf,fcntl.LOCK_EX)
        if (home/'completion.json').exists():return
        slot=None
        while slot is None:
            for j in EXTRA:
                f=(HERE/'tmp'/'slots'/str(j)).open('a')
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:f.close();continue
                slot=f;break
            if slot is None:time.sleep(.10)
        with slot:
            for _ in range(4):
                attempt=1
                while (home/str(attempt)).exists():attempt+=1
                folder=home/str(attempt);folder.mkdir(parents=True);t=native.utc()
                try:native.one(s,a,i,folder)
                except Exception as exc:
                    native.write(folder/'exit.json',dict(code=1,started=t,finished=native.utc(),error=repr(exc),slot_pool='extra_native'))
                    if any(q in str(exc).lower() for q in ['socket','timed out','connection','port','sc2 instance already exited']):continue
                    raise
                native.write(folder/'exit.json',dict(code=0,started=t,finished=native.utc(),slot_pool='extra_native'));native.write(home/'completion.json',dict(attempt=attempt,sha=native.sha(folder/'result.json')));return
            raise RuntimeError(x)
def work(args):
    with ProcessPoolExecutor(3) as pool:
        for _ in pool.map(run_one,args):pass
if __name__=='__main__':
 a=native.read(HERE/'round2_previous_reference.json')['arm']
 jobs=[]
 for i in range(1,101):
    for s,ref in MAP.items():
        if sys.argv[1]=='controls':jobs.extend([(ref,a,i),(s,BASE,101-i)])
        else:jobs.append((s,native.read(HERE/f'freeze_{s}.json')['arm'],i))
 work(jobs)
