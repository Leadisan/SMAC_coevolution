"""Fill pending official arm/seed cells only, using a nonblocking exclusive case lock to avoid duplicate work."""
from previous_reference import *
import random
def confirm(s,a):
    if s in MAP.values():
        v=native.read(HERE/'round2_previous_reference.json');assert a==v['arm'] and native.sha(native.arm_path(a))==v['arm_sha']
    else:
        v=native.read(HERE/f'freeze_{s}.json');assert a in (BASE,v['arm']) and native.sha(native.arm_path(a))==(v['baseline_sha'] if a==BASE else v['arm_sha'])
def worker(slot):
    jobs=[(p,a,i) for i in range(1,101) for s,r in MAP.items() for p,a in [(s,BASE),(s,'cost_team'),(r,'protected_quorum')]];random.Random(slot).shuffle(jobs);n=0
    with (HERE/'tmp'/'slots'/str(slot)).open('a') as physical:
        fcntl.flock(physical,fcntl.LOCK_EX)
        for s,a,i in jobs:
            dest=native.home(s,a,i)
            if (dest/'completion.json').exists():continue
            with (HERE/'tmp/jobs'/f'{s}_{a}_{i}').open('a') as jf:
                try:fcntl.flock(jf,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if (dest/'completion.json').exists():continue
                confirm(s,a)
                for _ in range(4):
                    attempt=1
                    while (dest/str(attempt)).exists():attempt+=1
                    d=dest/str(attempt);d.mkdir(parents=True);start=native.utc()
                    try:native.one(s,a,i,d)
                    except Exception as exc:
                        native.write(d/'exit.json',dict(code=1,error=repr(exc),started=start,finished=native.utc(),slot_pool='final_native'))
                        if any(q in str(exc).lower() for q in ['socket','timed out','connection','port','sc2 instance already exited']):continue
                        raise
                    native.write(d/'exit.json',dict(code=0,started=start,finished=native.utc(),slot_pool='final_native'));native.write(dest/'completion.json',dict(attempt=attempt,sha=native.sha(d/'result.json')));n+=1;break
                else:raise RuntimeError((s,a,i))
    return n
if __name__=='__main__':
 ids=range(17,25)
 with ProcessPoolExecutor(8) as pool:print('deduplicated final cells',list(pool.map(worker,ids)),flush=True)
