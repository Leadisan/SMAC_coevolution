"""Use reserved leases for the original fresh-process official evaluator; avoid polling-worker starvation."""
from cycle import *
def work(job):
    rep,slot_id,split,arm=job;done=0
    with (HOME/'slots'/str(slot_id)).open('a') as slot:
        fcntl.flock(slot,fcntl.LOCK_EX)
        for n in range(300):
            i=(299-n-17*slot_id-23*rep)%300;p=HOME/'games'/split/arm/f'{i:03d}'/'result.json'
            if p.exists():continue
            with (HOME/'case_locks'/f'{split}_{arm}_{i}').open('a') as lk:
                try:fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if p.exists():continue
                env.run((split,arm,i));done+=1
            if done>=10:break
    return done
if __name__=='__main__':
 split,arm=sys.argv[1:3];slots=[int(k) for k in sys.argv[3].split(',')]
 with ProcessPoolExecutor(len(slots)) as pool:
    for rep in range(100):
        if len(list((HOME/'games'/split/arm).glob('*/result.json')))==300:break
        n=list(pool.map(work,[(rep,s,split,arm) for s in slots]));print('new',n,flush=True)
        if not sum(n):break
