"""Four newly allocated SC2 slots, disjoint from the original twelve slots."""
from pathlib import Path
import time,sys
import persistent
from experiment import HERE,native
from fcntl import flock,LOCK_EX,LOCK_NB
from concurrent.futures import ProcessPoolExecutor

def extended(split,arm,index,folder):
    while True:
        for i in range(12,16):
            f=(HERE/'tmp/slots'/str(i)).open('a')
            try:flock(f,LOCK_EX|LOCK_NB)
            except BlockingIOError:f.close();continue
            with f:return native.one(split,arm,index,folder)
        time.sleep(.30)

def extra(args):
    persistent.limited_one=extended
    return persistent.job(args)
if __name__=='__main__':
    split,arm,start,end=sys.argv[1:];native.verify(native.read(native.arm_path(arm))['sources'])
    if split.startswith('H') and arm!='four_unit':assert native.read(HERE/f'selection_{split}.json')['arm']==arm
    jobs=[(split,arm,i) for i in range(int(start),int(end)+1)]
    with ProcessPoolExecutor(4) as pool:
        for _ in pool.map(extra,jobs):pass
    print('complete',len(jobs),flush=True)
