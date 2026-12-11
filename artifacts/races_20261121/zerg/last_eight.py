"""Use newly available slots 19–26 only for R4 primary, then the precommitted secondary."""
import ctypes,errno,fcntl,os,time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import run as native
from boost_confirm import HERE,CANONICAL,verified,ren
def job(arg):
    s,a,i=arg;dest=CANONICAL(s,a,i);other=HERE/'boost_pending'/s/a/f'{i:03d}'
    if dest.exists() or other.exists():return 'primary_or_first_boost'
    tmp=HERE/'boost_extra'/s/a/f'{i:03d}'
    while True:
        for n in range(19,27):
            with (HERE/'slots'/str(n)).open('a') as slot:
                try:fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if dest.exists() or other.exists():return 'primary_or_first_boost'
                old=native.gpath
                try:native.gpath=lambda s,a,i:tmp;native.run((s,a,i))
                finally:native.gpath=old
                assert verified(tmp);dest.parent.mkdir(exist_ok=True,parents=True)
                if ren(-100,os.fsencode(tmp),-100,os.fsencode(dest),1)==0:return 'published'
                if ctypes.get_errno()==errno.EEXIST:return 'other_started'
                raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
        time.sleep(.3)
if __name__=='__main__':
    middle=sorted(range(300),key=lambda i:abs(i-150))
    with ProcessPoolExecutor(8) as p:
        a=Counter(p.map(job,[('testD',a,i) for i in middle for a in ('screen_snipe','split_new')]))
        print('primary',dict(a),flush=True)
        while not all(len(list((HERE/'games'/s/arm).glob('*/result.json')))==300 for s,arm in [('testC','forecast'),('testC','screen_snipe'),('testD','screen_snipe'),('testD','split_new')]):time.sleep(2)
        b=Counter(p.map(job,[('testD','crossplan_wing',i) for i in reversed(range(300))]));print('secondary',dict(b),flush=True)
