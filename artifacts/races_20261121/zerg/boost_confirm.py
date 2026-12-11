"""Seven extra native slots for the frozen panels with atomic no-overwrite publication."""
import ctypes,errno,fcntl,os,sys,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import run as native
from run import HERE,read,sha
CANONICAL=native.gpath
libc=ctypes.CDLL(None,use_errno=True)
ren=libc.renameat2;ren.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]
def verified(stage):
    r=read(stage/'result.json')
    return sha(stage/'episode.SC2Replay')==r['replay'] and sha(stage/'trace.gz')==r['trace']
def work(job):
    split,arm,i=job;dest=CANONICAL(*job)
    if dest.exists():return 'handled_by_primary'
    tmp=HERE/'boost_pending'/split/arm/f'{i:03d}'
    # Separate slot numbers from the shared twelve already acquired by old workers.
    while True:
        locked=False
        for j in range(12,19):
            with (HERE/'slots'/str(j)).open('a') as slot:
                try:fcntl.flock(slot,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                locked=True
                if dest.exists():return 'handled_by_primary'
                previous=native.gpath
                try:
                    native.gpath=lambda s,a,k:tmp
                    native.run(job)
                finally:native.gpath=previous
                assert verified(tmp)
                dest.parent.mkdir(exist_ok=True,parents=True)
                # Original workers may begin the same scenario between the first check and publication.
                # Never replace their file, directory or incomplete write.
                ret=ren(-100,os.fsencode(tmp),-100,os.fsencode(dest),1)
                if ret==0:return 'published'
                if ctypes.get_errno()==errno.EEXIST:return 'primary_was_already_running'
                raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
        if not locked:time.sleep(.4)
if __name__=='__main__':
    from collections import Counter
    spec=[('testC','forecast'),('testC','screen_snipe'),('testD','screen_snipe'),('testD','split_new')]
    jobs=[(s,a,i) for i in reversed(range(300)) for s,a in spec]
    with ProcessPoolExecutor(7) as pool:counts=Counter(pool.map(work,jobs))
    print('BOOST_DONE',dict(counts),flush=True)
