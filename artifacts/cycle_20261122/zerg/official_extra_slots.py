"""Two additional leased engines from root, dedicated exclusively to the two existing official studies."""
from warmpool import *
from contextlib import nullcontext
def run_extra(slot):
    marker=HOME/'slots'/str(slot)
    with marker.open('a') as l:
        fcntl.flock(l,fcntl.LOCK_EX)
        for epoch in range(1000):
            r1=len(list((HOME/'games/confirm/formal_r1').glob('*/result.json')))
            if slot==15 and r1<300:split,arm,warm='confirm','formal_r1',False
            else:
                split='confirm2';r=len(list((HOME/'games/confirm2/forecast').glob('*/result.json')))
                if (HOME/'freeze_second.json').exists() and len(list((HOME/'games/confirm2/formal_r2').glob('*/result.json')))<300:arm='formal_r2'
                elif r<300:arm='forecast'
                elif (HOME/'freeze_second.json').exists():break
                else:time.sleep(5);continue
                warm=True
            hits=0
            with engine() if warm else nullcontext():
                for z in range(300):
                    i=(z*109+slot*37+epoch*17)%300;path=HOME/'games'/split/arm/f'{i:03d}'/'result.json'
                    if path.exists():continue
                    with (HOME/'case_locks'/f'{split}_{arm}_{i}').open('a') as lk:
                        try:fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        except BlockingIOError:continue
                        if path.exists():continue
                        env.run((split,arm,i));hits+=1
                    if hits>=15:break
            if not hits:time.sleep(.7)
if __name__=='__main__':
 with ProcessPoolExecutor(2) as pool:list(pool.map(run_extra,[15,16]))
