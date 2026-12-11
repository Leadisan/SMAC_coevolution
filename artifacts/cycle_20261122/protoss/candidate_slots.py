"""Use two additional dedicated slots for the locked second candidate only."""
from additional_slots import *
import additional_slots as execution
if __name__=='__main__':
 execution.EXTRA=range(15,17);jobs=[]
 for k in range(100):
    i=(k+49)%100+1
    for s in MAP:jobs.append((s,native.read(HERE/f'freeze_{s}.json')['arm'],i))
 with ProcessPoolExecutor(2) as pool:
    for _ in pool.map(execution.run_one,jobs):pass
