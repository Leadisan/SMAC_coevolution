from native_branches import *
from warmpool import engine
def worker(chunk):
 j,items=chunk
 with (HOME/'slots'/str((j*7+6)%15)).open('a') as lease:
    fcntl.flock(lease,fcntl.LOCK_EX)
    for attempt in range(3):
        try:
            with engine():
                for task in items:process(task,True)
            return
        except Exception as exc:
            if attempt==2 or not any(x in str(exc).lower() for x in ('socket','connection','time out','timeout','exited')):raise
if __name__=='__main__':
 jobs=[w for i in range(5,72) for w in pick('train',i,4,8) if not (HOME/'branches'/w[0]/f'{w[1]:03d}'/f'{w[2]:03d}.json').exists()]
 with ProcessPoolExecutor(3) as pool:list(pool.map(worker,[(j//3,jobs[j:j+3]) for j in range(0,len(jobs),3)]))
