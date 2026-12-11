"""Use the four native slots released after the Zerg studies, on the existing frozen queue."""
import fcntl
from concurrent.futures import ProcessPoolExecutor
from queue_native import work
from run import HERE
if __name__=='__main__':
    with (HERE/'four_slots.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ProcessPoolExecutor(4) as pool:list(pool.map(work,range(13,17)))
