"""Use the two additional native SC2 slots released by the root worker; share the same queue."""
import fcntl
from concurrent.futures import ProcessPoolExecutor
from queue_native import work
from run import HERE
if __name__=='__main__':
    with (HERE/'two_slots.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ProcessPoolExecutor(2) as pool:list(pool.map(work,[11,12]))
