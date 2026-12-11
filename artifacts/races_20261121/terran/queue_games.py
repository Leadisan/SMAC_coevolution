"""One shared eleven-worker admission queue for every native Terran panel."""
import os,sys,sqlite3,time
from concurrent.futures import ProcessPoolExecutor
from run import HERE,arm_lock,retry
Q=HERE/'queue.sqlite'
def connect():
    c=sqlite3.connect(Q,timeout=60,isolation_level=None)
    c.execute('create table if not exists jobs (stage text,arm text,idx int,priority int,status text,primary key(stage,arm,idx))')
    return c
def add(stage,arms,first,last,priority):
    for a in arms.split(','):arm_lock(a)
    items=[(stage,a,i,int(priority),'pending') for i in range(int(first),int(last)+1) for a in arms.split(',') if not(HERE/'games'/stage/a/f'{i:03}'/'result.json').exists()]
    c=connect();c.executemany('insert or ignore into jobs values(?,?,?,?,?)',items);c.close()
def worker(k):
    c=connect()
    while True:
        c.execute('begin immediate')
        r=c.execute("select stage,arm,idx from jobs where status='pending' order by priority,idx,rowid limit 1").fetchone()
        if r:c.execute("update jobs set status='running' where stage=? and arm=? and idx=?",r)
        c.commit()
        if r is None:return
        try:retry(r)
        except Exception as e:
            c.execute("update jobs set status=? where stage=? and arm=? and idx=?",('failed '+str(e),*r));raise
        c.execute("update jobs set status='done' where stage=? and arm=? and idx=?",r)
if __name__=='__main__':
    if sys.argv[1]=='add':add(*sys.argv[2:])
    else:
        import fcntl
        with open(HERE/'pool.lock','a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            c=connect();c.execute("update jobs set status='pending' where status='running'");c.close()
            with ProcessPoolExecutor(11) as pool:list(pool.map(worker,range(11)))
