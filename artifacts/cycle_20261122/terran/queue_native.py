"""One coordinated pool with eleven native SC2 workers maximum."""
from pathlib import Path
import fcntl,sqlite3,time,sys
from concurrent.futures import ProcessPoolExecutor
from run import HERE,arm_lock,retry
def conn():
    db=sqlite3.connect(HERE/'queue.sqlite',timeout=60,isolation_level=None)
    db.execute('create table if not exists jobs (stage text, arm text, idx integer, tier integer, status text, primary key(stage,arm,idx))')
    return db
def add(stage,arms,lo,hi,tier):
    db=conn()
    for arm in arms.split(','):
        arm_lock(arm)
        jobs=[(stage,arm,i,int(tier),'pending') for i in range(int(lo),int(hi)+1) if not (HERE/'games'/stage/arm/f'{i:03}'/'result.json').exists()]
        db.executemany('insert or ignore into jobs values(?,?,?,?,?)',jobs)
    db.close()
def work(k):
    db=conn()
    while True:
        db.execute('begin immediate')
        j=db.execute("select stage,arm,idx from jobs where status='pending' order by tier,idx,rowid limit 1").fetchone()
        if j:db.execute("update jobs set status='running' where stage=? and arm=? and idx=?",j)
        db.commit()
        if not j:
            if (HERE/'pool.finished').exists():return
            time.sleep(1);continue
        try:retry(j);status='done'
        except Exception as e:
            import traceback
            with (HERE/'errors.log').open('a') as f:traceback.print_exc(file=f)
            status='error '+repr(e)
        db.execute("update jobs set status=? where stage=? and arm=? and idx=?",(status,*j))
if __name__=='__main__':
    if sys.argv[1]=='add':add(*sys.argv[2:])
    if sys.argv[1]=='start':
        with (HERE/'pool.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_NB|fcntl.LOCK_EX);c=conn();c.execute("update jobs set status='pending' where status='running'");c.close()
            with ProcessPoolExecutor(11) as pool:list(pool.map(work,range(11)))
