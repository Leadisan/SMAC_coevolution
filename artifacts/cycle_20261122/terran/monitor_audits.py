"""Audit frozen formal blocks only after all arms have finished, and development subsets as they complete."""
import json,sqlite3,subprocess,sys,time,datetime
from pathlib import Path
from finish_audits import JOBS,P
from summary import rows

def block_ready(name):
    if not name.startswith('B_'):return True
    return all(len(list((P/'games'/('B'+str(k))/a).glob('*/result.json')))==100 for k in range(1,4) for a in ['champ','join_line','enroll_roster1'])

def main():
    while True:
        db=sqlite3.connect(P/'queue.sqlite'); counts={}
        for stage,status,n in db.execute('select stage,status,count(*) from jobs group by stage,status'): counts.setdefault(stage,{})[status]=n
        db.close()
        update={'at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'queue':counts}
        (P/'queue_progress.json').write_text(json.dumps(update,indent=2))
        for name,args in JOBS:
            if (P/name).exists() or not block_ready(name):continue
            with (P/'audit_pending.log').open('a') as log:subprocess.run([sys.executable,*args],cwd=P,stdout=log,stderr=log)
        subprocess.run([sys.executable,'report.py'],cwd=P)
        if (P/'pool.finished').exists():return
        time.sleep(40)
if __name__=='__main__':main()
