"""Freeze and launch the full native 96-scene prospective development comparison as soon as training data are complete."""
import time,subprocess,sys,json
from run import HERE,arm_lock
from queue_native import conn
from allocate import allocate

def ready():
    expected={'R1':['first_contact'],'R3':['champ','first_contact','medical_contact','join_line'],'R4':['support_shot','first_contact','medical_contact','join_line']}
    q=conn(); missing=[]
    for st,arms in expected.items():
        for a in arms:
            k=q.execute("select count(*) from jobs where stage=? and arm=? and status!='done'",(st,a)).fetchone()[0]
            if k:missing.append((st,a,k))
    q.close();return not missing
if __name__=='__main__':
    while not ready():time.sleep(10)
    if not (HERE/'enroll_startfit.json').exists():subprocess.run([sys.executable,'fit_contact_start.py'],cwd=HERE,check=True)
    arm_lock('enroll_startfit');subprocess.run([sys.executable,'partition_audit.py'],cwd=HERE,check=True)
    q=conn();q.executemany("insert or ignore into jobs values('R5','enroll_startfit',?,100,'pending')",[(i,) for i in range(33,129)]);q.close();allocate()
