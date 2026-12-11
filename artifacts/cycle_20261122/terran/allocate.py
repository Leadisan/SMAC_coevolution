"""Share the single native pool between frozen formal replays and independent development contrasts."""
from collections import deque
from pathlib import Path
from queue_native import conn

def allocate():
    db=conn();db.execute('begin immediate')
    rows=db.execute("select stage,arm,idx from jobs where status='pending'").fetchall()
    core={'fire_trial','fire_once','glm_now','glm_later','solo_hold','pair_only'}
    def priority(r):
        stage,arm,i=r
        if stage=='R1':return (arm not in core,i,arm)
        if stage in ('R3','R4','R5'):
            core_timing={'champ','support_shot','first_contact','medical_contact','join_line'}
            if stage=='R5':core_timing.add('enroll_startfit')
            return (arm not in core_timing,i,arm)
        return (i,arm)
    stages={name:deque(sorted([r for r in rows if r[0]==name],key=priority)) for name in ['R1','R2','R3','R4','R5','Special']}
    dev=deque()
    while any(stages.values()):
        for name in ('R1','R1','R2','R3','R3','R4','R4','R5','R5','R5','R5','Special'):
            if stages[name]:dev.append(stages[name].popleft())
    hold=deque(sorted([r for r in rows if r[0][0] in 'ABC'],key=lambda r:(r[0][0],r[2],r[0],r[1])))
    fixed=any((Path(__file__).with_name(r[0][0]+'_freeze.json')).exists() for r in hold)
    clock=100
    while hold or dev:
        for q,num in ([(hold,7),(dev,4)] if fixed else [(hold,3),(dev,8)]):
            for _ in range(num):
                if q:
                    r=q.popleft();db.execute('update jobs set tier=? where stage=? and arm=? and idx=?',(clock,*r));clock+=1
    db.commit()
if __name__=='__main__':allocate()
