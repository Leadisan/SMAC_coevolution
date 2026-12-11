from run import HERE,arm_lock
from queue_native import conn
from allocate import allocate
from summary import rows,gettrace
from pathlib import Path
import json,datetime

def veto_available(frame):
    if not frame['mode'].startswith('first_contact_cover_'):return False
    actor=frame['mode'].removeprefix('first_contact_cover_');u=frame['allies'][actor];mask=frame['masks'][int(actor[1:])]
    return u[3]<=8 and any(mask[6+int(e[1:])] for e,v in frame['enemies'].items() if v[0]!=54)

def enqueue():
    q=conn();ret=[];unchanged={}; todo=[]
    for st in ['R1','R3','R4','R5']:
        for arm in ['first_contact','medical_contact']:
            for i,r in rows(st,arm).items():
                ref=st+'/'+arm+'/'+str(i)
                if any(veto_available(f) for f in gettrace(st,arm,i)):todo.append((st,'cooldown_cover',i,150))
                else:unchanged[ref]=r['trace_sha']
    q.executemany("insert or ignore into jobs values(?,?,?,?,'pending')",todo);q.close();(HERE/'cooldown_unchanged_prefixes.json').write_text(json.dumps(unchanged,indent=2));allocate();return len(todo),len(unchanged)
if __name__=='__main__':
    arm_lock('cooldown_cover');f=HERE/'cooldown_protocol.json'
    if not f.exists():f.write_text(json.dumps(dict(when=datetime.datetime.now(datetime.timezone.utc).isoformat(),hypothesis='At a bounded cover retreat, preserve the original action when a ground rifle is in legal range and its weapon will be ready within one decision. R3 272202007 CD1.73 had lost its prior win; R4 272220011 CD12.66 had rescued previous defeat. Separate from the focus-return change. First-contact traces on which the new condition never evaluates true are inductively identical, otherwise always run a separate native controller. All formal tests always run full native.'),indent=2))
    print(enqueue())
