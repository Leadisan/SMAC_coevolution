"""Cancel unstarted extension work after coordinator decision; allow every claimed native trial to finish."""
from prioritize_formal import *
def families():
    units={};parents={}
    for p in P.glob('[0-9]*'):
        try:
            pid=int(p.name);st=(p/'stat').read_text().split(') ')[1].split();parents[pid]=int(st[1]);units[pid]=p
        except (FileNotFoundError,ProcessLookupError,ValueError,PermissionError):continue
    return units,parents
def in_trial(pid):
    proc=P/str(pid)
    try:
        for f in (proc/'fd').iterdir():
            try:d=os.readlink(f)
            except OSError:continue
            if d.startswith(str(HERE/'tmp'/'jobs')+'/') or d.startswith(str(HERE/'tmp'/'slots')+'/'):return True
    except (OSError,PermissionError):pass
    return False
if __name__=='__main__':
    ring=native.read(HERE/'development_queue_priority.json')['held'];units,parents=families();stopped=[]
    for pid,p in units.items():
        v=item(p)
        if v and v[3]=='prioritize_formal.py' and 'resume' in v[4]:
            os.kill(pid,signal.SIGTERM);stopped.append(pid)
    valid={}
    for r in ring:
        pid=r['pid'];v=item(P/str(pid))
        if v and v[2]==r['birth'] and v[3]==r['script']:
            os.kill(pid,signal.SIGSTOP);valid[pid]=r
    finished=[];started=native.utc()
    while valid:
        _,parent=families()
        for pid,r in list(valid.items()):
            children=[k for k,v in parent.items() if v==pid]
            if any(in_trial(k) for k in children):continue
            if item(P/str(pid)):
                os.kill(pid,signal.SIGKILL)
            for k in children:
                if item(P/str(k)):
                    try:os.kill(k,signal.SIGTERM)
                    except ProcessLookupError:pass
            finished.append({'script':r['script'],'args':r['args'],'pid':pid,'idle_children':len(children)})
            del valid[pid]
        if valid:time.sleep(2)
    native.write(HERE/'extension_queues_cancelled.json',dict(started=started,finished=native.utc(),disabled_resumers=stopped,cancelled_submitters=finished,scope='Coordinator cancelled optional unstarted sample expansion. Previously claimed native trials completed normally. No formal cells or committed ablation cohort was cancelled. All existing per-seed receipts are retained.'))
    print('optional submitters closed',len(finished),flush=True)
