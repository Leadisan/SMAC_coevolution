"""Reversible throughput scheduling: let discovery workers finish their current trials, then yield submission."""
from study import *
import signal
P=Path('/proc')
PAUSE={'late_probe.py','helper_panel.py','cooled_panel.py','chain_panel.py','turn_batch.py','wave_cases.py','lure_panel.py','deficits.py','endgame_panel.py','quorum_batch.py','menu_train_games.py','screen.py','targeted.py'}
def item(p):
    try:
        if (p/'cwd').resolve()!=HERE:return
        args=(p/'cmdline').read_bytes().decode().split('\x00');stat=(p/'stat').read_text().split(') ')[1].split();pid=int(p.name)
        if len(args)<2 or not args[0].endswith('/python') or not args[1].endswith('.py'):return
        return pid,int(stat[1]),stat[19],args[1],args[2:]
    except (FileNotFoundError,PermissionError,ValueError,ProcessLookupError):return
def eligible(script,args):
    if script in PAUSE:return True
    if script=='study.py':return args and args[0]=='batch' and not any('hold' in a for a in args)
    if script=='warm_development.py':return args and args[0] in {'warm_balanced_training.json','warm_new_development.json'}
    return False
def pause():
    procs={v[0]:v for p in P.glob('[0-9]*') if (v:=item(p))};hold=[]
    for pid,pp,birth,script,args in procs.values():
        if pp in procs or not eligible(script,args):continue
        os.kill(pid,signal.SIGSTOP);hold.append(dict(pid=pid,birth=birth,script=script,args=args))
    native.write(HERE/'development_queue_priority.json',dict(held=hold,when=native.utc(),scope='Only submission parents of optional development trials are suspended. Their active SC2 games finish. All native receipts and queued cases remain intact. Resume by process birth identity after formal triad.'))
    print('held',len(hold),[(c['script'],c['pid']) for c in hold],flush=True)
def resume():
    held=native.read(HERE/'development_queue_priority.json')['held'];released=[]
    for r in held:
        pid=r['pid'];v=item(P/str(pid))
        if v and v[2]==r['birth'] and v[3]==r['script']:os.kill(pid,signal.SIGCONT);released.append(pid)
    native.write(HERE/'development_queue_resumption.json',dict(released=released,when=native.utc()));print('resumed',len(released))
if __name__=='__main__':
 if sys.argv[1]=='prioritize':pause()
 else:
    from previous_reference import MAP
    while not all((native.home(s,a,i)/'completion.json').exists() for h,f in MAP.items() for (s,a) in [(h,BASE),(h,'cost_team'),(f,'protected_quorum')] for i in range(1,101)):time.sleep(15)
    resume()
