"""Stop only the superseded queue after a cross-race seed allocation correction."""
import os,signal,time
from pathlib import Path
import psutil
from study import HERE,native
expected=['batch','dev,verify','giant_cover_switch,expanded_switch','6']
found=[]
for proc in psutil.process_iter(['pid','ppid','cmdline']):
 cmd=proc.info['cmdline'] or []
 if cmd[-4:]==expected and len(cmd)>=2 and cmd[1].endswith('study.py') and Path(proc.cwd()).resolve()==HERE:found.append(proc)
ids={x.pid for x in found};parents=[q for q in found if q.ppid() not in ids]
assert len(parents)<=1,parents
for p in parents:
    p.suspend();children=p.children(recursive=True)
    for q in reversed(children):
        try:q.terminate()
        except psutil.NoSuchProcess:pass
    p.resume();p.terminate()
    psutil.wait_procs([p,*children],timeout=3)
print('retired pools',len(parents),flush=True)
