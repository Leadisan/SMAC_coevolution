"""Terminate only this study's superseded dev pools; completed receipts are reusable."""
import os,signal
from pathlib import Path
jobs={};parents={}
for proc in Path('/proc').glob('[0-9]*'):
    try:
        argv=(proc/'cmdline').read_bytes().split(b'\0');info=(proc/'stat').read_text().rsplit(')',1)[1].split();p=int(proc.name);parents[p]=int(info[1])
        if len(argv)>4 and argv[1]==b'artifacts/races_20261121/zerg/run.py' and argv[2]==b'batch' and argv[3] in (b'dev',b'refine'):
            jobs[p]=argv[4].decode()
    except (FileNotFoundError,ProcessLookupError,PermissionError,IndexError):continue
roots=set(jobs)
for _ in range(5):roots|={pid for pid,par in parents.items() if par in roots}
for pid in sorted(roots,reverse=True):
    try:os.kill(pid,signal.SIGTERM)
    except ProcessLookupError:pass
print('Retired superseded dev pools',sorted(set(jobs.values())),'own processes and descendants',len(roots))
