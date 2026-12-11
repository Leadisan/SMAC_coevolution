"""Read only completed pairs, audit them on SC2 and resume safely in batches."""
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import evidence as audit
if __name__=='__main__':
    s,arms,n,w=sys.argv[1:];n=int(n);w=int(w)
    jobs=[(s,a,i) for i in range(1,n+1) for a in arms.split(',')]
    while jobs:
        ready=[j for j in jobs if all((audit.HERE/'games'/j[0]/k/f'{j[2]:03d}'/'completion.json').exists() for k in (j[1],'split_muster'))]
        if not ready:
            time.sleep(5);continue
        with ProcessPoolExecutor(w) as p:list(p.map(audit.chunk,[ready[i::w] for i in range(min(w,len(ready)))]))
        done=set(ready);jobs=[j for j in jobs if j not in done]
        print(len(jobs),'left',flush=True)
