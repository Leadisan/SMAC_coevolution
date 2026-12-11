from pathlib import Path
from math import dist
RANGE={73:.1,74:6.,4:7.};RAD={73:.5,74:.625,4:1.}
def hp(u):return u[2]+u[3]
def volley(u,v):
    if u[0]==73:return 16. if v[3]>0 else 14.
    if u[0]==74:return (13. if v[0]==73 else 18.)-(v[3]<=0)
    return (30. if v[0]==73 else 20.)-2*(v[3]<=0)
def assignment(row,a):
    u=row['allies'][a];cmd=row['actions'][int(a[1:])];vs=row['visible_enemies']
    if cmd>=6:
        t='e'+str(cmd-6)
        if t in vs:return t,'explicit'
    if cmd==1:
        candidates=sorted((dist(u[1],v[1]),t) for t,v in vs.items() if dist(u[1],v[1])<=RANGE[u[0]]+RAD[u[0]]+RAD[v[0]]+.02)
        if candidates:return candidates[0][1],'auto'
    return None,None
def estimate_key(kind,mode):return str(kind)+'_'+mode
def released(f,g):
    return [a for a,u in f['allies'].items() if a in g['allies'] and g['allies'][a][4]>max(0.,u[4]-8)+.3]
