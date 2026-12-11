"""Offline native shots during repeatedly issued edge STOP vs step forward. Dev only."""
from analyze import *
from collections import defaultdict
stats=defaultdict(lambda:[0,0,0,0]);seeds=defaultdict(set)
for p in (HERE/'games/dev').rglob('observer.json'):
    obs=read(p);g=read(p.parent/'result.json')
    if obs['replay']!=g['replay']:continue
    shots=obs['sides']['1']['fires'];rows=json.load(gzip.open(p.parent/'trace.gz','rt'))
    for t,ours,foes,act,_ in rows:
        for an,u in ours.items():
            if u[0]!=107 or not foes or u[3]>8:continue
            k=act[int(an[1:])];ds=[dist(v[1],u[1]) for v in foes.values()]
            if not 5<min(ds)<=5.88:continue
            got=any(an==a and 2+t*8<frame<=10+t*8 for frame,a,e in shots)
            key=('stop' if k==1 else 'move' if 2<=k<=5 else 'attack');q=stats[key];q[0]+=1;q[1]+=got;seeds[key].add(g['seed'])
print(dict(stats),{k:len(v) for k,v in seeds.items()})
