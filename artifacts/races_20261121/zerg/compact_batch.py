from budgeted import *
from run import read,manifest
from math import dist
if __name__=='__main__':
    import sys
    s,arms,start,end,n=sys.argv[1:];assert s.startswith('dev')
    ids=[]
    for ep in read(manifest(s))['episodes'][int(start):int(end)]:
        ps=ep['episode_config']['ally_start_positions']['item']
        if max(dist(p,q) for p in ps for q in ps)<6:ids.append(ep['index'])
    ids=ids[:int(n)];print(ids,flush=True)
    jobs=[(s,a,i) for i in ids for a in arms.split(',')]
    with ProcessPoolExecutor(12) as p:list(p.map(guarded,jobs))
