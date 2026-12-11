"""Three-seed CEM on separately sampled one-, two-, three- and full-team training starts."""
import ctypes as c
from pathlib import Path
import gzip,json,math
import numpy as np
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent
OLD=HERE.parents[1]/'races_20261121/zerg'
lib=c.CDLL(str(HERE/'curriculum.so'))
lib.arena.restype=c.c_double
lib.arena.argtypes=[c.POINTER(c.c_double),c.POINTER(c.c_double),c.c_int,c.c_int]
U=c.c_double*50;P=c.c_double*20
type_id={105:1,107:2,9:3,'zergling':1,'hydralisk':2,'baneling':3}
def raw(parties):
    v=[0.]*50
    for side,units in enumerate(parties):
        for index,(kind,pos,h,cd) in enumerate(units):
            start=(side*5+index)*5;v[start:start+5]=[*pos,h,cd or 0.,type_id[kind]]
    return U(*v)
def examples():
    ds={n:[] for n in [1,2,3,5]}
    for split in ['dev','refine','devB','devC','devD']:
        f=OLD/(split+'.json')
        m=json.loads(f.read_bytes())
        for i,v in enumerate(m['episodes']):
            cfg=v['episode_config'];gen=cfg['team_gen'];teams=[]
            for side in ['ally','enemy']:
                units=[]
                for k,p in zip(gen[side+'_team'],cfg[side+'_start_positions']['item']):
                    units.append([k,[max(1.5,min(30.5,z+.18*len(units))) for z in p],{1:35,2:90,3:30}[type_id[k]],0])
                teams.append(units)
            ds[5].append(raw(teams))
            d=OLD/'games'/split
            src=next((f for a in ('forecast','tree1','screen_snipe','base') if (f:=d/a/f'{i:03d}'/'trace.gz').is_file()),None)
            if not src:continue
            with gzip.open(src,'rt') as t:rows=json.load(t)
            for n in (1,2,3):
                stage=[r for r in rows if len(r[1])==n and 0<len(r[2])<=n+1]
                for r in stage[::max(5,len(stage)//2)]:
                    ds[n].append(raw([list(r[1].values()),list(r[2].values())]))
    return ds
def train(seed):
    data=examples();rng=np.random.default_rng(seed);mu=np.full(20,.5);sig=np.full(20,.27);history=[]
    for g,n in enumerate([1,1,2,2,3,3,5,5,5,5,5,5]):
        if g==6:sig=np.maximum(sig,.20)
        params=np.clip(rng.normal(mu,sig,(36,20)),0,1);params[0]=mu
        ids=rng.choice(len(data[n]),size=min(32 if n==5 else 42,len(data[n])),replace=False)
        tests=[(data[n][int(idx)],int(rng.integers(12))) for idx in ids]
        scores=[sum(lib.arena(state,P(*p),version,88 if n==5 else 48) for state,version in tests)/len(tests) for p in params]
        elite=params[np.argsort(scores)[-8:]];mu=.30*mu+.70*elite.mean(axis=0);sig=np.maximum(.075,.30*sig+.70*elite.std(axis=0))
        history.append([g,n,len(tests),float(np.median(scores)),float(max(scores))])
    return dict(seed=seed,weights=mu.tolist(),history=history,opportunities={n:len(v) for n,v in data.items()})
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:result=list(pool.map(train,[37,211,907]))
    (HERE/'curriculum_weights.json').write_text(json.dumps(result,indent=2)+'\n')
    print([(r['seed'],r['history'][-1]) for r in result])
