"""First assignment on fixed dev histories with/without inherited opening M. No policy rollout."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from paper_coev.coev_v14 import legacy, viability, contracts
from paper_coev.coev_v14.common import DIR, STARTS, run_dir, read, sha
from paper_coev.protocol import assert_paired
from paper_coev.coev_v13.evidence import _alignment

OUT=Path(__file__).resolve().parent
def data(t):
    assert '_dev_explore_' in t
    p=DIR/'jobs'/t
    assert read(p/'ok.json')['sha']==sha(p/'result.json')
    return read(p/'result.json')

def at(frames, tasks, program, history):
    events={}
    for t,f in enumerate(frames[:-1]):
        assert 'route_inputs' in f and t==f['step']
        state=viability._state(f,True)
        if not t:
            routes={k:contracts.Route(contracts.overlay(program,'2',task),dict(history,**{'2':dict(task=task)}),state) for k,task in tasks.items()}
        for k in list(routes):
            route=routes[k]
            s=state.copy()
            m=route.assign(s)
            if '2' in m:
                events[k]=dict(t=t,slots=np.flatnonzero(m['2']).tolist())
                del routes[k]
            else:
                route.last=np.array(f['commands'],int)
        if not routes:break
    return events

def run(s):
    path=run_dir(s)/'decisions'
    r=read(path/'initial.json')
    history,program=legacy.initial(s)
    left,right=[data(r['sources'][k]) for k in ['base','incumbent']]
    assert_paired(left,right)
    q=read(path/'after_opening.json')
    tasks=q['menu']
    pairs=[]
    for i,(a,b) in enumerate(zip(left['episodes'],right['episodes'],strict=True)):
        x,y=[u['planner_telemetry']['trace'] for u in (a,b)]
        horizon=min(len(x),len(y))-1
        d=next((j for j in range(horizon) if x[j]['commands']!=y[j]['commands']),None)
        assert not _alignment(x,y,horizon-1 if d is None else d)
        events0=at(x,tasks,program,history)
        if d is None:
            assert len(x)==len(y) and all(v['obs']==w['obs'] for v,w in zip(x[:-1],y[:-1],strict=True))
            events1=events0
        else:events1=at(y,tasks,program,history)
        pairs.append(dict(index=i,old=events0,new=events1,first=d,horizon=horizon,
            out=''.join('W' if ep['won'] else 'L' for ep in (a,b))))
    rows={}
    for k in tasks:
        c=Counter()
        for p in pairs:
            o=p['old'].get(k)
            n=p['new'].get(k)
            c['old']+=int(bool(o))
            c['new']+=int(bool(n))
            if n and not o:
                assert p['first'] is not None and n['t']>p['first']
                c['added']+=1
                c['added_'+p['out']]+=1
                c['added_inside']+=int(n['t']<p['horizon'])
            if o and not n:
                assert p['first'] is not None and o['t']>p['first']
                c['removed']+=1
                c['removed_inside']+=int(o['t']<p['horizon'])
            if n and o:
                c['both']+=1
                c['different_first']+=int(n!=o)
                c['different_slots']+=int(n['slots']!=o['slots'])
                c['earlier']+=int(n['t']<o['t'])
                c['later']+=int(n['t']>o['t'])
        assert c['new']==q['validation']['replay'][k]['skills']['2']['games']
        c['net']=c['new']-c['old']
        rows[k]=dict(c)
    return dict(s=s,counts=rows,cases=pairs)

if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        values=list(pool.map(run,STARTS))
    total=Counter()
    for v in values:
        for k in 'ab':
            c=v['counts'][k]
            total.update(c)
            print(v['s'],k,c['old'],c['new'],c['net'],c.get('added',0),c.get('removed',0))
    print(total)
    (OUT/'opportunity_check.json').write_text(json.dumps(dict(total=dict(total),seeds=values),indent=1))
