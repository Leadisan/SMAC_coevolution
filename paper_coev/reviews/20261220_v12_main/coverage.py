"""Post-study replay of task triggers on the exact available pre-request dev panels.

Checks preconditions only. It cannot predict changes in state after an intervention.
No jobs are submitted. No admission rule is retroactively introduced.
"""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from feedback import R, OUT, OPS, read, impossible

def observed(r):
    samples=[e['planner_telemetry'] for e in r['episodes']]
    frames=[f for e in samples for f in e['trace'][:-1]]
    lengths=np.array([len(t['trace'])-1 for t in samples])
    starts=np.r_[0,np.cumsum(lengths[:-1])]
    ids=np.repeat(np.arange(len(samples)),lengths)
    assert len(samples)==192
    get=lambda name:np.asarray([f[name] for f in frames])
    cols=lambda x:x[:,None]
    t=get('step')
    xy=get('pos')
    hp=get('hp')
    live=hp>0
    types=get('types')
    shoot=(get('legal')[:,:,None]&(1<<np.arange(5)))>0
    prev=get('roles')
    owner=np.roll(np.where(prev=='base','0',prev).astype(int),1,axis=0)
    owner[starts]=0
    last=np.roll(get('commands'),1,axis=0)
    last[starts]=0
    seen=(get('enemy')>=0)
    count=np.sum(last[:,:,None]==(np.arange(5)+6),axis=1)
    past=np.cumsum(last>=6,axis=0)
    has=past-past[starts][ids]>0
    contact=np.array([e['contact'] if e['contact'] is not None else 999 for e in samples])
    dist=np.linalg.norm(xy[:,:,None]-xy[:,None,:],axis=-1)
    diameter=dist[starts].max((1,2))[ids]
    dist[:,np.arange(5),np.arange(5)]=99.
    gap=np.where(live[:,None,:],dist,99.).min(2)
    center=(xy*live[:,:,None]).sum(1)/np.maximum(1,live.sum(1))[:,None]
    state=dict(t=cols(t),diameter=cols(diameter),type=types,hp=hp,danger=get('nearest'),
               alive=cols(get('alive')),joint=cols(get('joint')),shooters=cols(get('ready')),
               exposed=cols(get('exposed')),seen=cols(seen.sum(1)),radius=cols(get('radius')),
               previous=owner,contact_age=cols(np.maximum(-1,t-contact[ids])),ready=shoot.any(2),
               attacked_by_peers=(shoot*count[:,None,:]).sum(2),has_shot=has,last_attack=last>=6,
               alone=gap>=4.,nearest_ally=gap,offset=np.linalg.norm(xy-center[:,None,:],axis=-1),
               weak=cols(((get('enemy')<=.4)&seen).any(1)))
    for i,k in enumerate(('stalkers','zealots','giants')):state[k]=cols((types==i).sum(1))
    return state,live,ids

def onset(state,live,ids,rules):
    """First eligible entry before any overlay, unit mask independent of subsequent rules."""
    candidates=np.zeros_like(live)
    for rule in rules:
        keep=live.copy()
        for c in rule['when']:keep&=OPS[c['op']](state[c['x']],c['v'])
        if rule['until']:
            end=np.ones_like(keep)
            for c in rule['until']:end&=OPS[c['op']](state[c['x']],c['v'])
            keep&=~end
        candidates|=keep
    return int(len(np.unique(ids[candidates.any(1)])))

def main():
    work=defaultdict(list)
    for p in sorted((R/'calls').glob('demand_*/accepted.json')):
        name=p.parent.name
        _,s,a,k=name.split('_')
        d=R/'seeds'/s/'decisions'
        if a=='forecast':tag=read(d/'initial.json')['sources']['base']
        else:
            parent='D' if a=='adaptive' else a
            q=read(d/f'{parent}_plan{int(k)-1}.json')
            tag=q['sources'][q['history']['choice']]
        assert '_dev_explore_192_' in tag
        task=read(p)['answer']
        work[tag].append((name,task))
    rows=[]
    for tag,tasks in sorted(work.items()):
        state,live,ids=observed(read(R/'jobs'/tag/'result.json'))
        for key,task in tasks:
            n=onset(state,live,ids,task['rules'])
            rows.append(dict(call=key,reference=tag,n=n,issues=[impossible(q) for q in task['rules'] if impossible(q)]))
    rows.sort(key=lambda q:(q['n'],q['call']))
    assert len(rows)==48
    print(len(rows),'contracts, zero opportunities',sum(q['n']==0 for q in rows),'fewer than 10',sum(q['n']<10 for q in rows))
    print(rows[:5])
    (OUT/'coverage.json').write_text(json.dumps(rows,indent=2)+'\n')
if __name__=='__main__':main()
