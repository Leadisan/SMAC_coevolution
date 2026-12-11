"""Descriptive bound-role outcomes in the original game's next four decisions; never tune using these."""
from collections import Counter
from math import dist
from inspect_pairs import entire
from runner import HERE,BASE,SPLITS,native
from importlib.util import spec_from_file_location,module_from_spec
spec=spec_from_file_location('local_actor_values',HERE/'features.py');feat=module_from_spec(spec);spec.loader.exec_module(feat)
def observe(trace,j,front,actor,target):
    finish=min(j+4,len(trace)-1)
    out=dict(four_frames=(finish==j+4),moved_first=False,reached=False,fired=False,pointed_and_fired=False,front_survived=False,target_lost_from_view=False)
    u=trace[j]['allies'][actor]
    if j+1<len(trace) and actor in trace[j+1]['allies']:
        out['moved_first']=dist(u[1],trace[j+1]['allies'][actor][1])>.4
    if target not in trace[finish]['visible_enemies']:out['target_lost_from_view']=True
    out['front_survived']=front in trace[finish]['allies']
    for t in range(j,finish+1):
        row=trace[t];v=row['visible_enemies'].get(target);u=row['allies'].get(actor)
        if not u:break
        if v and feat.gap(u,v)<=.001:out['reached']=True
        if t>=finish:break
        later=trace[t+1]['allies'].get(actor)
        if later and later[4]>max(0,u[4]-8)+.5:
            out['fired']=True
            if v and row['actions'][int(actor[1:])]==6+int(target[1:]):out['pointed_and_fired']=True
    return out
def summarize(splits,arm,n):
    samples=[]
    for s in splits:
        for i in range(1,n+1):
            r,x,_=entire(HERE,s,arm,i);_,y,_=entire(HERE,s,BASE,i)
            for j,row in enumerate(x):
                given=row.get('tactic',{}).get('handoff',{})
                if not given.get('entry'):continue
                front,actor,target=[given[k] for k in ('front','helper','target')]
                shared=j<len(y) and all(x[k]['before']==y[k]['before'] and x[k]['actions']==y[k]['actions'] for k in range(j)) and row['before']==y[j]['before']
                alt=observe(x,j,front,actor,target)
                old=observe(y,j,front,actor,target) if shared else None
                samples.append(dict(seed=r['sc2_seed'],step=row['step'],front=front,helper=actor,target=target,original=old,candidate=alt))
                break
    matched=[v for v in samples if v['original'] is not None]
    return dict(total=len(samples),matched=len(matched),counts={k:{key:sum(x[k][key] for x in matched) for key in ('four_frames','moved_first','reached','fired','pointed_and_fired','front_survived','target_lost_from_view')} for k in ('original','candidate')},cases=samples)
if __name__=='__main__':
    import sys
    if sys.argv[1]=='pilot':x=summarize(SPLITS,'initiative',8)
    else:x=summarize(('confirmA','confirmB','confirmC'),'combined',100)
    native.write(HERE/f'local_{sys.argv[1]}.json',x);print(x['total'],x['matched'],x['counts'])
