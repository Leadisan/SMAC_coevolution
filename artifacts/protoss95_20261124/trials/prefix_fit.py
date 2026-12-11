"""Exact shared-prefix training and grouped out-of-sample validation for a staged skill router."""
from collections import defaultdict,Counter
from pathlib import Path
import json,sys
import numpy as np
from decision import HERE, BASE, read
from learn import location,episode,frames
from dispatch_fit import Samples
from prefix_router import context,select
FULL=('geometry_blend','shot_history_safe','forward_model',BASE,'screen_orbit','giant_lock')
CORE=tuple(a for a in FULL if a not in ('geometry_blend','giant_lock'))
CACHE=HERE/'prefix_data'
def game(panel,i,arms):
    traces={};out={};seed=None;signature=None
    for a in arms:
        p=location(panel,a,i);ep=episode(p);s=(ep['sc2_seed'],ep['scenario_sha256'],ep['initial_state_sha256'])
        if signature is None:signature=s
        else:assert s==signature
        traces[a]=frames(p);out[a]=int(ep['outcome']=='win')
    def make(active,j,depth):
        while len(active)>1 and j<len(traces[active[0]]):
            f=traces[active[0]][j];cmd=defaultdict(list)
            for a in active:
                other=traces[a][j]
                assert all(f[k]==other[k] for k in ('before','step','allies','visible_enemies','masks'))
                cmd[tuple(other['actions'])].append(a)
            if len(cmd)==1:j+=1;continue
            orders=list(cmd);ref=orders[0];fm=[None]+[context(f['allies'],f['visible_enemies'],ref,o,f['step'],depth,cmd[ref],cmd[o],FULL) for o in orders[1:]]
            return dict(features=fm,children=[make(cmd[o],j+1,depth+1) for o in orders],step=f['step'])
        assert len(active)==1 or len({(len(traces[a]),out[a]) for a in active})==1
        return dict(skill=active[0],outcome=out[active[0]])
    return dict(panel=panel,i=i,seed=signature[0],outcomes=out,tree=make(arms,0,0))
def collect(panels):
    CACHE.mkdir(exist_ok=True)
    v=[]
    for p in panels:
        if not p.startswith('train'):raise ValueError(p)
        all_arms=CORE if p.startswith('trainbig') else FULL
        dest=CACHE/(p+'.json')
        if not dest.exists():
            cases=[game(p,j,all_arms) for j in range(1,1+len(read(HERE/'manifests'/(p+'.json'))['episodes']))]
            tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(cases,separators=(',',':')));tmp.replace(dest)
        v.extend(read(dest))
    assert len({x['seed'] for x in v})==len(v);return v
def assess(node,model,samples=None,panel=None):
    if 'outcome' in node:return node['outcome']
    options=[assess(n,model,samples,panel) for n in node['children']]
    if samples is not None:
        for k,f in enumerate(node['features'][1:],1):
            samples.append(dict(panel=panel,f={'switch':f},d={'switch':options[k]-options[0]}))
    choice=select(node['features'],model) if model else 0
    return options[choice]
def fit(rows,depth,leaf,risk,threshold,iter_n):
    model=None
    for _ in range(iter_n):
        labels=[]
        for r in rows:assess(r['tree'],model,labels,r['panel'])
        s=Samples(labels,'switch')
        model={'order':FULL,'tree':s.tree(depth,leaf,np.arange(len(s.panel))), 'risk':risk,'threshold':threshold}
    return model
def metric(rows,mod):
    vals=[assess(r['tree'],mod) for r in rows];old=[r['outcomes'][next(iter(r['outcomes']))] for r in rows]
    return dict(wins=sum(vals),reference=sum(old),n=len(rows),saved=sum(a>b for a,b in zip(vals,old)),lost=sum(a<b for a,b in zip(vals,old)))
def main(panels,name):
    rows=collect(panels);configs=[(1,14,.3,.01,1),(2,18,.5,.02,1),(2,28,.5,.02,2),(3,28,.65,.03,2)]
    cv=[]
    for pars in configs:
        record={}
        for p in panels:
            train=[r for r in rows if r['panel']!=p];hold=[r for r in rows if r['panel']==p]
            m=fit(train,*pars);record[p]=metric(hold,m)
        full=[v for p,v in record.items() if 'big' not in p];aux=[v for p,v in record.items() if 'big' in p]
        sc=lambda group:sum(v['saved']-v['lost'] for v in group)-.3*sum(max(0,v['lost']-v['saved']) for v in group)
        score=sc(full)+.35*sc(aux)
        cv.append((score,pars,record))
    _,best,record=max(cv,key=lambda x:x[0]);model=fit(rows,*best)
    report=dict(complete_openings=len(rows),cv=[dict(selection_score=q,parameters=p,groups=r) for q,p,r in cv],selected=best,
                fit=metric(rows,model),grouped_selected=record,complete_arms=FULL,additional_core=CORE)
    import run
    out=HERE/'models'/(name+'.json');run.n.write(out,json.loads(json.dumps(model)));run.n.write(HERE/'models'/(name+'_fit.json'),json.loads(json.dumps(report)))
    locks={}
    for a in FULL:
        x=run.n.arm_path(a);locks.update(run.n.read(x)['sources']);locks.update(run.n.frozen(x))
    for x in (HERE/'prefix_router.py',HERE/'prefix_fit.py',HERE/'dispatch.py',HERE/'dispatch_fit.py',HERE/'decision.py',out):locks.update(run.n.frozen(x))
    run.n.write(run.n.arm_path(name),dict(module=str((HERE/'prefix_router.py').relative_to(run.ROOT)),variant=name,sources=locks))
    print(name,report['fit'],record,flush=True)
if __name__=='__main__':main(sys.argv[1].split(','),sys.argv[2])
