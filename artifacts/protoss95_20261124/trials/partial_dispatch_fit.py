"""Train each first-divergence skill gate on its measured episodes; score only complete menus."""
from collections import Counter
from itertools import product
from pathlib import Path
import json,math,sys
import numpy as np
from dispatch_fit import sample,Samples,deploy
from decision import HERE,BASE,read
COMMON=['forward_model','shot_history_safe','screen_orbit','giant_lock','geometry_blend']
EXTRA=['forward_model','shot_history_safe','screen_orbit']
def fit(panels,aux_panels,name):
    rows=sum([sample(s,COMMON) for s in panels],[])
    extra=sum([sample(s,EXTRA) for s in aux_panels],[])
    assert set(panels).isdisjoint(aux_panels)
    samples={a:Samples(rows+(extra if a in EXTRA else []),a) for a in COMMON}
    rec=[]
    for depth,minleaf in ((0,12),(1,12),(1,22),(2,15),(2,30)):
        choices={}
        for p in [*panels,None]:
            choices[p]={a:m.tree(depth,minleaf,np.flatnonzero(m.panel!=p) if p is not None else np.arange(len(m.panel))) for a,m in samples.items()}
        for risk,cut in product((.0,.45,.85),(.0,.025,.055)):
            panels_gain=[];panels_loss=[]
            for p in panels:
                deltas=[row['d'].get(deploy(row,choices[p],risk,cut),0) for row in rows if row['panel']==p]
                panels_gain.append(deltas.count(1));panels_loss.append(deltas.count(-1))
            score=sum(panels_gain)-sum(panels_loss)-.4*math.sqrt(sum(panels_gain)+sum(panels_loss))-.3*sum(max(0,l-g) for l,g in zip(panels_loss,panels_gain))
            rec.append(dict(cv=score,depth=depth,minleaf=minleaf,risk=risk,threshold=cut,gains=panels_gain,lost=panels_loss,trees=choices[None]))
    best=max(rec,key=lambda r:(r['cv'],-r['depth'],r['risk'],r['threshold']))
    plan={k:best[k] for k in ('trees','risk','threshold')}
    sel=[deploy(r,plan['trees'],best['risk'],best['threshold']) for r in rows]
    ds=[r['d'].get(a,0) for r,a in zip(rows,sel)]
    report=dict(evaluation_groups=panels,auxiliary_training_groups=aux_panels,total_complete_menu=len(rows),
                supplemental_rows=len(extra),known_arm_games={a:len(rows)+(len(extra) if a in EXTRA else 0) for a in COMMON},
                cross_validation_units='complete native scenario; no unmeasured geometry outcome imputed',
                baseline=sum(r['base'] for r in rows),gains=ds.count(1),lost=ds.count(-1),selected={k:v for k,v in best.items() if k!='trees'},chosen=Counter(sel))
    for file,obj in [(name+'.json',plan),(name+'_coverage_fit.json',report)]:
        p=HERE/'models'/file
        if p.is_file():assert read(p)==obj
        else:p.write_text(json.dumps(obj,indent=2))
    import run
    locks={}
    for a in [BASE,*COMMON]:
        p=run.n.arm_path(a);locks.update(run.n.read(p)['sources']);locks.update(run.n.frozen(p))
    for p in (HERE/'partial_dispatch_fit.py',HERE/'dispatch_fit.py',HERE/'dispatch.py',HERE/'decision.py',HERE/'learn.py',HERE/'models'/(name+'.json')):locks.update(run.n.frozen(p))
    run.n.write(run.n.arm_path(name),dict(module=str((HERE/'dispatch.py').relative_to(run.ROOT)),variant=name,sources=locks))
    print(report)
if __name__=='__main__':
    panels,extra,name=sys.argv[1:4];fit(panels.split(','),extra.split(',') if extra else [],name)
