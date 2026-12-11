"""Train lower-skill choice on paired completed games; leave entire seed panels out."""
from collections import defaultdict
from pathlib import Path
from itertools import product
import json,sys
import numpy as np
from decision import BASE,HERE,opening
from dispatch import features,proposal
from learn import read,location,frames,episode

CACHE=HERE/'feature_cache'
def sample(panel,targets):
    rows=[]
    for i in range(1,len(read(HERE/'manifests'/(panel+'.json'))['episodes'])+1):
        p=location(panel,BASE,i);be=episode(p)
        row=dict(panel=panel,i=i,base=int(be['outcome']=='win'),d={},f={})
        bt=None
        for a in targets:
            q=location(panel,a,i);ae=episode(q)
            assert all(be[k]==ae[k] for k in ('sc2_seed','scenario_sha256','initial_state_sha256'))
            row['d'][a]=int(ae['outcome']=='win')-row['base']
            cache=CACHE/panel/a/f'{i:03}.json'
            if cache.is_file(): row['f'][a]=read(cache);continue
            if bt is None:bt=frames(p)
            at=frames(q);f=None
            for b,c in zip(bt,at):
                assert all(b[k]==c[k] for k in ('before','step','allies','visible_enemies','masks'))
                if b['actions']!=c['actions']:
                    f=features(b['allies'],b['visible_enemies'],b['actions'],c['actions'],b['step'])
                    break
            if f is None: assert len(bt)==len(at) and be['outcome']==ae['outcome']
            cache.parent.mkdir(exist_ok=True,parents=True);cache.write_text(json.dumps(f))
            row['f'][a]=f
        rows.append(row)
    return rows

LIMITS={
    'actor_type':[10,73.5],'new_kind':[1,10,73.5],'old_kind':[1,10,73.5],
    'actor_hp':[.35,.55,.72,.85,.98],'actor_shield':[0,10,25,40,60,80],
    'actor_cd':[.1,4,8,14,20],'actor_nearest':[2,4,6,8], 'stage':[3,7,15,26,45],
    'old_gap':[-1,-.1,.2,1,5,10],'new_gap':[-1,-.1,.2,1,5,10],
    'old_hp':[0,25,60,100,150],'target_hp':[0,25,60,100,150],
    'old_dodge':[-.8,-.2,.2,.8], 'new_dodge':[-.8,-.2,.2,.8],
    'health_balance':[-150,-65,0,65,150],'visible_energy':[100,220,360,500,700],
    'first_contact':[2,5,8,12], 'local_threat_hp':[20,55,95,145],
    'diameter':[6,12,18],'isolation':[3,5,8],
}
class Samples:
    def __init__(self,rows,a):
        valid=[r for r in rows if r['f'][a] is not None]
        self.panel=np.array([r['panel'] for r in valid]);self.outcome=np.array([r['d'][a] for r in valid],dtype=float)
        self.cuts=[];mask=[]
        if valid:
            for k in sorted(valid[0]['f'][a]):
                x=np.array([r['f'][a][k] for r in valid])
                for t in LIMITS.get(k,[.5,1.5,2.5,3.5,4.5]):
                    if np.all(x<=t) or np.all(x>t):continue
                    self.cuts.append((k,t));mask.append(x<=t)
        self.mask=np.array(mask,dtype=bool)
    def tree(self,depth,minleaf,idx):
        y=self.outcome[idx];total=y.sum();n=y.size
        leaf=dict(samples=int(n),gains=int((y>0).sum()),losses=int((y<0).sum()))
        if depth==0 or n<2*minleaf or abs(y).sum()<3 or not self.cuts:return leaf
        mask=self.mask[:,idx];nl=mask.sum(axis=1);nr=n-nl
        yl=np.sum(mask*y,axis=1);yr=total-yl
        score=yl*yl/(12+nl)+yr*yr/(12+nr)-total*total/(12+n)
        score[(nl<minleaf)|(nr<minleaf)]=-999
        ix=int(score.argmax())
        if score[ix]<.14:return leaf
        left=mask[ix];f,t=self.cuts[ix]
        return dict(f=f,cut=t,y=self.tree(depth-1,minleaf,idx[left]),n=self.tree(depth-1,minleaf,idx[~left]))
def deploy(row,trees,risk,threshold):
    events=defaultdict(dict)
    for a,f in row['f'].items():
        if f is not None: events[f['stage']][a]=f
    for t in sorted(events):
        a=proposal(trees,events[t],risk,threshold)
        if a:return a
    return BASE
def fit(rows,arms):
    samples={a:Samples(rows,a) for a in arms}
    panels=sorted(set(r['panel'] for r in rows))
    metrics=[]
    for depth,minleaf in ((0,8),(1,10),(1,20),(2,12),(2,28)):
        models={}
        for p in [*panels,None]:
            models[p]={a:v.tree(depth,minleaf,np.flatnonzero(v.panel!=p) if p is not None else np.arange(len(v.panel))) for a,v in samples.items()}
        for risk,threshold in product((.0,.45,.85),(.0,.025,.055)):
            changes=defaultdict(list)
            for r in rows:
                chosen=deploy(r,models[r['panel']],risk,threshold)
                changes[r['panel']].append(r['d'].get(chosen,0))
            gains=[sum(x==1 for x in changes[p]) for p in panels];lost=[sum(x==-1 for x in changes[p]) for p in panels]
            risk_score=sum(gains)-sum(lost)-.4*(sum(gains)+sum(lost))**.5
            block_penalty=sum(max(0,l-g) for l,g in zip(lost,gains))*.3
            metrics.append(dict(gains=gains,lost=lost,cv=round(risk_score-block_penalty,5),depth=depth,minleaf=minleaf,risk=risk,threshold=threshold,trees=models[None]))
    best=max(metrics,key=lambda m:(m['cv'],-m['depth'],m['risk'],m['threshold']))
    return panels,metrics,best
if __name__=='__main__':
    groups,arms,model=sys.argv[1:4];panels=groups.split(',');arms=arms.split(',')
    assert all(p.startswith('train') for p in panels)
    rows=sum([sample(p,arms) for p in panels],[])
    panels,metrics,best=fit(rows,arms)
    out=HERE/'models'
    plan={k:best[k] for k in ('trees','risk','threshold')}
    pred=[deploy(r,plan['trees'],plan['risk'],plan['threshold']) for r in rows]
    delta=[r['d'].get(a,0) for r,a in zip(rows,pred)]
    d=dict(panels=panels,n=len(rows),baseline=sum(r['base'] for r in rows),gains=delta.count(1),lost=delta.count(-1),
        row_choices=[dict(panel=r['panel'],i=r['i'],chosen=a) for r,a in zip(rows,pred)],
        metrics=[{k:v for k,v in m.items() if k!='trees'} for m in metrics],selected={k:v for k,v in best.items() if k!='trees'})
    for f,obj in [(model+'.json',plan),(model+'_dispatch_fit.json',d)]:
        p=out/f
        if p.exists():assert read(p)==obj
        else:p.write_text(json.dumps(obj,indent=2))
    print('episodes',d['n'],'base',d['baseline'],'gains',d['gains'],'lost',d['lost'],'out-of-fold',d['selected'])
    import run
    locks=run.n.read(run.n.arm_path(BASE))['sources'].copy()
    for a in arms:
        locks.update(run.n.read(run.n.arm_path(a))['sources']);locks.update(run.n.frozen(run.n.arm_path(a)))
    for p in [HERE/'dispatch.py',HERE/'dispatch_fit.py',HERE/'decision.py',HERE/'learn.py',out/(model+'.json')]:locks.update(run.n.frozen(p))
    run.n.write(run.n.arm_path(model),dict(module=str((HERE/'dispatch.py').relative_to(run.ROOT)),variant=model,sources=locks))
