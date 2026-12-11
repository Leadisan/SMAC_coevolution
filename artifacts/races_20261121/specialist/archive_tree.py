"""Learn a deployment selector from historical paired opening outcomes."""
import gzip
import importlib.util
import json
import math
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OLD=ROOT/'artifacts/team_opt_20261119/eval'
sys.path.insert(0,str(HERE))
import giant
from available_skills import experimental_option

def features(units):
    center=[sum(u[1][i] for u in units)/len(units) for i in (0,1)]
    ds=sorted(math.dist(x[1],y[1]) for i,x in enumerate(units) for y in units[:i])
    isolate=max(min(math.dist(x[1],y[1]) for j,y in enumerate(units) if j!=i) for i,x in enumerate(units))
    return {'giants':sum(x[0]==4 for x in units),'stalkers':sum(x[0]==74 for x in units),
            'melee':sum(x[0]==73 for x in units),'diameter':ds[-1],'isolation':isolate,'spread':ds[len(ds)//2],
            'lateral':abs(center[1]-16),'edge':min([*center,32-center[0],32-center[1]])}

def read(p):return json.loads(p.read_text())
def load():
    rows=[]
    for split in ['D1','D2']:
        for i in range(1,65):
            row={};feat=None
            for home in sorted((OLD/'games'/split).glob(f'*/{i:03d}')):
                arm=home.parent.name;d=home/str(read(home/'completion.json')['attempt']);ep=read(d/'result.json')['episode']
                row[arm]=int(ep['outcome']=='win')
                if arm=='split_muster':
                    with gzip.open(d/'trace.jsonl.gz','rt') as f:feat=features(list(json.loads(next(f))['allies'].values()))
            rows.append((feat,row))
    return rows

def fit(data,depth):
    def leaf(rows):
        base=sum(r[1]['split_muster'] for r in rows)
        options=[]
        for a in rows[0][1]:
            gain=sum(r[1][a] for r in rows)-base
            flips=sum(r[1][a]!=r[1]['split_muster'] for r in rows)
            value=gain-(.8+.52*math.sqrt(flips)) if a!='split_muster' else 0
            options.append((value,a))
        return max(options)
    def solve(rows,d):
        best,tree=leaf(rows)
        if d==0:return best,tree
        for f,limits in {'giants':[.5,1.5],'stalkers':[.5,1.5,2.5,3.5],'melee':[.5,1.5,2.5,3.5],
                         'diameter':[6,14,20],'isolation':[4,8],'spread':[6,10],'lateral':[2,5]}.items():
            for t in limits:
                left=[r for r in rows if r[0][f]<=t];right=[r for r in rows if r[0][f]>t]
                if min(len(left),len(right))<10:continue
                lv,ln=solve(left,d-1);rv,rn=solve(right,d-1)
                if lv+rv-1.3>best+1.e-8 and ln!=rn:
                    best=lv+rv-1.3;tree=dict(f=f,t=t,lo=ln,hi=rn)
        return best,tree
    return solve(data,depth)[1]
def select(tree,f):
    while isinstance(tree,dict):tree=tree['lo' if f[tree['f']]<=tree['t'] else 'hi']
    return tree
class TeamPolicy:
    def __init__(self,variant):
        self.model=read(HERE/'trained_archive.json')['tree'];self.child=None
        self.four=experimental_option(4,'frozen_tree');self.telemetry={}
    def act(self,payload,base):
        if self.child is None:
            feat=features([(x['unit_type_id'],x['position']) for x in payload['state']['allies'].values() if x['alive']])
            self.arm=select(self.model,feat);lock=read(OLD/'arms'/f'{self.arm}.json')
            path=ROOT/lock['module'];spec=importlib.util.spec_from_file_location('archived_choice',path)
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            self.child=module.TeamPolicy(lock['variant'])
        pre=self.child.act(payload,base);out=self.four.act(payload,pre);self.telemetry={'choice':self.arm}
        return out

if __name__=='__main__':
    rows=load()
    folds=[]
    for start in [0,64]:
        train=rows[start:start+64];val=rows[64:] if start==0 else rows[:64]
        tree=fit(train,2);folds.append(dict(tree=tree,n=len(val),base=sum(r['split_muster'] for f,r in val),selected=sum(r[select(tree,f)] for f,r in val)))
    tree=fit(rows,2)
    result=dict(tree=tree,folds=folds,n=len(rows),before=sum(r['split_muster'] for f,r in rows),fitted=sum(r[select(tree,f)] for f,r in rows))
    (HERE/'trained_archive.json').write_text(json.dumps(result,indent=2));print(result)
    import experiment as run
    selected={select(tree,f) for f,r in rows};src=HERE/'archive_tree.py'
    sources=run.native.read(run.native.arm_path('four_unit'))['sources'].copy()
    for a in selected:sources.update(read(OLD/'arms'/f'{a}.json')['sources'])
    for f in [src,HERE/'giant.py',HERE/'trained_archive.json']:sources.update(run.native.frozen(f))
    run.native.write(run.native.arm_path('archive'),dict(module=str(src.relative_to(ROOT)),variant='archive',sources=sources))
