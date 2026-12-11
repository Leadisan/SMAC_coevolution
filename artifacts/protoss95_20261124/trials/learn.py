"""Learn one deployable decision tree on complete development games only."""
from collections import Counter
from functools import lru_cache
import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import median
from decision import BASE,HERE,opening,first_change,take

def read(p):return json.loads(p.read_text())
def location(s,a,i):
    home=HERE/'games'/s/a/f'{i:03d}'; return home/str(read(home/'complete.json')['attempt'])
def frames(home):
    with gzip.open(home/'trace.jsonl.gz','rt') as f:return [json.loads(l) for l in f]
def episode(home):return read(home/'result.json')['episode']
def threshold(rank):
    return {'diameter':[6,12,18],'giants':[.5,1.5],'stalkers':[.5,1.5,2.5,3.5],
            'melee':[.5,1.5,2.5,3.5],'visible':[.5,1.5,3.5],'isolation':[3,5,8],'first_contact':[5,8,12],
            'actor_type':[10,73.5],'actor_hp':[.4,.65,.85],'actor_cd':[4,8,14],'health_balance':[-80,0,80],
            'actor_nearest':[2,4,6],'allies_near':[.5,1.5,2.5],'stage':[7,15,26,45],'living':[2.5,3.5,4.5],
            'changed':[1.5,2.5],'oldkind':[.5,1.5],'newkind':[.5,1.5],'target_hp':[0,35,90],
            'already_firing':[.5,1.5,2.5]}[rank]
def build(rows,method,challenger,depth,min_leaf):
    arms=[BASE,*rows[0]['d']] if method=='opening' else [BASE,challenger]
    column='opening' if method=='opening' else challenger
    sample=[r for r in rows if r[column] is not None]
    def solve(rset,d):
        options=[(sum(r['d'].get(a,0) for r in rset)-.42*math.sqrt(sum(r['d'].get(a,0)!=0 for r in rset)),a) for a in arms]
        score,a=max(options,key=lambda x:(x[0],x[1]==BASE,x[1]))
        node={'arm':a,'n':len(rset)}
        if not d or len(rset)<2*min_leaf:return score,node
        for k in sorted(rset[0][column]):
            for at in threshold(k):
                yes=[r for r in rset if r[column][k]<=at];no=[r for r in rset if r[column][k]>at]
                if min(len(yes),len(no))<min_leaf:continue
                l,lt=solve(yes,d-1);r,rt=solve(no,d-1)
                if l+r-1.1>score:
                    score=l+r-1.1;node=dict(branch=k,at=at,left=lt,right=rt,n=len(rset))
        return score,node
    if not sample:return dict(arm=BASE,n=0)
    return solve(sample,depth)[1]
def from_native(panels,arms):
    rows=[]
    for s in panels:
        for i in range(1,len(read(HERE/'manifests'/(s+'.json'))['episodes'])+1):
            p=location(s,BASE,i);b=frames(p);be=episode(p)
            row=dict(panel=s,scene=i,basewin=int(be['outcome']=='win'),outcome=be['outcome'],
                     opening=opening(b[0]['allies'],b[0]['visible_enemies']),d={})
            for a in arms:
                q=location(s,a,i);t=frames(q);te=episode(q)
                assert [be[k] for k in ('sc2_seed','scenario_sha256','initial_state_sha256')]==[te[k] for k in ('sc2_seed','scenario_sha256','initial_state_sha256')]
                f=None
                for before,other in zip(b,t):
                    assert before['before']==other['before'] and before['allies']==other['allies'] and before['visible_enemies']==other['visible_enemies'] and before['masks']==other['masks']
                    if before['actions']!=other['actions']:
                        f=first_change(before['allies'],before['visible_enemies'],before['actions'],other['actions'],before['step'])
                        break
                if f is None:assert len(b)==len(t) and be['outcome']==te['outcome']
                row[a]=f;row['d'][a]=int(te['outcome']=='win')-row['basewin']
            rows.append(row)
    return rows
def fit(rows,arms,name):
    candidates=[('opening',None,0),('opening',None,1),('opening',None,2)]+[('action',a,d) for a in arms for d in (1,2)]
    panels=sorted({r['panel'] for r in rows})
    def val(sub,tree,m,a):
        k='opening' if m=='opening' else a
        return sum(r['d'].get(take(tree,r[k]),0) if r[k] is not None else 0 for r in sub)
    rec=[]
    for m,a,d in candidates:
        scores=[]
        for s in panels:
            train=[r for r in rows if r['panel']!=s];valid=[r for r in rows if r['panel']==s]
            tree=build(train,m,a,d,8)
            scores.append(val(valid,tree,m,a))
        tree=build(rows,m,a,d,8)
        rec.append(dict(kind=m,challenger=a,depth=d,held_blocks=scores,training=val(rows,tree,m,a),tree=tree))
    # Selection is restricted to features and cross-validated training attitudes.
    best=max(rec,key=lambda x:(sum(x['held_blocks']),min(x['held_blocks']),x['training']-.8*x['depth'],-x['depth']))
    report=dict(wins={a:sum(r['basewin']+r['d'].get(a,0) for r in rows) for a in [BASE,*arms]},methods=rec,selected=best)
    out=HERE/'models';out.mkdir(exist_ok=True)
    for file,data in [(name+'.json',best),(name+'_fit.json',report),(name+'_rows.json',rows)]:
        path=out/file
        if path.exists():assert read(path)==data
        else:path.write_text(json.dumps(data,indent=2))
    return report
if __name__=='__main__':
    import sys
    panels,arms,name=sys.argv[1:4];panels=panels.split(',');arms=arms.split(',')
    assert all(s.startswith('train') for s in panels)
    rep=fit(from_native(panels,arms),arms,name);print(rep['wins']);print(rep['selected'])
    import run
    lock=run.n.read(run.n.arm_path(BASE))['sources'].copy()
    for a in arms:lock.update(run.n.read(run.n.arm_path(a))['sources']);lock.update(run.n.frozen(run.n.arm_path(a)))
    for path in (HERE/'decision.py',HERE/'learn.py',HERE/'models'/(name+'.json')):lock.update(run.n.frozen(path))
    src=HERE/'decision.py';run.n.write(run.n.arm_path(name),dict(module=str(src.relative_to(run.ROOT)),variant=name,sources=lock))
