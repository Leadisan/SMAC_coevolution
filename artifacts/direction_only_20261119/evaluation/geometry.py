"""Native developer-only comparator with a pre-specified forward teammate-clearance rule."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import engine
import judge
from layout import HERE,LEARN,ROOT,checkpoint,game_path,read,run,scene_manifest,sha,source_hashes,write,now

ARM='clearance_172'
RULE=LEARN/'direction_contact_runtime.py'
LOCK=HERE/'geometry_lock.json'

def freeze():
    src=read(HERE/'baseline_lock.json')['source'].copy()
    src.update(source_hashes([Path(__file__),HERE/'judge.py',RULE,*(LEARN/n for n in ['contact_features.py','features.py','direction_runtime.py','direction_score.py'])]))
    write(LOCK,dict(utc=now(),scope='development only, pre-declared geometry comparator',source=src,rule=sha(RULE),manifest=sha(scene_manifest('development'))))

def boot():
    def guard(r,split,arm):
        assert (int(r),split,arm)==(2,'development',ARM)
        j=read(LOCK); assert all(sha(ROOT/k)==v for k,v in j['source'].items()) and j['rule']==sha(RULE) and j['manifest']==sha(scene_manifest(split))
        return LOCK
    engine.guard=guard;engine.checkpoint=lambda r,a:RULE;engine.__file__=str(Path(__file__).resolve())
    sys.path.insert(0,str(LEARN));from direction_contact_runtime import RoutePolicy,RouteMatch
    sys.modules['direction_runtime']=SimpleNamespace(RoutePolicy=type('PublicGeometryRule',(),{'load':staticmethod(lambda _:RoutePolicy.clearance())}),RouteMatch=RouteMatch)

def report():
    raw={k:{} for k in ('strong','parent',ARM)}; div={}
    judge.checkpoint=lambda r,a:RULE if a==ARM else checkpoint(r,a)
    from layout import lock_path
    judge.lock_path=lambda r,a:LOCK if a==ARM else lock_path(r,a)
    for i,ep in enumerate(read(scene_manifest('development'))['episodes'],1):
        for a in raw:
            rows,c,state=judge.per_game(2,'development',a,i,ep);raw[a][i]=c
            if a=='strong':base=rows;initial=state
            elif a==ARM:
                assert state==initial
                diff=judge.first_divergence(base,rows,True)
                if diff:div[i]=diff
    totals=judge.total(raw[ARM].values()); groups={'strong':['strong'],'parent':['parent'],'revised':[ARM]}; pairs,_=judge.compare(raw,groups,.025)
    summary=dict(scope='Same 64 developer scenes, diagnostic rule only; strong remains the frozen primary comparator.',source_sha=sha(LOCK),counts=totals,versus_strong=pairs['revised_minus_strong'],first_divergences=div,records=raw[ARM]);write(HERE/'geometry_results.json',summary)
    print('geometry',totals['joint'],totals['opps'],totals['wins'],len(div),summary['versus_strong']['joint'])

if __name__=='__main__':
    op,*args=sys.argv[1:]
    if op=='freeze':freeze()
    elif op=='report':report()
    else:
        boot()
        if op=='one':engine.one(*args)
        elif op=='batch':engine.batch('2','development',ARM,args[0])
        else:raise ValueError(op)
