"""Audit the common development opening, never inspect any V13 test outputs."""
from pathlib import Path
from collections import Counter
from paper_coev.coev_v13.common import STARTS,DIR,read,run_dir,sha,digest
from paper_coev.coev_v13 import legacy
from paper_coev.coev_v13.evidence import pairs
from paper_coev.coev_v13.study import base_model,job_for,EXP
from paper_coev.coev_v13.contracts import Route,overlay
from paper_coev.coev_v13.viability import _state
import json
import numpy as np
OUT=Path(__file__).resolve().parent
def run():
    count=Counter()
    detail={}
    records=[]
    for s in STARTS:
        path=run_dir(s)/'decisions'
        initial=read(path/'initial.json')
        sources=initial['sources']
        lib,plan=legacy.initial(s)
        data={}
        for n,(modules,program) in [('base',({},[])),('incumbent',(lib,plan))]:
            job=job_for(s,base_model(s),modules,program,'dev',EXP)
            assert job['tag']==sources[n]
            d=DIR/'jobs'/job['tag']
            assert job==read(d/'job.json')
            assert read(d/'ok.json')==dict(code=0,job=digest(job),sha=sha(d/'result.json'))
            data[n]=read(d/'result.json')
        v=pairs(data['incumbent'],data['base'])['groups']['all']
        assert v==initial['diagnosis']['paired_effect']['groups']['all'] and v['n']==192
        count.update(v)
        detail[str(s)]=dict(v)
        f=DIR/'calls'/f'demand_s{s}_forecast_2'/'accepted.json'
        if f.exists():
            a=read(f)
            assert a['effort']=='high' and a['model_requested']=='gpt-6.3-astra'
            rules=a['answer']
            detail[str(s)]['tasks']={k:{'name':q['name'],'targets':[r['target'] for r in q['rules']],
                        'predicates':sorted({t['x'] for r in q['rules'] for t in r['when']+r['until']})}
                        for k,q in rules.items()}
        if s==6500 and f.exists():
            for i in (57,138):
                ep=data['incumbent']['episodes'][i]
                other=data['base']['episodes'][i]
                trace=ep['planner_telemetry']['trace']
                snap=trace[16]
                replay={}
                for name,q in rules.items():
                    route=Route(overlay(plan,'2',q),{**lib,'2':dict(task=q)},_state(trace[0],False))
                    active={}
                    for t,fr in enumerate(trace[:-1]):
                        groups=route.assign(_state(fr,False))
                        route.last=np.asarray(fr['commands'])
                        if '2' in groups:active[t]=np.flatnonzero(groups['2']).tolist()
                    replay[name]=dict(first=min(active,default=None),members_at_16=active.get(16,[]))
                records.append(dict(index=i,seed=ep['seed'],won=ep['won'],base_won=other['won'],roster=ep['planner_telemetry']['roster'],
                    hp=snap['hp'],commands=snap['commands'],common_mask=int(np.bitwise_and.reduce(snap['legal'])),unchanged_history_probe=replay))
    out=dict(common=count,by_seed=detail,case_study=records)
    (OUT/'opening.json').write_text(json.dumps(out,indent=2)+'\n')
    print(count,records)
if __name__=='__main__':run()
