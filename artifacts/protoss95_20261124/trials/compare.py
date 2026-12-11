"""Audit paired trajectories, including all losses, rescues, reversals, and unchanged arms."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def native(s,a,i):
    d=HERE/'games'/s/a/f'{i:03}';m=read(d/'complete.json');p=d/str(m['attempt'])
    with gzip.open(p/'trace.jsonl.gz','rt') as fh: tr=[json.loads(k) for k in fh]
    return read(p/'result.json')['episode'],tr,p
def ci(w,n):
    z=1.959963984540054;v=w/n
    c=(v+z*z/(2*n))/(1+z*z/n);h=z/(1+z*z/n)*math.sqrt(v*(1-v)/n+z*z/(4*n*n));return [c-h,c+h]
def audit(splits,base,candidate):
    rows=[]
    for s in splits:
        ends=len(read(HERE/'manifests'/f'{s}.json')['episodes'])
        for i in range(1,ends+1):
            ep,b,bp=native(s,base,i);ev,c,cp=native(s,candidate,i)
            assert all(ep[k]==ev[k] for k in ('initial_state_sha256','sc2_seed','scenario_sha256'))
            first=None
            for f,g in zip(b,c):
                assert all(f[k]==g[k] for k in ('step','before','allies','visible_enemies','masks'))
                if f['actions']!=g['actions']:
                    first=dict(step=f['step'],allies=f['allies'],foes=f['visible_enemies'],old=f['actions'],new=g['actions'],tactic=g.get('tactic'))
                    break
            if not first:assert len(b)==len(c) and ep['outcome']==ev['outcome']
            rows.append(dict(split=s,i=i,seed=ep['sc2_seed'],initial=ep['initial_state_sha256'],base=ep['outcome'],new=ev['outcome'],
                             base_replay=str((bp/'episode.SC2Replay').relative_to(HERE)),new_replay=str((cp/'episode.SC2Replay').relative_to(HERE)),
                             first=first))
    assert len({r['seed'] for r in rows})==len(rows)
    def result(rr):
        pairs=Counter((r['base'],r['new']) for r in rr);b=sum(v for (x,y),v in pairs.items() if x=='win');c=sum(v for (x,y),v in pairs.items() if y=='win')
        g=sum(v for (x,y),v in pairs.items() if y=='win' and x!='win');l=sum(v for (x,y),v in pairs.items() if y!='win' and x=='win')
        return dict(n=len(rr),basewins=b,newwins=c,gains=g,lost=l,changed=sum(r['first'] is not None for r in rr),
            changed_base_loss=sum(r['first'] is not None and r['base']=='loss' for r in rr),
            counts={x+'>'+y:v for (x,y),v in pairs.items()},new_wilson95=ci(c,len(rr)))
    return {'total':result(rows),'splits':{s:result([r for r in rows if r['split']==s]) for s in splits},'rows':rows}
if __name__=='__main__':
    import sys
    ss,base,cand=sys.argv[1:4];res=audit(ss.split(','),base,cand)
    dest=HERE/'reports';dest.mkdir(exist_ok=True);path=dest/(ss.split(',')[0]+'_'+cand+'.json')
    path.write_text(json.dumps(res,indent=2));print(json.dumps(res['total']),json.dumps(res['splits']))
