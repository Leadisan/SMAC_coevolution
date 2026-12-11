"""Summarize matched episodes, reported in pairs and never in pooled combat ticks."""
from pathlib import Path
from collections import Counter
from math import comb
import json
import numpy as np
HERE=Path(__file__).resolve().parent
expected={'D1':{'priority':32,'rotate':32,'wait':32,'priority2':32,'rotate2':32},
          'D2':{'priority':32,'rotate':32,'priority2':32,'rotate2':32},
          'H':{'priority2':100,'rotate2':100},'F300':{'rotate2':300}}

def view(rows):
    winners=Counter((x['base'],x['candidate']) for x in rows)
    delta=np.array([int(r['candidate']=='win')-int(r['base']=='win') for r in rows])
    g=int((delta>0).sum());l=int((delta<0).sum())
    bootstrap=np.random.default_rng(20261120).integers(0,len(rows),size=(6000,len(rows)))
    ci=np.quantile(delta[bootstrap].mean(axis=1),[.025,.975])
    short=[]
    agg={};first=[]
    for r in rows:
        if 'metrics' not in r:
            short.append(0.); continue
        m=r['metrics']
        for side,arms in m.items():
            agg.setdefault(side,{k:Counter() for k in arms})
            for arm,v in arms.items():agg[side][arm].update(v)
        def diff(k):return m[k]['candidate']['short_damage']-m[k]['base']['short_damage']
        short.append(diff('enemy')-diff('ally'))
        first.append(r['short_loops'])
    sk=np.array(short)
    return dict(n=len(rows),changed=len(first),full_four_step=sum(d==32 for d in first),
                ref_wins=sum(r['base']=='win' for r in rows),candidate_wins=sum(r['candidate']=='win' for r in rows),
                gains=g,losses=l,delta_ci95=ci.tolist(),mean_net_exchange=float(sk.mean()),
                mean_net_exchange_ci95=np.quantile(sk[bootstrap].mean(axis=1),[.025,.975]).tolist(),
                mean_net_exchange_changed=round(sum(short)/len(first),2) if first else None,totals_in_changed=agg,
                exact_p=min(1.,2*sum(comb(g+l,i) for i in range(min(g,l)+1))/2**(g+l)),outcomes={str(k):v for k,v in winners.items()})

if __name__=='__main__':
    out={}
    for split,arms in expected.items():
        for arm,n in arms.items():
            p=HERE/'evidence'/split/arm
            rows=[json.loads(path.read_text()) for path in sorted(p.glob('*.json'))]
            assert len(rows)==n,(split,arm,len(rows))
            out[split+'/'+arm]=view(rows)
    (HERE/'report.json').write_text(json.dumps(out,indent=2)+'\n')
