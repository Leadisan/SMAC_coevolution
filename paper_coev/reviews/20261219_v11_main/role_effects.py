"""Second-stage dev audit. No test data. Count the interaction at fixed learned weights within seed and opening."""
from second_round import rows,paired,read,W,Y
import sys
sys.path.insert(0,str(W.parent/'20261218_v10_main'))
from recheck import boot
import numpy as np
from collections import Counter,defaultdict
import json
def main():
    contributions=defaultdict(list)
    patterns=Counter()
    witness=None
    probe_totals=Counter()
    fullpanel={}
    matrix={}
    for d in sorted(Y.glob('seeds/*/decisions')):
        p=read(d/'full_plan2.json')
        q=read(d/'precommit_plan2.json')
        plan=p['history']['plan']
        previous=p['history']['previous']
        k=p['history']['skill']
        broad=rows(p['unit']['new']);old=rows(p['unit']['old'])
        assert all(plan[c] in (z,z+k) for c,z in previous.items())
        pick=[broad[i] if k in plan[x[3]] else x for i,x in enumerate(old)]
        probe_totals.update(paired(pick,old))
        def route(v):
            g={a:rows(t) for a,t in v['grid'].items()}
            for value in g.values():paired(value,g[''])
            return [g[v['history']['plan'][e[3]]][i] for i,e in enumerate(g[''])]
        a=route(p);b=route(q)
        paired(a,b)
        contributions['adap_minus_pre'].append([u[-1]-v[-1] for u,v in zip(a,b)])
        g={label:rows(t) for label,t in p['grid'].items()}
        start=g['']
        if witness is None:witness=start
        paired(start,witness)
        if k!='R':continue
        values=np.array([[g[key][i][-1] for key in ['', 'M','R','MR']] for i,e in enumerate(start) if e[3].startswith('wide')])
        assert values.shape==(92,4)
        u,m,r,both=values.T
        for x in values.tolist():patterns[''.join(map(str,x))]+=1
        for label,delta in [('R_no_M',r-u),('R_after_M',both-m),('interaction',(both-m)-(r-u))]:
            contributions[label].append(delta)
        matrix[d.parents[0].name]=values.sum(0).tolist()
    assert len(matrix)==7
    for name,rows_ in contributions.items():
        data=np.array(rows_)
        fullpanel[name]=dict(shape=list(data.shape),seed_nets=data.sum(1).tolist(),net=int(data.sum()),pp=round(float(data.mean()*100),3),
            ci95=boot(data),positive_entries=int((data>0).sum()),negative_entries=int((data<0).sum()))
    print(fullpanel,probe_totals,patterns,matrix,sep='\n')
    report=dict(development_only=True,matrices=matrix,order=['base','M','R','MR'],patterns=patterns,paired=fullpanel,
             full_confirm2_reconstructed=probe_totals)
    (W/'role_effects.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
