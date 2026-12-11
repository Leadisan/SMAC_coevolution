"""Compare live dispatch decisions with the matched-trajectory model prediction."""
import sys
from pathlib import Path
from collections import Counter
from dispatch_fit import sample,deploy
from decision import BASE,HERE,read
from learn import location,episode,frames
def verify(stages,arm):
    plan=read(HERE/'models'/(arm+'.json'));summary=Counter();issues=[]
    for stage in stages:
        rows=sample(stage,plan['trees'])
        for r in rows:
            j=r['i']
            if not (HERE/'games'/stage/arm/f'{j:03d}'/'complete.json').is_file():continue
            selected=deploy(r,plan['trees'],plan['risk'],plan['threshold'])
            expected=location(stage,selected,j);deployed=location(stage,arm,j)
            x=frames(expected);y=frames(deployed)
            same=(len(x)==len(y) and all(all(l[k]==r[k] for k in ('before','actions','masks')) for l,r in zip(x,y)))
            out=episode(deployed)['outcome']==episode(expected)['outcome']
            summary['games']+=1;summary['exact_public_trace']+=int(same);summary['outcome_match']+=int(out)
            if not same:issues.append(dict(stage=stage,i=j,expected=selected,actual_outcome=episode(deployed)['outcome'],expected_outcome=episode(expected)['outcome']))
    report=dict(matched=dict(summary),different=issues)
    (HERE/'reports'/(arm+'_deploy_parity.json')).write_text(__import__('json').dumps(report,indent=2))
    print(report)
if __name__=='__main__':verify(sys.argv[1].split(','),sys.argv[2])
