"""Audit full pre-intervention traces and report allied-roster strata after a panel closes."""
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
import gzip
import json
import math
import sys
from audit_release import HERE
from verify_completed_panels import PANELS

def read(p):return json.loads(p.read_bytes())
def game(p):
    h=p/str(read(p/'completion.json')['attempt'])
    with gzip.open(h/'trace.jsonl.gz','rt') as f:rows=[json.loads(line) for line in f]
    return read(h/'result.json')['episode'],rows
def audit(arm):
    validated=read(HERE/'audited'/(arm+'.json'))
    left,right=(HERE/f for f in PANELS[arm]);groups=defaultdict(Counter);steps=[]
    for i in range(1,validated['n']+1):
        l,t=game(left/f'{i:03d}');r,u=game(right/f'{i:03d}')
        first=None
        for a,b in zip(t,u):
            assert all(a[k]==b[k] for k in ['before','allies','visible_enemies','masks'])
            if a['actions']!=b['actions']:
                first=a['step'];break
        if first is None:
            assert len(t)==len(u) and l['outcome']==r['outcome']
        else:steps.append(first)
        units=t[0]['allies'];cs=sum(v[0]==4 for v in units.values());st=sum(v[0]==74 for v in units.values())
        compact=max(math.dist(a[1],b[1]) for a,b in combinations(units.values(),2))<=6
        labels=['all','colossus' if cs else 'no_colossus','compact' if compact else 'dispersed',
                ('colossus_' if cs else ('many_stalkers_' if st>=3 else 'other_'))+('compact' if compact else 'dispersed')]
        for label in labels:
            c=groups[label];win1,win2=l['outcome']=='win',r['outcome']=='win';c['n']+=1
            c['before_wins']+=win1;c['after_wins']+=win2;c['gained']+=win2 and not win1
            c['lost']+=win1 and not win2;c['has_changed_action']+=first is not None
    ans={'panel':arm,'matched_prefix_verified':validated['n'],'median_first_changed_step':sorted(steps)[len(steps)//2] if steps else None,
         'groups':groups,'note':'Post-evaluation descriptions. Only the whole-panel outcomes are primary.'}
    (HERE/'audited'/(arm+'_prefix.json')).write_text(json.dumps(ans,indent=2)+'\n')
    return ans
if __name__=='__main__':
    for s in sys.argv[1:]:print(json.dumps(audit(s)))
