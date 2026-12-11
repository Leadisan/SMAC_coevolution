"""Locate the first native ally disappearance in each fixed development game; each opening weighs once."""
import json,math,gzip
from collections import Counter,defaultdict
from statistics import mean
from world_features import HERE
RANGE={105:1.0,107:5.85,9:1.1}
def analyze():
    rows=[]
    for split in ('D','V'):
        for path in sorted((HERE/'games'/split/'forecast').glob('*/result.json')):
            r=json.loads(path.read_bytes());states=json.load(gzip.open(path.parent/'trace.gz','rt'));events=[]
            for row,nxt in zip(states,states[1:]):
                t,aa,ee=row[:3];dead=sorted(set(aa)-set(nxt[1]))
                if not dead:continue
                for a in dead:
                    u=aa[a]
                    threats={e for e,v in ee.items() if math.dist(v[1],u[1])<=RANGE[v[0]]}
                    partners=[b for b,w in aa.items() if b not in dead and any(math.dist(w[1],ee[k][1])<=RANGE[w[0]] for k in threats)]
                    events.append(dict(unit=a,unit_type=u[0],step=t,visible_threats=sorted(threats),remaining_supporters=partners))
                break
            rows.append(dict(seed=r['seed'],split=split,outcome=r['outcome'],fall=events))
    groups={}
    for group in ('win','loss','draw'):
        g=[r for r in rows if r['outcome']==group];first=[v['fall'] for v in g if v['fall']]
        groups[group]=dict(n=len(g),recorded_first_death=len(first),mean_same_threat_support_when_seen=mean(mean(len(e['remaining_supporters']) for e in ev if e['visible_threats']) for ev in first if any(e['visible_threats'] for e in ev)),
            openings_with_visible_nearby_threats=sum(any(e['visible_threats'] for e in ev) for ev in first))
    (HERE/'first_casualty_development.json').write_text(json.dumps(dict(n=len(rows),groups=groups,openings=rows),indent=2)+'\n')
    print(groups)
if __name__=='__main__':analyze()
