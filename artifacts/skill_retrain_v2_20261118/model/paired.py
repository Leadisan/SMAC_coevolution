from pathlib import Path
import json
from itertools import product
base=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def status(split,arm,i):
 d=base.parent/'eval/games'/split/arm/f'scene-{i:03d}';mark=read(d/'completed.json'); r=read(d/f"attempt-{mark['attempt']}"/'result.json');return r['initial_state_sha256'],r['episode']['outcome']=='win'
def pair(split,A,B):
 n={'development':8,'fresh':16}[split]
 out=[]
 for seed in [171,172,173]:
  arm=lambda v:'rule' if v=='rule' else f'{v[0]}_{v[1]}_{seed}'
  d=[(status(split,arm(A),i),status(split,arm(B),i)) for i in range(1,n+1)]
  assert all(a==b for (a,v),(b,w) in d)
  out.append({'seed':seed,'A_wins':sum(v for (_,v),_ in d),'B_wins':sum(w for _,(_,w) in d),'gained':sum(v and not w for (_,v),(_,w) in d),'lost':sum(w and not v for (_,v),(_,w) in d)})
 return out
sel=read(base/'deploy/frozen.json')
assert sel['status']=='frozen'
out={}
for split in ('development','fresh'):
 q={};out[split]=q
 for gate in ['injured','old']:
  for a,b in [('revised','control'),('revised','parent'),('control','parent')]:
   q[f'{gate}: {a}-{b}']=pair(split,(gate,a),(gate,b))
 plans={lib:('rule' if sel[lib]=='rule' else (sel[lib],lib)) for lib in ('parent','control','revised')}
 for a,b in [('revised','control'),('revised','parent')]:
  q[f'selected: {a}-{b}']=pair(split,plans[a],plans[b])
 for a in plans:q[f'selected: {a}-no_override']=pair(split,plans[a],'rule')
(base/'paired_summaries.json').write_text(json.dumps(out,indent=2));print(out['fresh']['injured: revised-control'])
