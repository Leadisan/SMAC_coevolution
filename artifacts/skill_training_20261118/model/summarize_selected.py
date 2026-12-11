"""After deployment freeze, compare selected behaviors to rule on the exact scheduled games."""
from pathlib import Path
import json,hashlib,collections
base=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def index(split,arm,num):
 d=base.parent/'eval/games'/split/arm/f'scene-{num:03d}'
 end=read(d/'completed.json');r=d/f"attempt-{end['attempt']}"/'result.json';assert sha(r)==end['result_sha256']
 return read(r)
sel=read(base/'deploy/frozen.json')
stats={}
for split,size in [('development',8),('fresh',12)]:
 ref=[index(split,'rule',j+1) for j in range(size)]
 w=lambda x:int(x['episode']['outcome']=='win')
 entry={'rule_wins':sum(map(w,ref)), 'scene_count':size}
 for lib in ('guided','control'):
  choice=sel[lib]
  results=[]
  for seed in (171,172,173):
   run=ref if choice=='rule' else [index(split,f'{choice}_{lib}_{seed}',j+1) for j in range(size)]
   assert all((x['sc2_seed'],x['initial_state_sha256'])==(y['sc2_seed'],y['initial_state_sha256']) for x,y in zip(ref,run))
   delta=[w(y)-w(x) for x,y in zip(ref,run)]
   results.append(dict(seed=seed,wins=sum(map(w,run)),gained=delta.count(1),lost=delta.count(-1)))
  entry[lib]={'choice':choice,'by_seed':results}
 stats[split]=entry
out=base/'deploy/deployed_comparison.json';out.write_text(json.dumps(stats,indent=2));print(json.dumps(stats))
