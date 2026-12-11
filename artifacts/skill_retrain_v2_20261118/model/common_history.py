"""Offline common observation/history diagnostic; no independent performance estimate."""
from pathlib import Path
import json,sys
from collections import Counter
import numpy as np
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p.parent/'learning'))
from policy import Policy
def read(p):return json.loads(p.read_text())
out={}
for seed in (171,172,173):
 a=p.parent/'learning/control'/f'seed-{seed}';b=p.parent/'learning/revised'/f'seed-{seed}'
 ra=[json.loads(x) for x in (a/'batches/b1.jsonl').read_text().splitlines()]
 rb=[json.loads(x) for x in (b/'batches/b1.jsonl').read_text().splitlines()];assert ra==rb
 policies=[Policy.load(path) for path in (a/'checkpoints/v8.json',a/'policy.json',b/'policy.json')]
 c=Counter();pbound=np.zeros(3)
 for e in ra:
  if e['new_segment']:
   for pol in policies:pol.reset()
  ys=[pol.act(np.array(e['obs'],np.float32),np.array(e['mask'],bool),None,True)[0] for pol in policies]
  if e['return_eligible']:
   c['n']+=1
   for i,(pol,y) in enumerate(zip(policies,ys)):
    c[f'bound_{i}']+=y==e['bound_action']
    c[f'stop_{i}']+=y==1
    h=pol.hidden;w=pol.w;z=np.where(e['mask'],w['head.weight']@h+w['head.bias'],-1e9);z=np.exp(z-z.max());pbound[i]+=z[e['bound_action']]/z.sum()
 out[seed]={'counts':c,'mean_probability_bound_parent_control_revised':(pbound/max(c['n'],1)).tolist()}
dest=p/'common_history.json';dest.write_text(json.dumps(out,indent=2));print(out)
