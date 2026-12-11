from summary import *
from smooth_features import Filter
import itertools
p=P/'offline/D1/mark';weights=json.load(open(P/'tracker_model.json'))['weights'];scores={}
for params in [(0,0),(.3,.70),(.5,.88),(.65,.96),(.85,.97)]:
 c=collections.Counter() if False else Counter()
 for f in sorted(p.glob('*.json')):
  model=Filter(weights,params);raw=json.load(open(f));trace=gettrace('D1','mark',int(f.stem))
  for r,meta in zip(trace,raw):
   fs=model.observe(r['allies'],r['enemies'])
   for e,v in fs.items():
    truth=meta['targets'].get(e)
    if len(v)>1 and truth in v:
     score=lambda a:sum(k*w for k,w in zip(v[a],[*weights,1]))
     c['ok']+=max(v,key=score)==truth;c['n']+=1
 scores[str(params)]=c['ok']/c['n']
params=max(scores,key=scores.get);import ast
out=dict(parameters=ast.literal_eval(params),training=scores)
(P/'filter_model.json').write_text(json.dumps(out,indent=2));print(out)
