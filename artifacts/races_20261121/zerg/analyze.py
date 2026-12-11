from pathlib import Path
import math,sys,json,gzip
from collections import Counter
from statistics import mean
from math import dist
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def get(split,a):return {int(p.parent.name):read(p) for p in (HERE/'games'/split/a).glob('*/result.json')}
def trace(split,a,i):return json.load(gzip.open(HERE/'games'/split/a/f'{i:03d}/trace.gz','rt'))
def init(rs):
 u=list(rs[0][1].values());return {'compact':max(dist(x[1],y[1]) for x in u for y in u)<6,'bane':sum(x[0]==9 for x in u),'hydra':sum(x[0]==107 for x in u)}
def run(s):
 arms=sorted((HERE/'games'/s).iterdir());stats={}
 for p in arms:
  g=get(s,p.name);rows=[]
  for i,v in g.items():rows.append((v,init(trace(s,p.name,i))))
  rg=lambda fun:[(v['outcome']=='win') for v,c in rows if fun(c)]
  fmt=lambda a:f'{sum(a)}/{len(a)}'
  print(p.name,fmt(rg(lambda c:True)),*[fmt(rg(f)) for f in [lambda c:c['compact'],lambda c:not c['compact'],lambda c:c['bane']>0,lambda c:not c['bane']]],flush=True)
if __name__=='__main__':run(sys.argv[1])
