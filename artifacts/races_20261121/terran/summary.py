from pathlib import Path
from collections import Counter
import gzip,json,math,sys
P=Path(__file__).resolve().parent
def rows(s,a): return {int(f.parent.name):json.load(open(f)) for f in (P/'games'/s/a).glob('*/result.json')}
def gettrace(s,a,i):
 return json.load(gzip.open(P/'games'/s/a/f'{i:03}'/'trace.json.gz','rt'))
def features(row):
    units=list(row['allies'].values());xy=[x[1] for x in units]
    diameter=max(math.dist(a,b) for a in xy for b in xy)
    return dict(spread=diameter>6,med=sum(x[0]==54 for x in units),marauders=sum(x[0]==51 for x in units),diameter=diameter)
if __name__=='__main__':
 s=sys.argv[1] if len(sys.argv)>1 else 'D1'
 for a in sorted((P/'games'/s).iterdir()):
  r=rows(s,a.name);c=Counter()
  for i,x in r.items():
   f=features(gettrace(s,a.name,i)[0]);c[f['spread'],x['outcome']=='win']+=1
  print(f'{a.name:17} {sum(c.values()):4} {c[False,True]+c[True,True]:4} compact {c[False,True]}/{c[False,True]+c[False,False]}, spread {c[True,True]}/{c[True,True]+c[True,False]}')
