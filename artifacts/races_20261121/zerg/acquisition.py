from analyze import *
from statistics import median
from collections import defaultdict
groups=defaultdict(list);cases={}
for f in (HERE/'games/dev').glob('*/*/observer.json'):
 o=read(f);tr=json.load(gzip.open(f.parent/'trace.gz','rt'));g=read(f.parent/'result.json')
 for j in range(1,len(tr)-1):
  t,al,en,act,_=tr[j];n=tr[j+1][1]
  if not en:continue
  for a,v in al.items():
   k=v[0];i=int(a[1:]);p=v[1]
   if act[i]!=1 or tr[j-1][3][i]!=1 or a not in n or v[3]>8:continue
   near=min(en,key=lambda e:dist(en[e][1],p));q=en[near][1];d=dist(p,q)
   if d>12:continue
   step=dist(p,n[a][1]);adv=d-dist(q,n[a][1]);shot=any(2+t*8<fc<=10+t*8 and unit==a for fc,unit,e in o['sides']['1']['fires'])
   r=5.9 if k==107 else 1.05;slot=('<r' if d<r else 'r..r+1' if d<r+1 else 'r+1..3' if d<r+3 else '>r+3')
   key=k,slot;groups[key].append((adv,shot,step));case=[g['seed'],g['arm'],j,a,near,round(d,1),round(step,2),round(adv,2),shot]
   if adv>.45 and d>r+.4:cases.setdefault(key,[]);cases[key]=[*(cases[key][:2]),case] if len(cases[key])<3 else cases[key]
for k,vals in sorted(groups.items()):
 print(k,len(vals),round(median(x[0] for x in vals),2),round(sum(x[0]>.45 for x in vals)/len(vals),2),sum(x[1] for x in vals),cases.get(k,[])[:1])
