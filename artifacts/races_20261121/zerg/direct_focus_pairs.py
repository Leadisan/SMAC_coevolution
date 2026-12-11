"""Extract strict same-prefix target-only alternatives, report by group size, do not attribute later policies to target alone."""
from analyze import *
from collections import defaultdict,Counter
import hashlib
D=defaultdict(dict)
for split in ('dev','refine','devB'):
  for path in (HERE/'games'/split).glob('*/*/result.json'):
    d=read(path);tr=json.load(gzip.open(path.parent/'trace.gz','rt'));history=b'0'
    for j,p in enumerate(tr):
      t,al,en,act,_=p;h=hashlib.blake2s(history+json.dumps([al,en],sort_keys=True).encode()).digest();history=hashlib.blake2s(h+bytes(act)).digest()
      targets=[x for x in act if x>=6]; 
      if len(targets)<2 or len(en)<2:continue
      spec=(split,d['seed'],h);rec=D[spec];rec.setdefault('data',(t,al,en));key=tuple(act);v=rec.setdefault('options',defaultdict(list))
      q=tr[min(t+4,len(tr)-1)];hp=sum(u[2] for u in q[1].values());v[key].append((d['outcome']=='win',hp,d['arm']))
summary=Counter();changes=Counter();examples=[];unique=set()
for (s,seed,h),r in D.items():
  v=r['options'];alts=list(v);t,al,en=r['data']
  for i,c in enumerate(alts):
    for b in alts[:i]:
      ix=[j for j in range(5) if c[j]!=b[j]]
      if len(ix)!=1 or c[ix[0]]<6 or b[ix[0]]<6:continue
      def concentrated(orders):return max(orders.count(x) for x in orders if x>=6)
      if concentrated(c)==concentrated(b):continue
      tight,split=(c,b) if concentrated(c)>concentrated(b) else (b,c)
      def eval(a):return mean(x[0] for x in v[a]),mean(x[1] for x in v[a])
      w1,h1=eval(tight);w0,h0=eval(split);sgn=1 if w1>w0 else -1 if w1<w0 else 0
      summary[len(al),sgn]+=1;unique.add(seed);changes[sgn]+=1
      if sgn and (len(examples)<20):examples.append(dict(seed=seed,t=t,survivors=len(al),more_concentrated=tight,more_split=split,later_win=[w1,w0],later_hp=[round(h1,1),round(h0,1)],variants=[[x[2] for x in v[k]][:3] for k in (tight,split)]))
out=dict(pairs=sum(changes.values()),distinct_scenarios=len(unique),more_concentrated_wins_strictly_more=changes[1],more_split_wins_strictly_more=changes[-1],equal=changes[0],strata={str(k):v for k,v in summary.items()},examples=examples)
(HERE/'dev_target_only_prefixes.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items() if k!='examples'})
