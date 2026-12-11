from analyze import *
from collections import defaultdict
def sectors(en):
 groups=[]
 for a,v in en.items():
  linked=[i for i,g in enumerate(groups) if any(dist(v[1],en[b][1])<5.5 for b in g)]
  if linked:
   new=set.union({a},*(groups[i] for i in linked));groups=[g for i,g in enumerate(groups) if i not in linked]+[new]
  else:groups.append({a})
 return groups
events=[]
for split,arm in [('dev','hydra'),('refine','forecast'),('devB','screen_snipe'),('devC','screen_snipe'),('devD','screen_snipe')]:
 for i,g in get(split,arm).items():
  tr=trace(split,arm,i)
  if not init(tr)['compact']:continue
  for t,al,en,act,log in tr[:17]:
   groups=sectors(en)
   if len(groups)<2 or len(al)<3:continue
   assigned=[]
   for group in groups:assigned.append(sum(k>=6 and 'e'+str(k-6) in group for k in act))
   if sum(x>0 for x in assigned)<2:continue
   foes=[list(sorted(gr)) for gr in groups]
   events.append(dict(split=split,arm=arm,seed=g['seed'],t=t,foe_sides=foes,units_engaging_each=assigned,win=g['outcome']=='win'));break
out=dict(events=len(events),wins=sum(x['win'] for x in events),loss_or_draw=sum(not x['win'] for x in events),examples=events)
(HERE/'dev_two_flanks.json').write_text(json.dumps(out,indent=2));print(out['events'],out['wins'],out['loss_or_draw'],[x for x in events if not x['win']][:3])
