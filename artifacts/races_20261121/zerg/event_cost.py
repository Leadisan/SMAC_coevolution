from analyze import *
from collections import Counter
g={}
for i in (1,5,9,17,20):
 rows={}
 for arm in ('forecast','screen_only'):
  p=HERE/'games/devB'/arm/f'{i:03d}';v=read(p/'result.json');ob=read(p/'observer.json');assert v['replay']==ob['replay']
  r={'outcome':v['outcome'],'hp_survived':sum(x[1] for x in v['terminal']),'enemy_hp':sum(x[1] for x in v['enemy_terminal']),'attack_fired':{},'deaths_of_banes_nearby_hp':{}}
  for k,s in ob['sides'].items():
   r['attack_fired'][k]=len(s['fires']);r['deaths_of_banes_nearby_hp'][k]=[[f,a,round(sum(max(0,v[1]-w) for v,w in zip(b,c)),1),sum(v[1]>0 and w==0 for v,w in zip(b,c))] for f,a,b,c in s['banes_lost']]
  rows[arm]=r
 g[str(i)]=rows
(HERE/'devB_bane_true_events.json').write_text(json.dumps(g,indent=2))
for i,b in g.items():
 print(i,[(r['outcome'],r['attack_fired'],r['deaths_of_banes_nearby_hp']['2']) for r in b.values()])
