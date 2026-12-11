from analyze import *
from itertools import combinations
panels={
 'dev':('base','camp','hydra','ring','wing4','muster','darts','far','native'),
 'refine':('tree1','forecast','duelplan','forecast2','volley','triple_end','single4','aggro_short','value_attack','stall_glm'),
 'devB':('forecast','time4','time6','lure_early','lure_screen','edge_stop','edge_advance','fog_cover','branch_wide')}
out={}
for s,arms in panels.items():
 d={a:get(s,a) for a in arms};ids=sorted(set.intersection(*(set(v) for v in d.values())));wins={i:[a for a in arms if d[a][i]['outcome']=='win'] for i in ids}
 def details(i):
  tr=trace(s,arms[0],i);init_state=init(tr);x=tr[0];return dict(seed=d[arms[0]][i]['seed'],compact=init_state['compact'],hydra=init_state['hydra'],bane=init_state['bane'],initial_visible=len(x[2]),first_state=x[1],terminal=[(a,d[a][i]['outcome'],sum(w[1]>0 for w in d[a][i]['enemy_terminal'])) for a in arms])
 out[s]=dict(n=len(ids),arms=arms,individual={a:sum(a in v for v in wins.values()) for a in arms},oracle=sum(bool(v) for v in wins.values()),missed=[details(i) for i in ids if not wins[i]])
p=HERE/'dev_portfolio_capacity.json';p.write_text(json.dumps(out,indent=2))
for s,v in out.items():print(s,v['n'],v['individual'],v['oracle'],[(r['seed'],r['hydra'],r['bane'],r['compact']) for r in v['missed']])
