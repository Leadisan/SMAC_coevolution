"""Subgroup audit using only observed pre-action geometry and native weapon resets."""
from collections import Counter,defaultdict
from assess import HERE,game,summary
from lane_credit import result
import json,math
radius={4:1.,74:.625,73:.5};weapon={4:7.,74:6.,73:.1}
out={}
for split in ('D','V','T'):
 rows=[];groups=defaultdict(Counter)
 for r in summary(split,'fan')['cases']:
    _,trajectory=game(split,'four_unit',r['i'],True);credit=result(split,'fan',r['i']);t=trajectory[credit['step']-1]
    for orig,new in zip(credit['original'],credit['revised']):
        a=orig['actor'];u=t['allies'][a];bound=u[4]<=8
        g=min(math.dist(u[1],v[1])-weapon[u[0]]-radius[u[0]]-radius[v[0]] for v in t['visible_enemies'].values())
        key=('ready' if bound else 'cooling')+('_outside_1.3' if g>1.3 else '_near_outside' if g>0 else '_inside')
        groups[key].update({'actors':1,'original_shots':orig['releases'],'fan_shots':new['releases'],'original_moved':int((orig['step_distance'] or 0)>.6),'fan_moved':int((new['step_distance'] or 0)>.6)})
        rows.append({'scene':r['i'],'step':credit['step'],'actor':a,'key':key,'geometry_gap':g,'cooldown':u[4],'baseline':orig,'fan':new})
 out[split]={'groups':groups,'actors':rows}
(HERE/'reports'/'first_shot_grounding.json').write_text(json.dumps(out,ensure_ascii=False,indent=1)+'\n')
