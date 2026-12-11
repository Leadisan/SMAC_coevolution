from analyze import *
from scenario_effect import audit
import hashlib
specs=[
 ('devB','forecast',['time4','time6','lure_early','lure_screen','edge_stop','edge_advance','fog_cover','fog_wait','branch_wide'],range(24)),
 ('devC','screen_snipe',['crossplan_wing','crossplan_native'],range(24)),
 ('devC','screen_snipe',['multi2','multi3'],range(24,48)),
 ('devC','screen_snipe',['rescue_push','rescue_meet','rescue_early','guardfire_ready','guardfire_predict'],range(48,80)),
 ('devD','screen_snipe',['crossplan_wing','group_transfer'],range(40)),
 ('devD','screen_snipe',['isolate_cover','isolate_advance'],range(40,118)),
 ('devC','screen_snipe',['localnet_2'],range(48)),
 ('devB','screen_snipe',['focus_joint','focus_short'],range(88,112))]
out=[]
for s,base,alt,ids in specs:
 for k in alt:
  st,c=audit(s,base,k,ids);out.append(dict(split=s,reference=base,candidate=k,range=[ids.start,ids.stop],results=st,real_differing_games=c))
(HERE/'specialist_development.json').write_text(json.dumps(out,indent=2))
for r in out:
 v=r['results'].get('all')
 if v:print(r['split'],r['candidate'],v['n'],v['before'] if 'before' in v else v['old'],v['new'],v['gain'],v['loss'],r['real_differing_games'])
