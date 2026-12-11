from summary import rows,P
import json
for st in ['R1','R2','R3','R4']:
 print(st)
 arms=['champ','fire_trial','fire_once','glm_now','glm_later','solo_hold','pair_only','support_shot','safety_fire','safety_all','battery_focus','join_line','enroll_risk1','crossfire','coord_combo','role_trial','tempo','field_full']
 b=rows(st,'support_shot' if st in ['R3','R4'] else 'champ')
 for arm in arms:
  x=rows(st,arm);ids=sorted(set(b)&set(x));
  if not ids:continue
  win=lambda a:sum(a[i]['outcome']=='win' for i in ids)
  flips=[(i,b[i]['outcome'],x[i]['outcome']) for i in ids if (b[i]['outcome']=='win')!=(x[i]['outcome']=='win')];print(arm,len(x),win(b),win(x),len(ids),[(r[0],r[2]=='win') for r in flips][:10])
