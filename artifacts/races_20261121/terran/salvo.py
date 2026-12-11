"""GLM r003: preserve a ready native shot just outside the command range and an active medical cover."""
from medic import TeamPolicy as Medic
from policy1 import dist,idx,attack
class TeamPolicy:
    def __init__(self):
        self.inner=Medic();self.stopped={};self.age=0
    def act(self,s,base):
        o,mode=self.inner.act(s,base);self.age+=1
        live={a:u for a,u in s['allies'].items() if u['alive'] and u['unit_type_id']!=54}
        f={e:u for e,u in s['visible_enemies'].items() if u['unit_type_id']!=54}
        for a,u in live.items():
            rc=s['relations'][a];cd=u['weapon_cooldown_loops'];i=idx(a)
            if not f or o[i]>=6 or cd>3:continue
            legal=[e for e in f if rc[e]['smac_attack_available']]
            annulus=[e for e in f if rc[e]['in_weapon_range'] and not rc[e]['smac_attack_available']]
            if not annulus or legal:continue
            teammate=any(dist(v['position'],u['position'])<=5 for b,v in live.items() if b!=a)
            if len(live)==1 or teammate or u['health_lost_since_previous_decision']==0:
                if self.age-self.stopped.get(a,-50)>1 or o[i]==1:
                    o[i]=1;self.stopped[a]=self.age;mode='armed_native_annulus'
        return o,mode
