"""Apply joint target choices only when a team's next viable volley can remove a visible ground shooter."""
from champ import TeamPolicy as Champion
from policy1 import idx,dist,damage,attack
class TeamPolicy:
    def __init__(self):
        self.base=Champion();self.last={};self.inflight={};self.t=0;self.variant='finish'
    def act(self,s,base):
        act,mode=self.base.act(s,base);self.t+=1
        guns={a:u for a,u in s['allies'].items() if u['alive'] and u['unit_type_id']!=54}
        foes={e:u for e,u in s['visible_enemies'].items() if u['unit_type_id']!=54}
        med={e:u for e,u in s['visible_enemies'].items() if u['unit_type_id']==54}
        incoming={e:0 for e in foes}
        for a,(o,cd) in self.last.items():
            e='e'+str(o-6)
            if a not in guns or e not in foes or o<6 or guns[a]['unit_type_id']!=51:continue
            if guns[a]['weapon_cooldown_loops']>max(0,cd-8)+.5 and self.inflight.get(e,foes[e]['health'])<=foes[e]['health']+1:
                incoming[e]+=damage(guns[a],foes[e])
        ready={a:u for a,u in guns.items() if u['weapon_cooldown_loops']<=5}
        allowed={a:[e for e in foes if s['relations'][a][e]['smac_attack_available']] for a in ready}
        used=set()
        for e,u in sorted(foes.items(),key=lambda p:(p[1]['health'],p[0])):
            available=[a for a in ready if a not in used and e in allowed[a]]
            need=u['health']-.85*incoming[e]
            # A healer within actual working distance can repair before a delayed round arrives.
            if any(dist(v['position'],u['position'])<4.8 for v in med.values()):need+=2.5
            if need<=0:continue
            if sum(damage(ready[a],u) for a in available)<need:continue
            for a in sorted(available,key=lambda k:(len(allowed[k]),ready[k]['weapon_cooldown_loops'], -damage(ready[k],u))):
                if need<=0:break
                act[idx(a)]=attack(e);need-=damage(ready[a],u);used.add(a);mode='ready_kill'
        self.last={a:(act[idx(a)],u['weapon_cooldown_loops']) for a,u in guns.items()}
        self.inflight={e:v['health'] for e,v in foes.items()}
        return act,mode
