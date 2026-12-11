"""Concentrate the Terran squad on a locally accessible visible target."""
import math
from policy1 import TeamPolicy as Base,dist,idx,towards,attack,damage,center,endpoints
class TeamPolicy(Base):
    def __init__(self):
        super().__init__();self.mode='dodge';self.primary=None;self.anchor0=None;self.leg='sector';self.duration=0
    def act(self,s,base):
        out,_=super().act(s,base)
        live={a:u for a,u in s['allies'].items() if u['alive']};guns={a:u for a,u in live.items() if u['unit_type_id']!=54};foes={e:u for e,u in s['visible_enemies'].items() if u['unit_type_id']!=54}
        if not guns:return out,'none'
        if self.diameter<=6:
            for a,u in guns.items():
                reach=[e for e in foes if s['relations'][a][e]['smac_attack_available']]
                if not reach:out[idx(a)]=1
            return out,'central_defense'
        reach={a:[e for e in foes if s['relations'][a][e]['smac_attack_available']] for a in guns}
        if self.anchor0 is None:
            anchor=min(guns,key=lambda a:sum(min(13,dist(guns[a]['position'],u['position'])) for u in guns.values()))
            self.anchor0=guns[anchor]['position']
        if self.primary not in foes or self.duration>=8:
            if foes:
                def value(e):
                    v=foes[e];radi=5 if v['unit_type_id']==48 else 6
                    allied=sorted((max(0,dist(u['position'],v['position'])-(5 if u['unit_type_id']==48 else 6)),a) for a,u in guns.items())
                    pressure=sum(max(0,1-dist(v['position'],z['position'])/10) for k,z in foes.items() if k!=e)
                    return sum(v for v,k in allied[:min(3,len(guns))])+.55*allied[-1][0]+1.9*pressure+.028*v['health']-1.1*(self.primary==e)
                self.primary=min(foes,key=value);self.duration=0
            else:self.primary=None
        if self.primary:self.duration+=1
        for a,u in guns.items():
            p=u['position'];nearby=[b for b in guns if b!=a and dist(p,guns[b]['position'])<6.5]
            if not self.primary:
                out[idx(a)]=towards(s,a,self.anchor0) if self.t<26 and dist(p,self.anchor0)>2 else (1 if self.t<20 else out[idx(a)])
                continue
            target=foes[self.primary];shots=reach[a];hit=u['health_lost_since_previous_decision']>0
            budget={e:sum(damage(guns[b],foes[e]) for b in guns if e in reach[b]) for e in shots}
            if self.primary in shots:out[idx(a)]=attack(self.primary)
            elif shots and (self.leg=='sector' or min(foes[e]['health']/max(1,budget[e]) for e in shots)<=2):
                e=min(shots,key=lambda e:foes[e]['health']/max(1,budget[e]));out[idx(a)]=attack(e)
            else:
                rel=s['relations'][a][self.primary]
                out[idx(a)]=1 if rel['in_weapon_range'] and u['weapon_cooldown_loops']<=3 else towards(s,a,target['position'])
            if (self.leg=='sweep' and not nearby and (hit or shots) and len(guns)>=3):
                # Bring a pursued isolated unit toward teammates already fighting the fixed enemy.
                cohort=[v for b,v in guns.items() if self.primary in reach[b] and b!=a] or [v for b,v in guns.items() if b!=a]
                point=center(cohort)
                if dist(p,point)>4.5:out[idx(a)]=towards(s,a,point)
        return out,self.leg
