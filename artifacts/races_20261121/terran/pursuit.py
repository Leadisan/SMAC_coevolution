"""Commit each visible SC2 opponent to its inferred first target until a public casualty."""
import math
from policy1 import TeamPolicy as Base,dist,idx,towards,endpoints,center,attack,damage

class TeamPolicy(Base):
    def __init__(self):
        super().__init__();self.mode='dodge';self.style='circle';self.marks={};self.pos0={};self.clock=0;self.direction=1
    def act(self,s,old):
        actions,_=super().act(s,old)
        own={a:u for a,u in s['allies'].items() if u['alive']}
        gun={a:u for a,u in own.items() if u['unit_type_id']!=54}
        foes={e:u for e,u in s['visible_enemies'].items() if u['unit_type_id']!=54}
        if not gun:return actions,'dead'
        if not self.pos0:self.pos0={a:u['position'] for a,u in own.items()}
        xy=center(list(own.values()));spread=self.diameter>6
        rx=(2 if xy[0]<16 else 30);ry=sum(u['position'][1] for u in own.values())/len(own)
        if not spread and self.style!='all':return actions,'compact_fire'
        for e,u in foes.items():
            if self.marks.get(e) not in own:
                allies=[a for a in own if not(u['unit_type_id']==51 and own[a]['unit_type_id']==54)] or list(own)
                self.marks[e]=min(allies,key=lambda a:dist(u['position'],own[a]['position'] if self.t>10 else self.pos0[a]))
        reach={a:[e for e in foes if s['relations'][a][e]['smac_attack_available']] for a in gun}
        marks={a:[e for e in foes if self.marks[e]==a] for a in gun}
        for a,u in gun.items():
            origin=u['position']; th=[e for e in marks[a] if dist(foes[e]['position'],origin)<12]
            if not th and u['health_lost_since_previous_decision']>0:
                th=[e for e in foes if s['relations'][a][e]['in_enemy_weapon_range']]
            can_fire=reach[a]
            # Other soldiers can provide damage now or when this marked player
            # brings the chasing unit to a nearby group.
            protected=[b for b in gun if b!=a and len(marks[b])<len(marks[a])]
            if not protected:protected=[b for b in gun if b!=a]
            if self.style=='marked' and len(marks[a])<2 and not u['health_lost_since_previous_decision']:th=[]
            if self.style=='cool' and u['weapon_cooldown_loops']<=8:th=[]
            if len(gun)<=1 and u['weapon_cooldown_loops']<=8:th=[]
            if not th:
                if can_fire:
                    def target(e):
                        v=foes[e]
                        budget=sum(damage(gun[b],v) for b in gun if e in reach[b])
                        return v['health']/max(1,budget)+.04*dist(origin,v['position'])
                    actions[idx(a)]=attack(min(can_fire,key=target))
                elif foes:
                    # A target within native weapon range but outside the
                    # public SMAC mask is approached to acquire an explicit shot.
                    def want(e):
                        target=self.marks[e]
                        co=len([b for b in gun if e in reach[b]])
                        return dist(origin,foes[e]['position'])-.7*co-(target!=a)*1.5
                    chosen=min(foes,key=want)
                    actions[idx(a)]=towards(s,a,foes[chosen]['position'])
                else:actions[idx(a)]=towards(s,a,[rx,ry]) if self.t<15 else towards(s,a,xy)
                continue
            lethal=[e for e in can_fire if foes[e]['health']<=damage(u,foes[e])]
            if lethal and u['weapon_cooldown_loops']<=4:
                actions[idx(a)]=attack(min(lethal,key=lambda e:foes[e]['health']));continue
            support=[gun[b]['position'] for b in protected]
            minx,miny=2,2
            def score(p):
                margins=sorted(dist(p,foes[e]['position'])-(5 if foes[e]['unit_type_id']==48 else 6)-.8 for e in th)
                gap=margins[0]
                if self.style=='cool':safe=min(3,max(-3,gap))
                else:safe=min(2.,gap)+.12*min(4,gap)
                if support:
                    friend=min(dist(p,q) for q in support)
                    cohesion=-.58*max(0,friend-2)
                else:cohesion=0
                wall=min(p[0],32-p[0],p[1],32-p[1])
                return safe+cohesion-.9*max(0,2.6-wall)
            opts=[(score(p),k) for k,p in endpoints(s,a)]
            if opts and max(opts)[0]>score(origin)+.05:
                actions[idx(a)]=max(opts)[1]
            elif can_fire:actions[idx(a)]=attack(min(can_fire,key=lambda e:foes[e]['health']))
        return actions,'tracked_'+self.style
