"""Learnable recovery windows for a damaged Protoss combat unit in a local SMAC game."""
from pathlib import Path
import math, sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'artifacts/races_20261121/specialist'))
from giant_cover_switch import TeamPolicy as Incumbent
from micro import Track, tools, hp, reach

def armed(s,a,e):
    rel=s['relations'][a][e];return rel['in_weapon_range'] and rel['smac_attack_available']
def unit_rate(u):
    return 1.48 if u['unit_type_id']==74 else 1.125
def square(p,q):return math.dist(p,q)
def aimed(u,q,friend):
    return math.dist(u['position'],q)-reach(u,friend)
def observed_damage(u):
    return u['health_lost_since_previous_decision']+u['shield_lost_since_previous_decision']

class TeamPolicy:
    def __init__(self,variant):
        self.base=Incumbent('giant_cover_switch');self.variant=variant;self.tracker=Track()
        self.actor=None;self.age=0;self.quiet=0;self.first_shield=0
        self.prev=None;self.windows=0;self.side=1;self.telemetry={}

    def act(self,payload,old):
        s=payload['state'];base=self.base.act(payload,old); self.tracker.update(s)
        own={a:u for a,u in s['allies'].items() if u['alive']}
        foes=s['visible_enemies']
        self.telemetry={'option':'recharge','events':{}}
        if self.actor not in own:self.actor=None
        if self.actor is not None:
            u=own[self.actor];self.age+=1
            self.quiet=self.quiet+1 if observed_damage(u)<.05 else 0
            expired=self.age>=40 or u['shield']>=self.first_shield+16 or (self.age>=10 and self.quiet<=1)
            if expired:self.actor=None
        if self.actor is None:
            candidates=[]
            for a,u in own.items():
                if u['unit_type_id']!=74 or u['shield']>.32*u['max_shield']:continue
                near=[v for v in foes.values() if aimed(v,u['position'],u)<3.7]
                if not near:continue
                speed=min(unit_rate(u)-unit_rate(v) for v in near)
                if self.variant=='flow_duel':
                    if len(own)!=1 or len(foes)!=1 or min(v['effective_health'] for v in near)<hp(u)+9 or speed<.20:continue
                elif self.variant=='flow_team':
                    if len(own)<2 or u['health']>u['max_health']*.85:continue
                    if not any(armed(s,k,e) for k in own if k!=a for e in foes):continue
                else:
                    if len(own)>3:continue
                    if not any(self.tracker.follow.get(e)==a for e in foes):continue
                if u['weapon_cooldown_loops']<=7 and any(armed(s,a,e) and hp(v)<=18 for e,v in foes.items()):continue
                if not self.directions(s,a,u,own,foes):continue
                candidates.append((u['shield']/u['max_shield'],u['health']/u['max_health'],a))
            if candidates and self.windows<4:
                _,_,self.actor=min(candidates);u=own[self.actor]
                self.age=self.quiet=0;self.first_shield=u['shield'];self.windows+=1
                p=u['position'];self.side=1 if p[1]<16 else -1
        if self.actor is None:return base
        a=self.actor;u=own[a];p=u['position'];i=int(a[1:])
        near=[e for e,v in foes.items() if aimed(v,p,u)<3.7]
        # A kill shot can end the exposure immediately.
        if u['weapon_cooldown_loops']<=6:
            finish=[e for e in foes if armed(s,a,e) and hp(foes[e])<=(12 if foes[e]['unit_type_id']==73 else 17)]
            if finish:
                base[i]=6+int(min(finish,key=lambda e:hp(foes[e]))[1:]);self.actor=None;return base
        if not near:
            if len(own)>1:
                friends=[v for b,v in own.items() if b!=a];q=min(friends,key=lambda v:square(p,v['position']))['position']
                if square(p,q)>6.5 and foes:
                    act,_=tools.move_toward(s,a,q,1)
                else:act=1
            else:act=1
        elif self.variant=='flow_duel' and u['weapon_cooldown_loops']<=6 and any(armed(s,a,e) for e in near) and min(aimed(foes[e],p,u) for e in near)>1.25:
            act=6+int(min((e for e in near if armed(s,a,e)),key=lambda e:hp(foes[e]))[1:])
        else:
            opts=self.directions(s,a,u,own,foes)
            if not opts:return base
            _,act=max(opts)
        self.telemetry={'option':'recharge','actor':a,'age':self.age,'quiet':self.quiet,'shield_gained':u['shield']-self.first_shield,'events':{a:[base[i],act]} if base[i]!=act else {}}
        base[i]=act;return base

    def directions(self,s,a,u,own,foes):
        if not foes:return []
        p=u['position'];friends=[v for k,v in own.items() if k!=a];threats=list(foes.values())
        def value(d):
            margins=sorted(aimed(v,d,u) for v in threats)
            risk=min(margins[0],5.) + sum(min(4,max(-3,x)) for x in margins[:3])*.28
            wall=min(d[0],32-d[0],d[1],32-d[1])
            crowd=sum(max(0,v['radius']+u['radius']+.3-square(v['position'],d)) for v in friends)
            follow=min((square(d,v['position']) for v in friends),default=0)
            target=min(threats,key=lambda v:aimed(v,p,u));ex,ey=target['position']
            # Keep turning in the same sense when clearing an edge or a group of units.
            dx,dy=p[0]-ex,p[1]-ey
            tang=self.side*((d[0]-p[0])*(-dy)+(d[1]-p[1])*dx)/max(1.,math.hypot(dx,dy))
            corridor=.25*tang+.48*min(wall,3)-1.0*max(0,1.6-wall)
            return risk+ corridor - .68*crowd -.10*max(0,follow-6.)
        return [(value(q),k) for k,q in tools.destinations(s,a)]
