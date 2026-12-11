"""Use a single common retreat lane while the unmarked rifles retain their volleys."""
import math
from policy1 import TeamPolicy as Basic,dist,idx,attack,towards,endpoints,center,damage
class TeamPolicy(Basic):
    def __init__(self):
        super().__init__();self.mode='dodge';self.plan='lanes';self.targeted={};self.east=None;self.route={}
    def act(self,s,base):
        out,_=super().act(s,base)
        live={a:u for a,u in s['allies'].items() if u['alive']};gun={a:u for a,u in live.items() if u['unit_type_id']!=54}
        f={e:u for e,u in s['visible_enemies'].items() if u['unit_type_id']!=54}
        if self.diameter<=6 or not gun:return out,'compact'
        if self.east is None:self.east=1 if center(list(gun.values()))[0]>16 else -1
        for e,u in f.items():
            if self.targeted.get(e) not in live:
                eligible=[a for a in live if not (u['unit_type_id']==51 and live[a]['unit_type_id']==54)]
                if eligible:self.targeted[e]=min(eligible,key=lambda a:dist(live[a]['position'],u['position']))
        reach={a:[e for e in f if s['relations'][a][e]['smac_attack_available']] for a in gun}
        mark={a:[e for e in f if self.targeted.get(e)==a and dist(u['position'],f[e]['position'])<10] for a,u in live.items()}
        available=max((len([b for b in gun if e in reach[b]]) for e in f),default=0)
        for a,u in gun.items():
            x,y=u['position'];others=[b for b in gun if b!=a]
            if not others:continue
            if reach[a]:
                target=min(reach[a],key=lambda e:f[e]['health']/sum(damage(gun[b],f[e]) for b in gun if e in reach[b]))
                out[idx(a)]=attack(target)
            else:
                if f:
                    target=min(f,key=lambda e:(s['relations'][a][e]['distance']-.7*sum(e in l for l in reach.values()),e))
                    out[idx(a)]=1 if s['relations'][a][target]['in_weapon_range'] else towards(s,a,f[target]['position'])
                else:
                    anchor=center([gun[b] for b in others]);out[idx(a)]=towards(s,a,anchor) if dist(u['position'],anchor)>3 else 1
            if u['health_lost_since_previous_decision']>0:self.route[a]=self.t
            pursuing=len(mark[a])
            if not pursuing and self.t-self.route.get(a,-100)>4:continue
            danger=max((s['relations'][a][e]['in_enemy_weapon_range'] for e in f),default=False)
            cooldown=u['weapon_cooldown_loops']>8
            if self.plan=='delay' and not cooldown and not (pursuing>=2 and u['health']/u['max_health']<.8):continue
            if self.plan=='lanes' and pursuing<2 and (not danger or not cooldown):continue
            if reach[a] and u['weapon_cooldown_loops']<=3 and any(f[e]['health']<=damage(u,f[e]) for e in reach[a]):continue
            friends=center([gun[b] for b in others])
            if self.plan=='wing':
                # Reach the wing containing more nearby guns; send the pursuer
                # through that wing as our unit continues around the edge.
                destination=[max(1,min(31,friends[0]+3*self.east)),2 if friends[1]<y else 30]
            else:
                w=30 if self.east==1 else 2
                destination=[w,y] if abs(x-w)>2.5 else [w,30 if friends[1]>=y else 2]
            m=towards(s,a,destination)
            if m!=1:out[idx(a)]=m
        return out,self.plan
