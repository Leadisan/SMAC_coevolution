"""Cohort-tested Terran flank approach and public pursuit inference for SC2."""
from policy1 import TeamPolicy as Basic,center,dist,towards,attack,idx,damage,endpoints
import math

class TeamPolicy(Basic):
    def __init__(self):
        super().__init__()
        self.preset='flank'
        self.mode='hold'
        self.previous={}
        self.guess={}
        self.destination=None
        self.ever_seen=False
    def act(self,s,old):
        orders,_=super().act(s,old)
        live={a:u for a,u in s['allies'].items() if u['alive']}
        combat={a:u for a,u in live.items() if u['unit_type_id']!=54}
        foes={e:u for e,u in s['visible_enemies'].items() if u['unit_type_id']!=54}
        if not combat:return orders,'support_only'
        center_now=center(list(combat.values()))
        if not self.destination:
            self.spread=self.diameter>10
            self.origin={a:u['position'] for a,u in live.items()}
            x,y=center_now
            if self.spread:
                anchor=min(combat,key=lambda a:sum(min(9,dist(combat[a]['position'],u['position'])) for u in combat.values()))
                self.destination=list(combat[anchor]['position'])
            else:
                self.destination=None
        if self.destination is None and foes:
            # Attack one visible approach lane; choose a side with most friendly
            # access and nearest estimated reinforcement, then commit the opening.
            chosen=min(foes,key=lambda e:sum(dist(u['position'],foes[e]['position']) for u in combat.values()))
            self.destination=list(foes[chosen]['position'])
        if self.destination is None and self.t>=3:self.destination=[5.,16.]
        for e,v in foes.items():
            nearest=min(combat,key=lambda a:dist(combat[a]['position'],v['position']))
            if e not in self.guess or self.guess[e] not in combat:self.guess[e]=nearest
            if e in self.previous:
                q=self.previous[e];p=v['position'];dx,dy=p[0]-q[0],p[1]-q[1];speed=math.hypot(dx,dy)
                if speed>.35:
                    def align(a):
                        x,y=combat[a]['position'];r=dist(q,[x,y])
                        cosine=((x-q[0])*dx+(y-q[1])*dy)/max(.01,r*speed)
                        return cosine - .016*r + .06*(a==self.guess[e])
                    self.guess[e]=max(combat,key=align)
        self.previous={e:u['position'] for e,u in foes.items()}
        avail={a:[e for e in foes if s['relations'][a][e]['smac_attack_available']] for a in combat}
        budget={e:sum(damage(u,v) for a,u in combat.items() if e in avail[a]) for e,v in foes.items()}
        assigned={e:0 for e in foes};choice={}
        for a in sorted(combat,key=lambda k:(len(avail[k]),combat[k]['weapon_cooldown_loops'],k)):
            u=combat[a]
            if avail[a]:
                def rank(e):
                    v=foes[e];priority=1.25 if v['unit_type_id']==48 else 1
                    return (assigned[e]>=v['health'],v['health']/max(1,budget[e])/priority+.03*s['relations'][a][e]['distance'],e)
                e=min(avail[a],key=rank);choice[a]=e;orders[idx(a)]=attack(e)
                if u['weapon_cooldown_loops']<=8:assigned[e]+=damage(u,foes[e])
            else:
                if self.destination and self.t<=14:
                    orders[idx(a)]=towards(s,a,self.destination) if dist(u['position'],self.destination)>2.2 else 1
                elif foes:
                    e=min(foes,key=lambda x:(foes[x]['health']/max(8,budget[x])*.6+s['relations'][a][x]['distance']))
                    orders[idx(a)]=1 if s['relations'][a][e]['in_weapon_range'] else towards(s,a,foes[e]['position'])
                elif self.t<4:orders[idx(a)]=1
        if self.preset in ('mark','sustain','clock','orbit'):
            for a,u in combat.items():
                marks=[e for e,v in foes.items() if self.guess.get(e)==a and s['relations'][a][e]['distance']<9.2]
                coverage=sum(bool(avail[b]) for b in combat if b!=a)
                if self.preset=='clock':
                    th=[e for e in foes if s['relations'][a][e]['in_enemy_weapon_range']]
                    if not th or u['weapon_cooldown_loops']<=7:continue
                elif self.preset=='sustain':
                    th=marks
                    if not th or not coverage or not (len(th)>=2 or u['health']<.75*u['max_health']):continue
                else:
                    th=marks
                    if not th or (len(th)<2 and not u['health_lost_since_previous_decision']):continue
                    if not coverage and self.spread and self.t<8:continue
                if a in choice and u['weapon_cooldown_loops']<=1 and foes[choice[a]]['health']<=damage(u,foes[choice[a]]):continue
                def utility(p):
                    gaps=[dist(p,foes[e]['position'])-(5 if foes[e]['unit_type_id']==48 else 6) for e in th]
                    allies_nearest=min((dist(p,b['position']) for k,b in combat.items() if k!=a),default=0)
                    wall=max(0,2-min(p[0],p[1],32-p[0],32-p[1]))
                    return min(gaps)+.12*sum(gaps)/len(gaps)-.30*max(0,allies_nearest-4)-.55*wall
                moves=[(utility(p),k) for k,p in endpoints(s,a)]
                initial=utility(u['position'])
                if moves and max(moves)[0]>initial+.12:orders[idx(a)]=max(moves)[1]
        return orders,self.preset
