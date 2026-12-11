"""Terran 5v5 public micro: regroup, assign volleys, heal patients, and maintain attack range."""
import math

def dist(a,b):return math.dist(a,b)
def idx(k):return int(k[1:])
def attack(e):return 6+idx(e)
def center(units):return [sum(u['position'][i] for u in units)/len(units) for i in (0,1)]
def damage(x,y):
    return 6-int(y['unit_type_id']==51) if x['unit_type_id']==48 else (19 if y['unit_type_id']==51 else 10)
def endpoints(s,a):
    u=s['allies'][a];o=u['position']
    speed={48:1.125,51:1.125,54:1.25}[u['unit_type_id']]
    for k,m in s['movement_candidates'][a].items():
        d=m['destination'];n=dist(o,d)
        if n:yield int(k),[o[i]+(d[i]-o[i])*min(speed,n)/n for i in range(2)]
def towards(s,a,point):
    old=dist(s['allies'][a]['position'],point)
    opts=sorted((dist(p,point),k) for k,p in endpoints(s,a))
    return opts[0][1] if opts and opts[0][0]<old-.1 else 1
class TeamPolicy:
    def __init__(self):
        self.mode='focus';self.t=0;self.last=None;self.anchor=None;self.regroup=True
    def act(self,s,old):
        self.t+=1
        allies={a:u for a,u in s['allies'].items() if u['alive']}
        soldiers={a:u for a,u in allies.items() if u['unit_type_id']!=54}
        foes=s['visible_enemies'];combat={e:u for e,u in foes.items() if u['unit_type_id']!=54}
        orders=old.copy()
        if not soldiers:return orders,'no_ground'
        group=center(list(soldiers.values()))
        if self.anchor is None:
            self.anchor=group
            self.diameter=max(dist(u['position'],v['position']) for u in soldiers.values() for v in soldiers.values())
        if self.t>1 and max(dist(u['position'],self.anchor) for u in soldiers.values())<3:self.regroup=False
        visible=combat or foes
        budget={}
        reach={a:[e for e in visible if s['relations'][a][e]['smac_attack_available']] for a in soldiers}
        for e in visible:
            budget[e]=sum(damage(soldiers[a],visible[e]) for a in soldiers if e in reach[a]) 
        def rank(a,e):
            u=visible[e];r=s['relations'][a][e]
            return (u['health']/max(1,budget[e])+r['distance']*.045+(u['unit_type_id']==54)*12,e)
        for a,u in sorted(soldiers.items()):
            if reach[a]:
                e=min(reach[a],key=lambda e:rank(a,e));orders[idx(a)]=attack(e)
            elif self.mode in ('rally','dodge','hold','kiter') and self.t<=14 and self.regroup and self.diameter>8:
                orders[idx(a)]=towards(s,a,self.anchor)
            elif self.mode in ('hold','kiter') and self.t<=10 and self.diameter<=8:
                orders[idx(a)]=1
            elif visible:
                e=min(visible,key=lambda e:dist(u['position'],visible[e]['position'])+5*(visible[e]['unit_type_id']==54))
                if s['relations'][a][e]['in_weapon_range'] and self.mode not in ('focus','rally'):
                    orders[idx(a)]=1
                else:orders[idx(a)]=towards(s,a,visible[e]['position'])
            elif self.mode in ('rally','dodge','hold','kiter') and self.t<=8:
                orders[idx(a)]=towards(s,a,self.anchor) if self.diameter>8 else 1
        if self.mode in ('dodge','kiter'):
            for a,u in soldiers.items():
                th=[e for e in combat if s['relations'][a][e]['in_enemy_weapon_range']]
                if not th or u['health_lost_since_previous_decision']==0:continue
                if self.mode=='dodge' and u['weapon_cooldown_loops']<=8:continue
                if self.mode=='kiter' and (len(th)<2 or not any(reach[b] for b in soldiers if b!=a)):continue
                def score(p):
                    gap=[dist(p,foes[e]['position']) for e in th]
                    return min(gap)+.10*sum(gap)/len(th)-.12*dist(p,group)
                opts=[(score(p),k) for k,p in endpoints(s,a)]
                if opts and max(opts)[0]>score(u['position'])+.25:orders[idx(a)]=max(opts)[1]
        for a,u in allies.items():
            if u['unit_type_id']!=54:continue
            candidates=s['heal_candidates'].get(a,{})
            if candidates:
                orders[idx(a)]=int(max(candidates,key=lambda k:(1-allies[candidates[k]['target']]['health']/allies[candidates[k]['target']]['max_health'],candidates[k]['missing_health'])))
            else:
                patient=min(soldiers,key=lambda b:(soldiers[b]['health']/soldiers[b]['max_health'],dist(soldiers[b]['position'],group)))
                point=soldiers[patient]['position']
                orders[idx(a)]=towards(s,a,point) if dist(u['position'],point)>2 else 1
        return orders,self.mode
