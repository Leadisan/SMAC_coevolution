"""One named helper opens a second legal shot without taking a currently available shot away."""
import math
from features import action_target,compact,in_range,maxhp
from join_line import TeamPolicy as Baseline
VECTOR={2:(0,1),3:(0,-1),4:(1,0),5:(-1,0)}
def choose(f,orders):
    allies={a:u for a,u in f['allies'].items() if u[0]!=54}
    foes={e:u for e,u in f['enemies'].items() if u[0]!=54}
    if len(allies)<2 or not foes:return
    ms=f['masks']
    def legal(a,e):return ms[int(a[1:])][6+int(e[1:])]
    if any(sum(legal(a,e) and u[3]<=8 and in_range(u,v) for a,u in allies.items())>=2 for e,v in foes.items()):return
    def threats(q,u):
        copy=[u[0],q,u[2],u[3]]
        return {e for e,v in foes.items() if in_range(v,copy)}
    options=[]
    for partner,p in allies.items():
        e=action_target(orders[int(partner[1:])])
        if e not in foes or not legal(partner,e) or not in_range(p,foes[e]) or p[3]>8:continue
        target=foes[e];pos=target[1]
        for a,u in allies.items():
            i=int(a[1:]);old=orders[i]
            if a==partner or u[2]<.7*maxhp(u) or legal(a,e) or u[3]>16:continue
            if u[3]<=8 and any(in_range(u,v) for v in foes.values()):continue
            center=u[1];reach=5 if u[0]==48 else 6
            def dest(action):
                dx,dy=VECTOR.get(action,(0,0))
                return [center[0]+1.125*dx,center[1]+1.125*dy]
            if math.dist(dest(old),pos)<=reach:continue  # Existing order already achieves the same slot.
            prev_threats=threats(center,u)
            for mv in VECTOR:
                if not ms[i][mv] or mv==old:continue
                q=dest(mv);distance=math.dist(q,pos)
                if distance>reach or not threats(q,u)<=prev_threats:continue
                if any(math.dist(q,w[1])<(.375 if u[0]==48 else .5625)+(.375 if w[0]==48 else .5625) for b,w in allies.items() if b!=a):continue
                options.append((distance/reach, u[3], a, partner, e, mv))
    if options:
        _,_,a,b,e,mv=min(options);return a,b,e,mv
class TeamPolicy:
    def __init__(self):
        self.base=Baseline();self.used=False
    def act(self,state,default):
        orders,mode=self.base.act(state,default)
        if self.used:return orders,mode
        frame=compact(state)
        for a in frame['allies']:
            for move in state['movement_candidates'].get(a,{}):frame['masks'][int(a[1:])][int(move)]=True
        candidate=choose(frame,orders)
        if candidate:
            a,b,e,mv=candidate;self.used=True
            orders=orders.copy();orders[int(a[1:])]=mv
            return orders,'second_lane_'+a+'_'+b+'_'+e
        return orders,mode
