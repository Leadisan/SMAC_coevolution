"""Select a visible, weakly supported opponent and concentrate game units on it before the next contact."""
from public import *
from teamwork import load
def opportunity(row):
    us=row['allies'];fo=row['visible_enemies']
    if len(us)<4 or len(fo)<2:return None
    candidates=[]
    for e,v in fo.items():
        peers=[dist(v[1],q[1]) for k,q in fo.items() if k!=e]
        gap_to_peer=min(peers)
        if gap_to_peer<5:continue
        quick=[a for a,u in us.items() if gap(u,v)<SPEED[u[0]]*1.6]
        if len(quick)<3:continue
        engaged={k for a in quick for k,w in fo.items() if gap(w,us[a])<=.6}
        if len(engaged)>2 or len(quick)<=len(engaged):continue
        direct=[a for a in quick if legal(row,a,e)]
        if len(direct)<1:continue
        readiness=sum(us[a][4]<=16 for a in quick);priority=(gap_to_peer+min(4,len(direct))*1.25+readiness*.5-.023*total(v)-.14*sum(max(0,gap(us[a],v)) for a in quick))
        candidates.append((priority,e,quick))
    return max(candidates,default=None)
class TeamPolicy:
    def __init__(self,variant):
        self.base=load('protected_quorum').TeamPolicy('protected_quorum');self.variant=variant;self.role=None;self.used=False;self.initial=None
    def act(self,payload,base):
        s=payload['state'];r=to_row(payload);us=r['allies'];fo=r['visible_enemies'];step=r['step'];old=self.base.act(payload,base);self.telemetry={}
        if self.initial is None:self.initial=sorted(u[0] for u in us.values())
        if self.used or step>30 or len(us)<4:return old
        if self.role is None:
            z=opportunity(r)
            if z is None:return old
            _,e,members=z;self.role=(e,members,step)
        e,members,t=self.role
        if e not in fo or step-t>=4:self.used=True;return old
        v=fo[e];out=old.copy();actors={}
        for a in members:
            if a not in us:continue
            u=us[a];j=idx(a);prior=old[j];other=f'e{prior-6}'
            if other in fo and other!=e and legal(r,a,other) and total(fo[other])<=damage(u,fo[other]):continue
            if s['allies'][a]['health_lost_since_previous_decision']+s['allies'][a]['shield_lost_since_previous_decision']>=20 and prior in DELTA:continue
            new=prior
            if legal(r,a,e):new=6+idx(e)
            elif self.variant=='wave_press' and not any(legal(r,a,k) and u[4]<=8 for k in fo):
                p=u[1];d=dist(p,v[1]);options=[]
                for act,q in tools.destinations(s,a):
                    after=dist(q,v[1]);threat=sum(dist(q,w[1])<=RANGE[w[0]]+RADIUS[w[0]]+RADIUS[u[0]] for k,w in fo.items() if k!=e)
                    current=sum(gap(w,u)<=0 for k,w in fo.items() if k!=e)
                    if after<d-.4 and threat<=current:options.append((after,act))
                if options:new=min(options)[1]
            if new!=prior:actors[a]=[prior,new]
            out[j]=new
        self.telemetry={'target':e,'members':members,'changed':actors,'age':step-t};return out
