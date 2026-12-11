"""Resume a winnable local engagement after verified visible numerical and health disadvantage."""
from public import *
from teamwork import load
def trigger(row):
    us=row['allies'];fo=row['visible_enemies']
    return len(us)>=2 and len(fo)>len(us) and sum(map(total,fo.values()))>1.02*sum(map(total,us.values()))
def mark(row):
    us=row['allies'];fo=row['visible_enemies'];options=[]
    for e,v in fo.items():
        contacts=[a for a,u in us.items() if gap(u,v)<2*SPEED[u[0]]]
        if not contacts:continue
        effective=sum(damage(us[a],v)*(8/PERIOD[us[a][0]])/(1+max(0,gap(us[a],v))*.35+.05*us[a][4]) for a in contacts)
        nearby=[u for u in us.values() if gap(v,u)<.5];threat=max((damage(v,u)*8/PERIOD[v[0]] for u in nearby),default=1.)
        cost=total(v)/(1+effective);value=threat/(1+cost)+.07*len(contacts)
        options.append((value,e))
    return max(options)[1] if options else None
class TeamPolicy:
    def __init__(self,variant):
        self.base=load('protected_quorum').TeamPolicy('protected_quorum');self.variant=variant;self.active=None;self.expires=0;self.done=False;self.recent={}
    def act(self,payload,base):
        old=self.base.act(payload,base);r=to_row(payload);us=r['allies'];fo=r['visible_enemies'];s=payload['state'];t=r['step'];self.telemetry={}
        for a,u in public(s).items():self.recent[a]=.70*self.recent.get(a,0.)+u['health_lost_since_previous_decision']+u['shield_lost_since_previous_decision']
        if self.done:return old
        if self.active is None:
            if not trigger(r):return old
            self.active=mark(r)
            if self.active is None:return old
            self.expires=t+(5 if self.variant=='recover_burst' else 9)
        if t>self.expires or self.active not in fo or not us:self.done=True;return old
        e=self.active;v=fo[e];out=old.copy();bait=None
        if self.variant=='recover_draw':
            options=[]
            for a,u in us.items():
                exposed=sum(gap(w,u)<1 for w in fo.values());partners=sum(gap(w,v)<1 for b,w in us.items() if b!=a)
                if exposed>=2 and partners>=1:options.append((self.recent[a]+4*exposed-.15*total(u),a))
            if options:bait=max(options)[1]
        for a,u in us.items():
            i=idx(a);p=u[1];prior=old[i];original=f'e{prior-6}'
            if original in fo and legal(r,a,original) and total(fo[original])<=damage(u,fo[original]) and u[4]<=8:continue
            if a==bait:
                def value(q):
                    avoid=sum(min(2.0,max(-2.5,dist(q,z[1])-RANGE[z[0]]-RADIUS[z[0]]-RADIUS[u[0]]))*damage(z,u)*8/PERIOD[z[0]] for z in fo.values())
                    distance=min((dist(q,ally[1]) for b,ally in us.items() if b!=a),default=0.)
                    return avoid-max(0.,distance-5.0)*5.0-2.*max(0.,2.9-min(*q,32-q[0],32-q[1]))
                options=[(value(q),m) for m,q in tools.destinations(s,a)]
                if options and max(options)[0]>value(p)+(8. if u[4]<=8 and prior>=6 else 1.):out[i]=max(options)[1];continue
            if legal(r,a,e):out[i]=6+idx(e);continue
            direct=[k for k in fo if legal(r,a,k)]
            if direct and u[4]<=8:
                if original not in direct:out[i]=6+idx(min(direct,key=lambda k:total(fo[k])))
                continue
            if gap(u,v)<=0 and u[4]<=8 and u[0]!=73:
                out[i]=1;continue
            if self.variant!='recover_burst' and self.recent[a]>=20 and prior in DELTA:continue
            moves=[(dist(q,v[1])+.35*sum(gap(w,u)>.25 and dist(q,w[1])<=RANGE[w[0]]+RADIUS[w[0]]+RADIUS[u[0]] for w in fo.values()),m) for m,q in tools.destinations(s,a)]
            if moves and min(moves)[0]<dist(p,v[1])-.2:out[i]=min(moves)[1]
        self.telemetry={'event':'disadvantage','target':e,'bait':bait,'changes':{a:[old[idx(a)],out[idx(a)]] for a in us if old[idx(a)]!=out[idx(a)]}}
        return out
