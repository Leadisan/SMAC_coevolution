"""Score two-step SC2 lure directions by reachable covering fire and damage opportunities foregone."""
from public import *
from teamwork import load
from micro import Track
class TeamPolicy:
    def __init__(self,variant):
        self.parent=load('protected_quorum').TeamPolicy('protected_quorum');self.variant=variant;self.track=Track();self.role=None;self.spent=False
    def act(self,payload,base):
        s=payload['state'];row=to_row(payload);us=row['allies'];fo=row['visible_enemies'];orders=self.parent.act(payload,base);self.track.update(s);self.telemetry={};age=row['step']
        if self.spent or age>38 or len(us)<4 or len(fo)<2:return orders
        if self.role is None:
            offers=[]
            for a,x in public(s).items():
                if x['unit_type_id']!=74:continue
                recent=x['health_lost_since_previous_decision']+x['shield_lost_since_previous_decision']
                if recent<12:continue
                es=[e for e,v in fo.items() if self.track.follow.get(e)==a and gap(v,us[a])<2]
                assets=[b for b,w in us.items() if b!=a and w[0] in (4,74) and any(gap(w,fo[e])<2.5 for e in es)]
                if len(es)<2 or len(assets)<2:continue
                offers.append((recent,a,es,assets))
            if not offers:return orders
            _,a,es,assets=max(offers);self.role=(a,es,assets,age)
        a,es,assets,t=self.role
        if a not in us or age-t>5:self.spent=True;return orders
        rivals=[e for e in es if e in fo];friends=[b for b in assets if b in us]
        if len(rivals)<1 or len(friends)<2:self.spent=True;return orders
        x=us[a];p=x[1];i=idx(a);origin=orders[i];moves={j:q for j,q in tools.destinations(s,a)}
        if origin>=6 and legal(row,a,f'e{origin-6}') and x[4]<=8 and total(fo[f'e{origin-6}'])<=damage(x,fo[f'e{origin-6}']):return orders
        def estimate(cmd):
            travel=1 if cmd in moves else 0
            dx,dy=DELTA[cmd] if travel else (0.,0.)
            xy=tuple(p);enemy_pos={e:tuple(fo[e][1]) for e in rivals}
            cover=0.;risk=0.;can_fire=False
            for h in range(1,4):
                if travel:xy=tuple(max(2.44,min(29.56,xy[k]+SPEED[74]*(dx,dy)[k])) for k in (0,1))
                for e in rivals:
                    v=fo[e];q=enemy_pos[e];d=dist(q,xy);native=RANGE[v[0]]+RADIUS[v[0]]+RADIUS[74]
                    advance=min(SPEED[v[0]],max(0.,d-native));g=max(.001,d)
                    q=tuple(q[k]+advance*(xy[k]-q[k])/g for k in (0,1));enemy_pos[e]=q
                    if dist(q,xy)<=native+.05:risk+=damage(v,x)*8/PERIOD[v[0]]
                for b in friends:
                    w=us[b];targets=[e for e in rivals if dist(w[1],enemy_pos[e])<=min(RANGE[w[0]]+RADIUS[w[0]]+RADIUS[fo[e][0]],6 if w[0]==74 else 7)]
                    if targets and w[4]<=8*h:cover+=max(damage(w,fo[e]) for e in targets)*8/PERIOD[w[0]]
                can_fire|=any(dist(xy,q)<=6.0 for q in enemy_pos.values()) and x[4]<=8*h
            cost=max(0.,2.8-min(*xy,32-xy[0],32-xy[1]))*4.
            return .95*cover-.90*risk+(4. if can_fire and not travel else 0)-cost,cover,risk
        current=estimate(origin);options=[(estimate(m),m) for m in moves if m!=origin]
        if not options:return orders
        val,m=max(options);diff=val[0]-current[0]
        if diff<5.5 or val[1]<current[1]-.1:return orders
        if self.variant=='lure_hold' and val[2]>current[2]-.5:return orders
        out=orders.copy();out[i]=m;self.telemetry={'actor':a,'visible_followers':rivals,'helpers':friends,'old':origin,'new':m,'estimated_cover':(current[1],val[1]),'estimated_incoming':(current[2],val[2]),'age':age-t}
        if self.variant=='lure_pulse':self.spent=True
        return out
