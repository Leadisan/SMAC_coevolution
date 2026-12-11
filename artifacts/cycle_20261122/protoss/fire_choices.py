"""Acquisition of a game weapon's first shot while a different ally can maintain contact."""
from public import *

def offer(row,orders,variant='first_release',excluded=()):
    allies=row['allies'];foes=row['visible_enemies'];opts=[]
    for a,u in allies.items():
        if a in excluded or u[0]!=74 or u[4]>8 or orders[idx(a)] not in DELTA:continue
        for e,v in foes.items():
            if gap(u,v)>.001:continue
            aid=[b for b,w in allies.items() if b!=a and gap(w,v)<=.001];shoot=[b for b in aid if orders[idx(b)]==6+idx(e)];ready=[b for b in aid if allies[b][4]<=8]
            possible=legal(row,a,e);o=orders[idx(a)];en=len([w for w in foes.values() if gap(w,u)<=.25]);dx,dy=DELTA[o];np=[u[1][0]+SPEED[74]*dx,u[1][1]+SPEED[74]*dy];current=gap(u,v);rg=math.dist(np,v[1])-RANGE[74]-RADIUS[74]-RADIUS[v[0]]
            f=dict(support=len(aid),targeted=len(shoot),ready_partners=len(ready),exposed=en,friendly_hp=total(u),enemy_hp=total(v),enemy_kind=v[0],legal=bool(possible),advance=round(current-rg,4),geometric_gap=round(current,4),team_size=len(allies),step=row['step'],giants=sum(x[0]==4 for x in allies.values()),stalkers=sum(x[0]==74 for x in allies.values()),edge=round(min(*u[1],32-u[1][0],32-u[1][1]),3))
            if variant=='pair_release' and not shoot:continue
            if variant=='protected_shot' and (not aid or en>=3):continue
            command=(6+idx(e)) if possible and shoot else 1
            score=.7*len(shoot)+.25*len(ready)-.006*total(v)-.2*en+.15*(current-rg<-0.2)
            opts.append((score,a,e,command,f))
    return max(opts,key=lambda x:x[:4]) if opts else None

class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant;self.base=expanded_switch.TeamPolicy('expanded_switch');self.used=set();self.count=0
    def act(self,payload,base_actions):
        orders=self.base.act(payload,base_actions);self.telemetry={};s=payload['state'];row=to_row(payload)
        if self.count and self.variant!='protected_shot':return orders
        child=self.base.child;ct=getattr(getattr(child,'cover',None),'telemetry',{});protected=list(ct.get('events',{}));denied=[a for a,u in s['allies'].items() if u['alive'] and u['health_lost_since_previous_decision']+u['shield_lost_since_previous_decision']>=12.]
        op=offer(row,orders,self.variant,self.used|set(protected)|set(denied))
        if op is None:return orders
        v,a,e,c,f=op;out=orders.copy();out[idx(a)]=c;self.used.add(a);self.count+=1;self.telemetry={'actor':a,'target':e,'old':orders[idx(a)],'cmd':c,'features':f};return out
