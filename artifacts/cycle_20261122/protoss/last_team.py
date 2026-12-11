"""Native-range duel or two-unit engagement with species-dependent reach and support."""
from public import *
class TeamPolicy:
    def __init__(self,variant):self.base=expanded_switch.TeamPolicy('expanded_switch');self.variant=variant
    def act(self,payload,base_actions):
        s=payload['state'];ls=public(s);fo=s['visible_enemies'];base=self.base.act(payload,base_actions);out=list(base);self.telemetry={'changes':{}}
        if len(ls)>2 or not fo:return out
        row=to_row(payload);us=row['allies'];es=row['visible_enemies']
        for a,u in ls.items():
            p=u['position'];i=idx(a);unit=us[a];old=base[i];cd=u['weapon_cooldown_loops'];natural=[e for e,v in es.items() if gap(unit,v)<=.001];direct=[e for e in natural if legal(row,a,e)];mates=[b for b in us if b!=a]
            def priority(e):
                v=es[e];near=sum(1/(1+max(0,gap(w,v))) for w in us.values());return (total(v)+8)*(1+max(0,gap(unit,v))*.07)/(.5+near)
            e=min(direct or natural or list(es),key=priority);t=es[e];q=t[1];further=RANGE[unit[0]]>RANGE[t[0]]+.5;op=old;cause=None
            if cd<=8:
                if e in direct:op=6+idx(e);cause='ready'
                elif e in natural and unit[0]!=73:op=1;cause='acquire'
                elif self.variant=='duel_press' and total(t)<=2.15*damage(unit,t):
                    op=tools.move_toward(s,a,q,old)[0];cause='two_shot_close'
                elif self.variant=='duel_team' and mates and any(legal(row,b,e) for b in mates):
                    op=tools.move_toward(s,a,q,old)[0];cause='partner_can_shoot'
            elif further and unit[0]!=73:
                def value(x):
                    own=dist(x,q)-RANGE[unit[0]]-RADIUS[unit[0]]-RADIUS[t[0]];inc=dist(x,q)-RANGE[t[0]]-RADIUS[unit[0]]-RADIUS[t[0]]
                    return min(1.1,inc)-2.0*max(0.,own+.5)-.15*max(0,3-min(x[0],x[1],32-x[0],32-x[1]))
                cand=[(value(x),m) for m,x in tools.destinations(s,a)]
                if cand and max(cand)[0]>value(p)+.12:op=max(cand)[1];cause='maintain_advantage'
            if op!=old:out[i]=op;self.telemetry['changes'][a]=[old,op,e,cause]
        return out
