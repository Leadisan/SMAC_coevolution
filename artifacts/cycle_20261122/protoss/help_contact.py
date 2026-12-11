"""A healthy supporting Stalker closes to manual target range while the bound front keeps its order."""
from public import *
class TeamPolicy:
    def __init__(self,variant):
        self.base=expanded_switch.TeamPolicy('expanded_switch');self.variant=variant;self.age=0;self.role=None;self.done=False
    def act(self,payload,base):
        s=payload['state'];r=to_row(payload);us=r['allies'];en=r['visible_enemies'];old=self.base.act(payload,base)
        self.telemetry={};self.age+=1
        if self.done or len(us)<4 or self.age>40:return old
        if self.role is None:
            opts=[]
            for a,u in public(s).items():
                lost=u['health_lost_since_previous_decision']+u['shield_lost_since_previous_decision']
                if lost<10:continue
                for e,v in en.items():
                    if gap(v,us[a])>.2:continue
                    for b,w in us.items():
                        if b==a or w[0]!=74 or total(w)<130 or legal(r,b,e) or old[idx(b)]>=6:continue
                        d=dist(w[1],v[1]);mask_range=s['relations'][b][e]['smac_attack_distance_limit']
                        if d>mask_range+3.0 or d<=mask_range:continue
                        own_cost=any(legal(r,b,t) and w[4]<=8 for t in en)
                        if own_cost:continue
                        choices=[(dist(p,v[1]),act,p) for act,p in tools.destinations(s,b)]
                        if not choices:continue
                        after,m,q=min(choices)
                        if after>d-.35:continue
                        added=sum(dist(q,enemy[1])<RANGE[enemy[0]]+RADIUS[enemy[0]]+RADIUS[w[0]] for enemy in en.values())-sum(gap(enemy,w)<0 for enemy in en.values())
                        score=min(36,lost)*.25+int(v[0]==74)*4.0+(d-after)*2-(after-mask_range)*1.5-max(0,added)*2.0
                        opts.append((score,a,b,e))
            if not opts:return old
            _,a,b,e=max(opts);self.role=(a,b,e,0)
        a,b,e,n=self.role
        if a not in us or b not in us or e not in en or n>=4:self.done=True;return old
        override=None
        if legal(r,b,e):
            override=6+idx(e)
            if us[b][4]<=8:self.done=True
        elif n==0 or self.variant=='help_follow':
            ds=[(dist(p,en[e][1]),v) for v,p in tools.destinations(s,b)]
            if ds and min(ds)[0]<dist(us[b][1],en[e][1])-.35:override=min(ds)[1]
        if override is None:self.done=True;return old
        self.role=(a,b,e,n+1);self.telemetry={'event':'helper_acquire','front':a,'helper':b,'target':e,'old':old[idx(b)],'new':override,'phase':n,'can_shoot':legal(r,b,e)}
        out=old.copy();out[idx(b)]=override
        if self.variant=='help_pulse':self.done=True
        return out
