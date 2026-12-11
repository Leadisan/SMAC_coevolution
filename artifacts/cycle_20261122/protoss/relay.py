"""A bound Stalker crosses its partner's firing line after taking fire during scattered muster."""
from public import *
class TeamPolicy:
    def __init__(self,variant):
        self.base=expanded_switch.TeamPolicy('expanded_switch');self.variant=variant;self.scope=None;self.active=None;self.done=False;self.age=0;self.recent={};self.has_delayed=False
    def act(self,payload,base_actions):
        s=payload['state'];live=public(s);foes=s['visible_enemies'];orig=self.base.act(payload,base_actions);out=orig.copy();self.age+=1;self.telemetry={'event':None}
        if self.scope is None:
            xx=[u['position'] for u in live.values()];self.scope=(sum(u['unit_type_id']==74 for u in live.values())>=4 and not any(u['unit_type_id']==4 for u in live.values()) and max(dist(p,q) for p in xx for q in xx)>6)
        if self.done or not self.scope or len(live)<4 or self.age>40 or not foes:return out
        for a,u in live.items():
            dmg=u['health_lost_since_previous_decision']+u['shield_lost_since_previous_decision'];self.recent[a]=max(dmg,.65*self.recent.get(a,0.))
        if self.active is None:
            offers=[]
            for a,u in live.items():
                if u['unit_type_id']!=74 or self.recent[a]<10.:continue
                p=u['position'];es=[e for e,v in foes.items() if dist(p,v['position'])<reach(v,u)+1.5];
                for e in es:
                    v=foes[e];enemy=v['position'];partners=[b for b in live if b!=a and live[b]['unit_type_id']==74]
                    if not partners:continue
                    def support(b):
                        q=live[b]['position'];return .45*dist(q,p)+1.0*max(0.,dist(q,enemy)-reach(live[b],v))+.17*dist(q,(16.,16.))
                    b=min(partners,key=support);q=live[b]['position'];severity=self.recent[a]+5*len(es)-.1*hp(u)-.3*support(b)
                    offers.append((severity,a,e,b))
            if not offers:return out
            _,a,e,b=max(offers);self.active=[a,e,b,0]
        a,e,b,used=self.active
        if a not in live or e not in foes or b not in live or used>=7:self.done=True;return out
        u=live[a];v=foes[e];w=live[b];p=u['position'];enemy=v['position'];helper=w['position'];d=dist(p,enemy);g=dist(helper,enemy)
        if self.variant=='relay_delay' and not self.has_delayed:
            self.has_delayed=True;self.telemetry={'event':'defer_to_original','a':a,'e':e,'b':b};return out
        if used and (d>g+1.7 and dist(p,helper)<5 and tools.legal_shot(s,b,e)):
            self.done=True;return out
        # A ready kill on the pursuer ends withdrawal immediately.
        if tools.legal_shot(s,a,e) and u['weapon_cooldown_loops']<=8 and hp(v)<=tools.combat.attack_budget(s,a,e):self.done=True;return out
        delta=(helper[0]-enemy[0],helper[1]-enemy[1]);norm=max(.001,math.hypot(*delta));behind=(helper[0]+2*delta[0]/norm,helper[1]+2*delta[1]/norm)
        def value(q):
            threat=sum(max(0.,1.5+reach(en,u)-dist(q,en['position'])) for en in foes.values());close=dist(q,behind)
            return -.9*close-.95*threat+.16*min(3.,q[0],q[1],32-q[0],32-q[1])
        moves=[(value(q),j) for j,q in tools.destinations(s,a)]
        if not moves:return out
        best,m=max(moves)
        if best<value(p)+.05:self.done=True;return out
        out[idx(a)]=m;self.active[-1]+=1
        if self.variant=='relay_pulse':self.done=True
        if self.variant=='relay_fire' and tools.legal_shot(s,b,e) and w['weapon_cooldown_loops']<=8:out[idx(b)]=6+idx(e)
        self.telemetry=dict(event='front_to_partner',actor=a,pursuer=e,partner=b,used=used,old=orig[idx(a)],new=m,partner_old=orig[idx(b)],partner_new=out[idx(b)]);return out
