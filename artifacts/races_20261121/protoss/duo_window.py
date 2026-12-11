"""Last two Protoss allies: schedule damage and value a single covered move."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from micro import previous,public,hp,idx,reach,dist,tools
RELOAD={4:24.,73:19.,74:30.}
SPEED={4:1.125,73:1.125,74:1.477}

def firetime(s,a,e,u,v,point):
    separation=max(0.,dist(point,v['position'])-reach(u,v));walk=8*separation/SPEED[u['unit_type_id']]
    return max(0.,u['weapon_cooldown_loops'],walk)

def damage(src,dst):
    t=src['unit_type_id'];v=dst['unit_type_id'];full=16 if t==73 else 13+5*(v!=73) if t==74 else 20+10*(v==73)
    return full-(0 if dst['shield']>0 else 2 if t!=74 else 1)

class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant;self.base=previous.TeamPolicy();self.target=None
    def act(self,payload,base_actions):
        s=payload['state'];live=public(s);foes=s['visible_enemies'];orders=self.base.act(payload,base_actions);self.telemetry={'events':{}}
        if len(live)!=2 or not foes:return orders
        initial=list(orders)
        def estimate(e):
            v=foes[e]; hits=[]
            for a,u in live.items():
                first=firetime(s,a,e,u,v,u['position']);period=RELOAD[u['unit_type_id']]
                hits.extend((first+j*period,damage(u,v)) for j in range(15))
            remaining=hp(v)
            for t,d in sorted(hits):
                remaining-=d
                if remaining<=0:break
            immediate=sum(max(0,1-(dist(u['position'],v['position'])-reach(v,u))/4) for u in live.values())
            threat=damage(v,min(live.values(),key=lambda u:dist(u['position'],v['position'])))/RELOAD[v['unit_type_id']]
            return (max(2,t)+9)/(1+.18*min(2,immediate)*threat)-3.0*(e==self.target)
        ranked=sorted(foes,key=estimate);self.target=ranked[0];v=foes[self.target]
        for a,u in live.items():
            b=next(k for k in live if k!=a);partner=live[b];origin=u['position'];old=orders[idx(a)];cd=u['weapon_cooldown_loops'];new=old;reason=None
            legal=[e for e in ranked if tools.legal_shot(s,a,e)];natural=[e for e in ranked if dist(origin,foes[e]['position'])<=reach(u,foes[e])]
            if cd<=8:
                if self.variant!='duo_native' and legal:new=6+idx(legal[0]);reason='ready_shot'
                elif natural and not legal:new=1;reason='native_contact'
            if self.variant=='duo_rotate' and cd>9 and u['health_lost_since_previous_decision']+u['shield_lost_since_previous_decision']>0:
                pursuers=[e for e,w in foes.items() if dist(origin,w['position'])<=reach(w,u)+.5 and dist(w['position'],partner['position'])>dist(w['position'],origin)+.5 and tools.legal_shot(s,b,e)]
                if pursuers:
                    def value(p):
                        denied=sum(max(0.,min(1.,(dist(p,foes[e]['position'])-reach(foes[e],u))/.8)) *damage(foes[e],u) for e in pursuers)
                        late=max(0.,firetime(s,a,self.target,u,v,p)-max(cd,8.));dps=damage(u,v)/RELOAD[u['unit_type_id']]
                        return denied-late*dps
                    choices=[(value(p),m) for m,p in tools.destinations(s,a)]
                    if choices and max(choices)[0]>value(origin)+2:new=max(choices)[1];reason='partner_cover'
            orders[idx(a)]=new
            if new!=old:self.telemetry['events'][a]=[old,new,self.target,reason,b]
        return orders
