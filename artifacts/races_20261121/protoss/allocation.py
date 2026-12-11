"""Estimate time per kill with current cooldowns and the private opponent modeled from visible motion."""
import math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from micro import previous,tools,public,hp,idx,dist,reach,Track
PERIOD={4:26,73:19,74:30}
SPEED={4:.14,73:.14,74:.185}
class TeamPolicy:
    def __init__(self,variant):
        self.base=previous.TeamPolicy();self.variant=variant;self.track=Track();self.last={};self.primary=None
    def act(self,payload,base_actions):
        s=payload['state'];orders=self.base.act(payload,base_actions);raw=orders.copy();live=public(s);foes=s['visible_enemies']
        self.track.update(s);self.telemetry={'variant':self.variant,'events':{}}
        if not foes:return orders
        if self.base.telemetry['controller']=='muster_contact' and self.base.original.controller.muster.phase!='combat':return orders
        if self.variant=='steady':
            for a,u in live.items():
                old=self.last.get(a);new=tools.attack_target(orders,a);i=idx(a)
                if new and old in foes and tools.legal_shot(s,a,old) and s['relations'][a].get(new) and hp(foes[new])>tools.combat.attack_budget(s,a,new) and hp(foes[old])<1.5*hp(foes[new]):
                    orders[i]=6+idx(old)
                if orders[i]>=6:self.last[a]=tools.attack_target(orders,a)
        else:
            score={};arrival={}
            for e,v in foes.items():
                hits=[];typ=v['unit_type_id'];threat=self.track.follow[e]
                here_dps=1. if threat not in live else 1/(1+.3*max(0,dist(v['position'],live[threat]['position'])-reach(v,live[threat])))
                priority=(1.7 if typ==4 else 1.20 if typ==74 else 1.)
                if self.variant=='hazard':priority*=.48+.8*here_dps
                for a,u in live.items():
                    d=max(0,dist(u['position'],v['position'])-min(s['relations'][a][e]['smac_attack_distance_limit'],reach(u,v)))
                    t=max(u['weapon_cooldown_loops'],d/SPEED[u['unit_type_id']])
                    arrival[a,e]=t
                    if t>90:continue
                    val=tools.combat.attack_budget(s,a,e)
                    for j in (0,1,2,3,4):hits.append((t+j*PERIOD[u['unit_type_id']],val))
                total=0.;time=300.
                for t,damage in sorted(hits):
                    total+=damage
                    if total>=hp(v):time=t;break
                score[e]=priority/(5+time)*(1.10 if e==self.primary else 1)
            primary=max(foes,key=score.get);self.primary=primary
            budget={e:hp(v) for e,v in foes.items()}
            for a,u in sorted(live.items(),key=lambda p:p[1]['weapon_cooldown_loops']):
                i=idx(a);old=tools.attack_target(raw,a)
                if old is None and u['weapon_cooldown_loops']>8:continue
                legal=[e for e in foes if s['relations'][a][e]['smac_attack_available']]
                if not legal:continue
                hits=[e for e in legal if tools.legal_shot(s,a,e)]
                choices=hits or legal
                ranked=[e for e in choices if budget[e]>0] or choices
                e=max(ranked,key=lambda k:score[k]*(1.24 if k==primary else 1.)/(1+.025*arrival[a,k]))
                orders[i]=6+idx(e)
                if e in hits and u['weapon_cooldown_loops']<=8:budget[e]-=tools.combat.attack_budget(s,a,e)
        self.telemetry['events']={a:[raw[idx(a)],orders[idx(a)]] for a in live if raw[idx(a)]!=orders[idx(a)]}
        return orders
