"""Create separate shooting lanes on a shared visible target, preserving ready shots."""
from pathlib import Path
import math,itertools,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from micro import previous,tools,public,hp,idx,dist,reach
from pathing import segment_gap
class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant;self.base=previous.TeamPolicy();self.eligible=None;self.primary=None;self.init=None
    def act(self,payload,base_actions):
        s=payload['state'];b=self.base.act(payload,base_actions);orders=b.copy();foes=s['visible_enemies'];live=public(s)
        self.telemetry={'events':{},'variant':self.variant}
        if self.eligible is None:self.eligible=(sum(u['unit_type_id']==74 for u in live.values())>=3 and not any(u['unit_type_id']==4 for u in live.values()))
        if not self.eligible:return orders
        if self.base.telemetry['controller']=='muster_contact' and self.base.original.controller.muster.phase!='combat':return orders
        shooters=[a for a,u in live.items() if u['unit_type_id']==74]
        if not (foes and len(shooters)>=2):return orders
        pos={a:u['position'] for a,u in live.items()}
        center=[sum(pos[a][i] for a in shooters)/len(shooters) for i in (0,1)]
        def priority(e):
            v=foes[e];cost=sorted(max(0.,dist(pos[a],v['position'])-5.6) for a in shooters)
            return (20+hp(v))*(1+.14*sum(cost[:3])/min(len(cost),3))/(1.15 if e==self.primary else 1.)
        target=min(foes,key=priority);self.primary=target;t=foes[target]['position']
        theta=math.atan2(center[1]-t[1],center[0]-t[0]);ort=(-math.sin(theta),math.cos(theta))
        def project(a):return (pos[a][0]-center[0])*ort[0]+(pos[a][1]-center[1])*ort[1]
        shooters.sort(key=project);step=.30 if self.variant=='line' else .48
        slots={}
        for k,a in enumerate(shooters):
            phi=theta+(k-(len(shooters)-1)/2)*step
            slots[a]=(t[0]+5.35*math.cos(phi),t[1]+5.35*math.sin(phi))
        for a in shooters:
            u=live[a];i=idx(a);direct=[e for e in foes if tools.legal_shot(s,a,e)]
            if direct and u['weapon_cooldown_loops']<=8:
                if target in direct and self.variant=='groupfan':
                    old=tools.attack_target(orders,a)
                    if old not in direct or hp(foes[old])>tools.combat.attack_budget(s,a,old):orders[i]=6+idx(target)
            elif dist(pos[a],slots[a])>1.35:
                def cost(q):
                    collision=0.
                    for k,h in live.items():
                        if k==a:continue
                        xy=pos[k]
                        if dist(pos[a],xy)<1.4 and dist(q,xy)>dist(pos[a],xy)+.1:continue
                        collision+=max(0,1.5-segment_gap(pos[a],q,xy))**2
                    return dist(q,slots[a])+3.2*collision
                opts=[(cost(q),m) for m,q in tools.destinations(s,a)]
                if opts and min(opts)[0]<dist(pos[a],slots[a])+.15:orders[i]=min(opts)[1]
            if b[i]!=orders[i]:self.telemetry['events'][a]=[b[i],orders[i],target]
        return orders
