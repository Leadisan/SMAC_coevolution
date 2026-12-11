from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from micro import previous,tools,public,hp,idx,dist,reach
class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant;self.base=previous.TeamPolicy();self.clock=0
    def act(self,payload,base_actions):
        s=payload['state'];orig=self.base.act(payload,base_actions);orders=orig.copy();self.clock+=1
        self.telemetry={'variant':self.variant,'micro':{}}
        foes=s['visible_enemies']; live=public(s)
        if not foes or not live:return orders
        if self.base.telemetry['controller']=='muster_contact':
            staged=self.base.original.controller
            if staged.muster.phase!='combat':return orders
        for a,u in live.items():
            p=u['position'];cd=u['weapon_cooldown_loops']
            branch=(self.variant in ('range_exit','slide_exit','pin') and u['unit_type_id'] in (74,4))
            if branch:
                selected=self.ranged(s,a,u,foes,orig)
            elif self.variant in ('slide','slide_exit','pin') and u['unit_type_id']==73:
                selected=self.zealot(s,a,u,foes,live,orig)
            else:continue
            if selected is not None and selected!=orders[idx(a)]:
                self.telemetry['micro'][a]=[u['unit_type_id'],cd,orders[idx(a)],selected]
                orders[idx(a)]=selected
        return orders
    def ranged(self,s,a,u,foes,orig):
        if u['weapon_cooldown_loops']<=8:return
        p=u['position']
        near=[e for e,v in foes.items() if v['unit_type_id']==73 and dist(p,v['position'])<=3.5]
        if not near:return
        old=tools.attack_target(orig,a)
        def utility(pos):
            # More distance from actual melee only. Keep an attack available at
            # recharge; the target can be a threatening enemy rear unit.
            can=[e for e,v in foes.items() if dist(pos,v['position'])<=min(s['relations'][a][e]['smac_attack_distance_limit'],reach(u,v))]
            if not can:return -1e6
            margins=[min(4.3,dist(pos,foes[e]['position'])) for e in near]
            value=min(margins)+.25*sum(margins)+.15*(old in can)
            return value
        opts=[(utility(pos),act) for act,pos in tools.destinations(s,a)]
        return max(opts)[1] if opts and max(opts)[0]>utility(p)+.15 else None
    def zealot(self,s,a,u,foes,live,orig):
        p=u['position']; old=tools.attack_target(orig,a)
        if u['weapon_cooldown_loops']<=8:
            return None
        rivals=[e for e,v in foes.items() if v['unit_type_id'] in (74,4)]
        if not rivals:return
        target=min(rivals,key=lambda e:dist(p,foes[e]['position'])+.005*hp(foes[e]))
        near=foes[target]['position']
        if self.variant=='pin' and s['relations'][a][target]['smac_attack_available']:
            return 6+idx(target)
        if dist(p,near)>8:return
        friends=[v['position'] for b,v in live.items() if b!=a and v['unit_type_id']==73]
        def cost(pos):
            return (dist(pos,near)+sum(max(0,1.3-dist(pos,t)) for t in friends)
                    +.15*max(0.,dist(pos,(16,16))-12))
        choices=[(cost(q),k) for k,q in tools.destinations(s,a)]
        if not choices:return
        low,act=min(choices)
        if low<cost(p)-.2:return act
