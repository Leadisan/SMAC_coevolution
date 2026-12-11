"""SC2 second development pass, after reading matched D1 traces."""
import importlib.util
import math
from pathlib import Path
spec=importlib.util.spec_from_file_location("first_rescue",Path(__file__).with_name("skill.py"))
v1=importlib.util.module_from_spec(spec)
spec.loader.exec_module(v1)
s=v1.screen

def early_threat(state,orders):
    allies={u:a for u,a in state["allies"].items() if a["alive"]}
    foes=state["visible_enemies"]
    choices=[]
    for owner,unit in allies.items():
        if v1.fraction(unit)>.55 or v1.recent_loss(unit)<=0:continue
        for e in s.incoming(state,owner):
            for helper,h in allies.items():
                if helper==owner or h["unit_type_id"]==73 or h["weapon_cooldown_loops"]>8 or not s.legal_shot(state,helper,e): continue
                prior=s.attack_target(orders,helper)
                if prior==e:continue
                if prior in foes and s.legal_shot(state,helper,prior):
                    if v1.health(foes[prior])<=s.combat.attack_budget(state,helper,prior):continue
                    # Preserve the existing allocation when it can finish the old target in this volley.
                    committed=sum(s.combat.attack_budget(state,a,prior) for a,k in allies.items() if k["weapon_cooldown_loops"]<=8
                                  and s.legal_shot(state,a,prior) and s.attack_target(orders,a)==prior)
                    if committed>=v1.health(foes[prior]):continue
                choices.append((v1.health(foes[e])/s.combat.attack_budget(state,helper,e),v1.fraction(unit),owner,e,helper))
    if not choices:return orders,None
    _,_,owner,foe,helper=min(choices)
    result=orders.copy();result[s.index(helper)]=s.attack(foe)
    return result,dict(owner=owner,helpers=[helper],threat=foe)

class TeamPolicy(v1.TeamPolicy):
    def act(self,payload,base_actions):
        state=payload['state']
        orders=self.base.act(payload,base_actions);self.telemetry=dict(self.base.telemetry)
        if self.used:return orders
        if self.variant=='priority2':
            updated,ev=early_threat(state,orders)
        else:
            assert self.variant=='rotate2'
            updated,ev=v1.rescue_candidate(state,orders,'rotate')
            # Impose a strict drop in exposure, one already firing helper,
            # and a projected legal follow-up for the withdrawn game unit.
            if ev:
                owner=ev['owner'];helper=ev['helpers'][0];foe=ev['threat']
                unit=state['allies'][owner]
                dst=dict(s.destinations(state,owner))[ev['move']]
                foe_unit=state['visible_enemies'][foe]
                reach=v1.REACH[unit['unit_type_id']]+unit['radius']+foe_unit['radius']
                if (ev['exposure_projected']>=ev['exposure_now'] or s.attack_target(orders,helper)!=foe
                        or math.dist(dst,foe_unit['position'])>reach+2):
                    ev=None
        if not ev:return orders
        self.used=True
        self.telemetry['intervention']=dict(ev,baseline=orders,mode=self.variant)
        return updated
