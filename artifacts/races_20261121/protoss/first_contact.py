"""Learned two-stage formation: obtain a first shot before lateral lane assignment."""
from pathlib import Path
import math,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from micro import previous,public,idx,reach,dist,tools
import fan
class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant;self.base=previous.TeamPolicy();self.fan=fan.TeamPolicy('fan')
    def act(self,payload,base_actions):
        s=payload['state'];live=public(s);foes=s['visible_enemies'];original=self.base.act(payload,base_actions);orders=self.fan.act(payload,base_actions)
        self.telemetry={'veto':{},'fan':self.fan.telemetry}
        for a,u in live.items():
            i=idx(a);o=original[i];new=orders[i]
            if o==new or not foes or u['unit_type_id']!=74 or u['weapon_cooldown_loops']>8:continue
            p=u['position'];margin=lambda q:min(dist(q,v['position'])-reach(u,v) for v in foes.values());g=margin(p)
            if g<=0:continue
            if self.variant=='first_shot':
                if g>1.3:orders[i]=o
            else:
                dest={j:q for j,q in tools.destinations(s,a)}
                # Preserve how quickly the original can acquire any native
                # shot while retaining each assigned lane if the choices tie.
                if margin(dest.get(new,p))>margin(dest.get(o,p))+.10:orders[i]=o
            if orders[i]!=new:self.telemetry['veto'][a]=[new,orders[i],g]
        return orders
