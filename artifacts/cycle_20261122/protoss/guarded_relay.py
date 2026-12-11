"""GLM feedback: estimate the cost of waiting for first fire versus reaching a useful partner."""
from public import *
import importlib.util
spec=importlib.util.spec_from_file_location('round_two_relay',HERE/'relay.py');relay=importlib.util.module_from_spec(spec);spec.loader.exec_module(relay)
class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant;self.immediate=relay.TeamPolicy('relay_hold');self.deferred=relay.TeamPolicy('relay_delay');self.pulse=relay.TeamPolicy('relay_pulse');self.original=expanded_switch.TeamPolicy('expanded_switch');self.chosen=None
    def act(self,payload,base):
        if self.chosen is not None:
            child=getattr(self,self.chosen);out=child.act(payload,base);self.telemetry={'chosen':self.chosen};return out
        o=self.original.act(payload,base);f=self.immediate.act(payload,base);d=self.deferred.act(payload,base);p=self.pulse.act(payload,base);m=self.immediate.telemetry;self.telemetry={}
        if m.get('event')!='front_to_partner':return f
        s=payload['state'];a=m['actor'];e=m['pursuer'];b=m['partner'];u=s['allies'][a];v=s['visible_enemies'][e];w=s['allies'][b];pp=u['position'];vv=v['position'];ww=w['position'];ff=dist(ww,vv)-reach(w,v);bound=dist(pp,ww);cd=u['weapon_cooldown_loops'];was=o[idx(a)];can=any(s['relations'][a][t]['in_weapon_range'] for t in s['visible_enemies']);due=cd<=8 and can and (was==1 or was>=6)
        # A partner far from the threatened lane cannot actually cover this retreat.
        # If the front has an available native shot it may finish that original beat.
        if ff>2.8 and bound>4.5:self.chosen='original'
        elif due or (not tools.legal_shot(s,b,e) and bound<=2 and ff<=0 and cd<=16):self.chosen='deferred'
        elif self.variant=='ready_pulse' or (tools.legal_shot(s,b,e) and w['weapon_cooldown_loops']<=8):self.chosen='pulse'
        else:self.chosen='immediate'
        self.telemetry=dict(chosen=self.chosen,actor=a,pursuer=e,partner=b,ready_cost=due,helper_gap=ff,separation=bound);return {'original':o,'deferred':d,'pulse':p,'immediate':f}[self.chosen]
