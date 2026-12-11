"""Cross a new startup timing with either the original pulse or sustained role-bound relay."""
from public import *
from relay import TeamPolicy as Relay
class LimitedDelay(Relay):
    def __init__(self,pulse):
        super().__init__('relay_delay')
        self.pulse=pulse
    def act(self,payload,base):
        out=super().act(payload,base)
        if self.pulse and self.telemetry.get('event')=='front_to_partner':self.done=True
        return out

class TeamPolicy:
    def __init__(self,variant):
        self.pulse=variant=='timed_pulse'
        self.immediate=Relay('relay_pulse' if self.pulse else 'relay_hold')
        self.delayed=LimitedDelay(self.pulse)
        self.original=expanded_switch.TeamPolicy('expanded_switch')
        self.chosen=None
    def act(self,payload,base):
        if self.chosen:
            out=self.chosen.act(payload,base)
            self.telemetry={'chosen':'fixed','detail':getattr(self.chosen,'telemetry',{})}
            return out
        old=self.original.act(payload,base);now=self.immediate.act(payload,base);later=self.delayed.act(payload,base)
        m=self.immediate.telemetry;self.telemetry={}
        if m.get('event')!='front_to_partner':return now
        s=payload['state'];a,b,e=m['actor'],m['partner'],m['pursuer'];u,v,w=s['allies'][a],s['visible_enemies'][e],s['allies'][b]
        gap=dist(w['position'],v['position'])-reach(w,v);distance=dist(u['position'],w['position'])
        ready=u['weapon_cooldown_loops']<=8 and old[idx(a)] in [1,*range(6,11)] and any(s['relations'][a][t]['in_weapon_range'] for t in s['visible_enemies'])
        if gap>2.8 and distance>4.5:self.chosen=self.original;act=old;mode='retain'
        elif ready or (gap<=0 and distance<=2 and not tools.legal_shot(s,b,e) and u['weapon_cooldown_loops']<=16):self.chosen=self.delayed;act=later;mode='defer'
        else:self.chosen=self.immediate;act=now;mode='immediate'
        self.telemetry={'chosen':mode,'actor':a,'target':e,'helper':b,'ready_cost':ready,'helper_range_gap':gap,'separation':distance}
        return act
