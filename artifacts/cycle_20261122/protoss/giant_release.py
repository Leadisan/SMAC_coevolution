"""One native command, delayed first command, or validated release during the Colossus phase."""
from public import *
import blend,covered_blend,supported_cover
class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant;self.base=blend.TeamPolicy('blend');self.cover=covered_blend.TeamPolicy('covered_blend');self.other=None;self.giants=None;self.used=False
    def act(self,payload,base_actions):
        s=payload['state'];ls=public(s)
        if self.giants is None:
            self.giants=any(u['unit_type_id']==4 for u in ls.values());self.other=supported_cover.TeamPolicy('supported_cover') if not self.giants else None
        if not self.giants:return self.other.act(payload,base_actions)
        if self.used:
            child=self.base if self.variant=='giant_pulse' else self.cover;out=child.act(payload,base_actions);self.telemetry={'branch':self.variant};return out
        b=self.base.act(payload,base_actions);c=self.cover.act(payload,base_actions);self.telemetry={}
        if b==c:return c
        self.used=True;a=next(i for i,x in enumerate(b) if x!=c[i]);self.telemetry=dict(branch=self.variant,actor='u'+str(a),before=b[a],after=c[a]);return b if self.variant=='giant_defer' else c
