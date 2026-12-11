"""Keep the learned startup, specialize the visible local fight, and hand two-unit endings to a bound executor."""
from public import *
from teamwork import load,scattered
class Opening:
    def __init__(self,variant):self.variant=variant;self.child=None
    def act(self,payload,original):
        if self.child is None:
            ag=list(public(payload['state']).values());types=[v['unit_type_id'] for v in ag];wide=scattered(types,types.count(74),[v['position'] for v in ag])
            if wide and self.variant!='wave_duo':self.mode='lure_pulse';mod='lure_support'
            elif not wide and self.variant!='lure_duo':self.mode='wave_press';mod='isolate_wave'
            else:self.mode='protected_quorum';mod='protected_quorum'
            self.child=load(mod).TeamPolicy(self.mode)
        out=self.child.act(payload,original);self.telemetry={'option':self.mode,'events':self.child.telemetry};return out
class TeamPolicy:
    def __init__(self,variant):
        self.opening=Opening(variant);self.duel=load('last_team').TeamPolicy('duel_team');self.duel.base=self.opening
    def act(self,payload,original):
        out=self.duel.act(payload,original);self.telemetry={'tactical':self.opening.telemetry,'last_units':self.duel.telemetry};return out
