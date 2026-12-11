"""Use the timing-gated cover on scattered Stalker rosters and a single mutually targeted shot elsewhere."""
from public import *
from teamwork import load,scattered
class TeamPolicy:
    def __init__(self,variant):self.child=None
    def act(self,payload,base):
        if self.child is None:
            allies=list(public(payload['state']).values());team=[u['unit_type_id'] for u in allies]
            if scattered(team,team.count(74),[u['position'] for u in allies]):self.branch='ready_relay';name='guarded_relay'
            else:self.branch='quorum_first';name='quorum'
            self.child=load(name).TeamPolicy(self.branch)
        out=self.child.act(payload,base);self.telemetry={'branch':self.branch,'child':self.child.telemetry};return out
