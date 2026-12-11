"""Fit from first 32 development games: two supported composition/layout cells."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import micro
class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant;self.policy=None;self.arm=None
    def act(self,payload,base_actions):
        s=payload['state']
        if self.policy is None:
            live=micro.public(s);n=sum(u['unit_type_id']==4 for u in live.values())
            compact=all(math.dist(u['position'],v['position'])<=6 for u in live.values() for v in live.values())
            self.arm='drag' if compact and n else 'spear' if (not compact and n>=2) else 'four_unit'
            self.policy=micro.previous.TeamPolicy() if self.arm=='four_unit' else micro.TeamPolicy(self.arm)
        orders=self.policy.act(payload,base_actions)
        self.telemetry={'selected':self.arm,'child':self.policy.telemetry}
        return orders
