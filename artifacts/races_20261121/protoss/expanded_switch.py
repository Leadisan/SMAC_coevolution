"""Keep the H3 giant opening unchanged; offer the sparse-support fallback for no-giant teams."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent/'specialist'))
import covered_blend,supported_cover
class TeamPolicy:
    def __init__(self,variant):
        self.child=None;self.giants=None
    def act(self,payload,base_actions):
        if self.child is None:
            self.giants=any(v['alive'] and v['unit_type_id']==4 for v in payload['state']['allies'].values())
            self.child=covered_blend.TeamPolicy('covered_blend') if self.giants else supported_cover.TeamPolicy('supported_cover')
        orders=self.child.act(payload,base_actions);self.telemetry={'giant_roster':self.giants,'option':self.child.telemetry};return orders
