"""Use the cover candidate in the trained Colossus roster and the released four-unit policy elsewhere."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import covered_blend
import giant
class TeamPolicy:
    def __init__(self,variant):
        self.child=None;self.roster_has_colossus=None;self.telemetry={}
    def act(self,payload,base_actions):
        if self.child is None:
            self.roster_has_colossus=any(u['alive'] and u['unit_type_id']==4 for u in payload['state']['allies'].values())
            self.child=covered_blend.TeamPolicy('covered_blend') if self.roster_has_colossus else giant.Incumbent()
        orders=self.child.act(payload,base_actions)
        self.telemetry={'roster_has_colossus':self.roster_has_colossus,'inner':self.child.telemetry}
        return orders
