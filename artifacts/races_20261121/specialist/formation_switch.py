"""Select the firing-line skill only at its trained friendly roster."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import blend,giant
sys.path.insert(0,str(HERE.parent/'protoss'))
import fan
class TeamPolicy:
    def __init__(self,variant):
        self.child=None;self.arm=None;self.telemetry={}
    def act(self,payload,base_actions):
        if self.child is None:
            units=[v['unit_type_id'] for v in payload['state']['allies'].values() if v['alive']]
            self.arm='fan' if 4 not in units and units.count(74)>=3 else 'blend'
            self.child=fan.TeamPolicy('fan') if self.arm=='fan' else blend.TeamPolicy('blend')
        orders=self.child.act(payload,base_actions)
        self.telemetry={'arm':self.arm}
        return orders
