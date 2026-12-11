"""Use separate shooting positions only for initially concentrated Stalker rosters."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
from micro import public,previous
import fan
class TeamPolicy:
    def __init__(self,variant):
        self.controller=None;self.phase=None
    def act(self,payload,base_actions):
        if self.controller is None:
            units=list(public(payload['state']).values());points=[u['position'] for u in units]
            self.phase=(sum(u['unit_type_id']==74 for u in units)>=3 and all(u['unit_type_id']!=4 for u in units) and max(math.dist(a,b) for a in points for b in points)<=6.)
            self.controller=fan.TeamPolicy('fan') if self.phase else previous.TeamPolicy()
        orders=self.controller.act(payload,base_actions);self.telemetry={'separate_firing_positions':self.phase,'inner':self.controller.telemetry};return orders
