"""Development-only one-order interventions on the Colossus ready-window controller."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import blend,archive_tree
class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant;self.old=archive_tree.TeamPolicy('archive');self.new=blend.TeamPolicy('blend')
        self.used=False;self.telemetry={}
    def act(self,payload,base_actions):
        old=self.old.act(payload,base_actions);new=self.new.act(payload,base_actions)
        out=(old if self.variant=='first_gun_only' else new).copy()
        if not self.used and old!=new:
            idx=next(i for i in range(len(old)) if old[i]!=new[i]);self.used=True
            out[idx]=new[idx] if self.variant=='first_gun_only' else old[idx]
            self.telemetry={'actor':idx,'before':old[idx],'after':new[idx]}
        else:self.telemetry={}
        return out
