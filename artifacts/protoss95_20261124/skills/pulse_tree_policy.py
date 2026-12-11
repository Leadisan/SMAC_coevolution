"""Select whether to execute the first proposed joint command using a frozen causal gate."""
from pathlib import Path
import sys
import json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import action_gate
from fit_pulse import gate

class TeamPolicy:
    def __init__(self,variant):
        self.engine=action_gate.TeamPolicy('pulse_current')
        self.tree=json.loads((HERE/'pulse_tree.json').read_text())
        self.telemetry={}
    def act(self,payload,base):
        old=self.engine.base.act(payload,base)
        if self.engine.seen:
            self.telemetry={};return old
        state=payload['state'];proposal=self.engine.model.act(state,old)
        if proposal==old:
            self.telemetry={};return old
        self.engine.seen=True
        info=action_gate.intervention_features(state,old,proposal)
        used=gate(self.tree,info)
        self.telemetry={'accepted':used,'features':info,'proposed':proposal}
        return proposal if used else old
