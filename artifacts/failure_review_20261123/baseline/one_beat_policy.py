"""Replay diagnostic, overriding one frozen joint command at the known first divergence."""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
SPECIALIST = HERE.parents[1]/'races_20261121/specialist'
sys.path.insert(0, str(SPECIALIST))
import giant_cover_switch

class TeamPolicy:
    def __init__(self, variant):
        self.base = giant_cover_switch.TeamPolicy('giant_cover_switch')
        self.case = json.loads((HERE/'pulse_contract.json').read_text())['cases'][variant]
        self.step = 0

    def act(self, payload, base_actions):
        actions = self.base.act(payload, base_actions)
        self.telemetry = self.base.telemetry
        self.step += 1
        if self.step == self.case['step']:
            assert list(actions) == self.case['baseline_actions']
            return list(self.case['old_actions'])
        return actions
