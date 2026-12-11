"""Two independent public observers estimate the opponent's pursuit target and weapon clock."""
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
import json
HERE=Path(__file__).resolve().parent;H=HERE.parent
def load(name,path):
    spec=spec_from_file_location(name,path);module=module_from_spec(spec);spec.loader.exec_module(module);return module
tracker=load('duplex_public_pursuit',HERE/'tracker.py')
phase=load('duplex_public_cooldown',HERE/'clock_head.py')
clock=load('duplex_reference',H/'trials/clock/policy.py')
class TeamPolicy:
    def __init__(self,variant):
        self.inc=clock.TeamPolicy('shot_history_safe');self.variant=variant
        if variant in ('observe_target','observe_both','observe_both_half'):
            self.inc.option.pursuit=tracker.LiveDecoder(json.loads((HERE/'weights.json').read_text())['weights'])
        if variant in ('observe_clock','observe_both','observe_both_half'):
            self.inc.option.estimator=phase.Predictor(self.inc.option.estimator,.5 if variant=='observe_both_half' else 1.)
        self.telemetry={}
    def act(self,payload,base):
        result=self.inc.act(payload,base);self.telemetry=self.inc.telemetry.copy()
        self.telemetry['estimated_follow']=dict(self.inc.option.pursuit.follow)
        return result
