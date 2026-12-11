from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
import json
HERE=Path(__file__).resolve().parent;H=HERE.parent
def module(k,p):
    spec=spec_from_file_location(k,p);m=module_from_spec(spec);spec.loader.exec_module(m);return m
track=module('trained_public_pursuit',HERE/'tracker.py')
clock=module('trained_pursuit_clock',H/'trials/clock/policy.py')
class TeamPolicy:
    def __init__(self,variant):
        self.inc=clock.TeamPolicy('shot_history_safe' if variant=='learn_pursuer_safe' else 'shot_history')
        self.inc.option.pursuit=track.LiveDecoder(json.loads((HERE/'weights.json').read_text())['weights'])
        self.telemetry={}
    def act(self,payload,base):
        result=self.inc.act(payload,base);self.telemetry=self.inc.telemetry.copy()
        self.telemetry['predicted_targets']=dict(self.inc.option.pursuit.follow)
        return result
