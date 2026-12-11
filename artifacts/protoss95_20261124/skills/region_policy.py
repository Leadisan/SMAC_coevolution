"""Choose GLM's terminal contact advantage by observable starting army and formation."""
import importlib.util
import math
from pathlib import Path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('contact_opening_features',HERE/'contact_policy.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)

def region(units):
    return (sum(kind==74 for kind,p in units)>=4
            and max(math.dist(p,q) for _,p in units for _,q in units)>9)

class TeamPolicy(base.TeamPolicy):
    def __init__(self,variant):
        super().__init__('glm_contact4');self.chosen=False;self.variant=variant
    def act(self,payload,orig):
        if not self.chosen:
            units=[(v['unit_type_id'],v['position']) for v in payload['state']['allies'].values() if v['alive']]
            self.option.mode=9 if region(units) else (10 if self.variant=='contact_sign_by_spawn' else 6)
            self.chosen=True
        chosen=super().act(payload,orig)
        self.telemetry['contact_mode']=self.option.mode
        return chosen
