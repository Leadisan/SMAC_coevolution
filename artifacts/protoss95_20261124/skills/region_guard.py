"""GLM contact scoring in the predeclared 4-Stalker scattered-start domain."""
import importlib.util
import math
from pathlib import Path
HERE=Path(__file__).resolve().parent
def local(name):
    spec=importlib.util.spec_from_file_location('region_guard_'+name,HERE/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
control=local('action_gate');contact=local('contact_policy')
class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant
        self.inner=None
        self.telemetry={}
    def act(self,payload,old):
        if self.inner is None:
            us=list(payload['state']['allies'].values())
            eligible=sum(u['unit_type_id']==74 for u in us)>=4 and max(math.dist(u['position'],v['position']) for u in us for v in us)>12.
            self.mode='glm_contact4' if eligible else 'guarded_model'
            self.inner=contact.TeamPolicy(self.mode) if eligible else control.TeamPolicy(self.mode)
        result=self.inner.act(payload,old)
        self.telemetry={'opening_option':self.mode,'skill':self.inner.telemetry}
        return result
