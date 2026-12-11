"""Choose between named complete policies from public Protoss army and spawn geometry."""
import importlib.util
import math
from pathlib import Path
HERE=Path(__file__).resolve().parent
def local(name):
    spec=importlib.util.spec_from_file_location('protoss_tactic_'+name,HERE/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
guard=local('action_gate');contact=local('contact_policy');meet=local('receivers')

def choose(units):
    stalkers=sum(k==74 for k,p in units)
    ds=[[math.dist(p,q) for j,(_,q) in enumerate(units) if j!=i] for i,(_,p) in enumerate(units)]
    if stalkers>=4 and max(max(row) for row in ds)>12:return 'glm_contact4'
    if 2<=stalkers<=3 and max(min(row) for row in ds)>=7:return 'isolated_meet'
    return 'guarded_model'

class TeamPolicy:
    def __init__(self,variant):
        self.active=None;self.telemetry={}
    def act(self,payload,base):
        if self.active is None:
            units=[(u['unit_type_id'],u['position']) for u in payload['state']['allies'].values() if u['alive']]
            self.mode=choose(units)
            source={'glm_contact4':contact,'isolated_meet':meet,'guarded_model':guard}[self.mode]
            self.active=source.TeamPolicy(self.mode)
        out=self.active.act(payload,base)
        self.telemetry={'role_policy':self.mode,'skill':self.active.telemetry}
        return out
