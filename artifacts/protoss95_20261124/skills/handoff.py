"""Test coordinated skill timing from spawn rendezvous into the frozen four-step forecast."""
import importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent
def local(name):
    spec=importlib.util.spec_from_file_location('handoff_'+name,HERE/(name+'.py'))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
base=local('policy');meet=local('receivers')

class TeamPolicy:
    def __init__(self,variant):
        self.start=meet.TeamPolicy('isolated_meet')
        self.model=base.Option('forward_model')
        self.variant=variant
        self.telemetry={}

    def act(self,payload,base_actions):
        old=self.start.act(payload,base_actions)
        s=payload['state']
        proposed=self.model.act(s,old)
        active=self.start.telemetry.get('phase')=='paired_meet'
        # Preserve all melee attack commands displaced by movement, including a multi-actor proposal.
        banned=[i for i,(x,y) in enumerate(zip(old,proposed)) if 2<=y<=5 and x>=6 and s['allies'].get(f'u{i}',{}).get('unit_type_id')==73]
        final=old.copy() if banned else proposed.copy()
        if active:
            assigned=[self.start.charge,*self.start.helpers]
            if self.variant=='meet_then_combat':
                final=old.copy()
            else:
                for a in assigned:
                    i=int(a[1:])
                    if self.variant=='meet_keep_roles' or final[i]<6:
                        final[i]=old[i]
        self.telemetry={'opening':self.start.telemetry,'forecast':self.model.telemetry,
                        'blocked_melee_changes':banned,'accepted':{f'u{i}':[x,y] for i,(x,y) in enumerate(zip(old,final)) if x!=y}}
        return final
