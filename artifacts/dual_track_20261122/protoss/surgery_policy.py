"""Single-command and later-command ablations of a bound support skill in development only."""
from pathlib import Path
import importlib.util
S=importlib.util.spec_from_file_location('dual_night_policy',Path(__file__).resolve().with_name('policy.py'))
policy=importlib.util.module_from_spec(S);S.loader.exec_module(policy)
class TeamPolicy:
    def __init__(self,variant):
        self.variant=variant;self.inc=policy.giant_cover_switch.TeamPolicy('giant_cover_switch');self.option=policy.Handoff(True);self.changed=False
    def act(self,payload,base):
        old=self.inc.act(payload,base);alter,meta=self.option.apply(policy.to_row(payload),old)
        first=not self.changed and old!=alter
        if first:self.changed=True
        self.telemetry={'handoff':meta,'first':first}
        if self.variant=='first_only':return alter if first else old
        return old if first else alter
