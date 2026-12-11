"""A two-beat intervention identifies whether the bypass failed when control returned early."""
import importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('lane_executor',HERE/'lane_policy.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
class TeamPolicy:
    def __init__(self,variant):
        self.source=base.TeamPolicy('lane_forecast')
        self.variant=variant;self.used=False;self.pending=None;self.telemetry={}
    def act(self,payload,old):
        self.telemetry={}
        if not self.used:
            action=self.source.act(payload,old)
            t=self.source.telemetry
            if t:
                self.used=True;self.pending=(t['actor'],t['requested'])
                self.telemetry=dict(t,stage='first_detour')
            return action
        original=self.source.base.act(payload,old)
        if self.pending is None:return original
        a,d=self.pending;self.pending=None
        s=payload['state'];u=s['allies'].get(a);i=int(a[1:])
        if u is None or not u['alive']:return original
        if not any(int(k)==d for k in s['movement_candidates'][a]):return original
        if original[i]>=6 and u['weapon_cooldown_loops']<=8:
            target=f'e{original[i]-6}'
            if target in s['visible_enemies'] and s['relations'][a][target]['in_weapon_range']:return original
        self.telemetry={'stage':'return_to_requested_axis','actor':a,'requested':d,'opportunity':original[i]!=d,'incumbent':original[i]}
        if self.variant=='lane_commit_once':
            original[i]=d
        return original
