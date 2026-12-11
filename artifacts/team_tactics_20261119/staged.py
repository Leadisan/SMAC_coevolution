"""Muster from a scattered spawn, then use the same combat policy for the team."""
import importlib.util
from pathlib import Path

def local(name):
    path=Path(__file__).with_name(name+'.py')
    spec=importlib.util.spec_from_file_location('team_tactics_'+name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

Opening=local('rotation').TeamPolicy
Combat=local('policy').TeamPolicy
VARIANTS=('muster_contact','muster_kite')

class TeamPolicy:
    def __init__(self,variant):
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.muster=Opening('rally_volley')
        self.combat=Combat(variant.removeprefix('muster_'))

    def act(self,payload,base_actions):
        formation_orders=self.muster.act(payload,base_actions)
        if self.muster.phase=='combat':
            return self.combat.act(payload,base_actions)
        return formation_orders
