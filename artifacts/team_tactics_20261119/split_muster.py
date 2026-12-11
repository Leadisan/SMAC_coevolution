"""Use one of two complete team plans, selected from the initial friendly positions."""
import importlib.util
from itertools import combinations
import math
from pathlib import Path


def load(filename,variant):
    path=Path(__file__).with_name(filename)
    spec=importlib.util.spec_from_file_location('split_muster_'+path.stem,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TeamPolicy(variant)


class TeamPolicy:
    def __init__(self,variant):
        if variant!='split_muster':
            raise ValueError(variant)
        self.controller=None
        self.telemetry={}

    def act(self,payload,base_actions):
        if self.controller is None:
            positions=[u['position'] for u in payload['state']['allies'].values() if u['alive']]
            diameter=max((math.dist(a,b) for a,b in combinations(positions,2)),default=0.0)
            if diameter<=6.0:
                branch='kite'
                self.controller=load('policy.py',branch)
            else:
                branch='muster_contact'
                self.controller=load('staged.py',branch)
            self.telemetry={'initial_allied_diameter':diameter,'controller':branch}
        return self.controller.act(payload,base_actions)
