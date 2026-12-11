"""Dispatch once from observed friendly opening positions, then preserve the chosen policy."""
from itertools import combinations
from math import dist
from pathlib import Path
import importlib.util


ROOT = Path(__file__).resolve().parent
COMPACT = ('incumbent', 'contact', 'kite')
SPREAD = ('rally', 'rear_rally', 'rally_volley')
REGISTRY = {f'{compact}__{spread}': (compact, spread)
            for compact in COMPACT for spread in SPREAD}
DIAMETER_LIMIT = 6.0
POLICY_SOURCE = {'incumbent': None, 'contact': 'policy.py', 'kite': 'policy.py',
                 'rally': 'rotation.py', 'rear_rally': 'rotation.py', 'rally_volley': 'rotation.py'}


def initial_diameter(positions):
    return max((dist(p,q) for p,q in combinations(positions,2)), default=0.0)


def make_controller(name):
    filename=POLICY_SOURCE[name]
    if filename is None:
        return None
    path=ROOT/filename
    spec=importlib.util.spec_from_file_location(f'formation_{path.stem}',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TeamPolicy(name)


class TeamPolicy:
    def __init__(self, variant):
        self.compact,self.spread = REGISTRY[variant]
        self.name=None
        self.controller=None
        self.telemetry={}

    def act(self,payload,base_actions):
        if self.name is None:
            allies=payload['state']['allies'].values()
            diameter=initial_diameter([u['position'] for u in allies if u['alive']])
            self.name=self.compact if diameter<=DIAMETER_LIMIT else self.spread
            self.controller=make_controller(self.name)
            self.telemetry={'initial_allied_diameter':diameter,'controller':self.name}
        if self.controller is None:
            return list(base_actions)
        return self.controller.act(payload,base_actions)
