"""Copy of artifacts/team_tactics_20261119/split_muster.py with a configurable dispersed opening; this twin also publishes the muster phase.

Only the choice of controller for a scattered spawn differs from the frozen original:
the frozen file always musters first. Clustered spawns keep the original 'kite' branch.
The mode comes from opening_config.CONFIG, set by the study's own deployment module.
"""
import importlib.util
from itertools import combinations
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODES = ('muster_contact', 'muster_kite', 'contact', 'kite', 'focus')


def load(filename, variant):
    path = HERE / filename
    spec = importlib.util.spec_from_file_location('split_muster_' + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TeamPolicy(variant)


def choose(diameter, mode):
    if diameter <= 6.0:
        return 'kite'
    if mode in ('contact', 'kite', 'focus'):
        return mode
    return 'muster_' + mode.removeprefix('muster_')


class TeamPolicy:
    def __init__(self, variant):
        if variant != 'split_muster':
            raise ValueError(variant)
        self.controller = None
        self.telemetry = {}

    def act(self, payload, base_actions):
        if self.controller is None:
            import opening_config
            positions = [u['position'] for u in payload['state']['allies'].values() if u['alive']]
            diameter = max((math.dist(a, b) for a, b in combinations(positions, 2)), default=0.0)
            branch = choose(diameter, opening_config.CONFIG['dispersed'])
            self.controller = load('policy.py', branch) if branch in ('kite', 'contact', 'focus') else load('staged.py', branch)
            self.telemetry = {'initial_allied_diameter': diameter, 'controller': branch}
        orders = self.controller.act(payload, base_actions)
        import opening_config
        muster = getattr(self.controller, 'muster', None)
        opening_config.STATE.clear()
        opening_config.STATE.update(controller=self.telemetry['controller'],
                                    phase=muster.phase if muster else 'combat', age=muster.age if muster else None)
        return orders
