"""Opening ablations of the frozen Protoss deployment (forward_model) for scattered spawns.

The frozen sources are not edited. Loads of team_tactics_20261119/split_muster.py are
redirected to the study's copy, which honours opening_config.CONFIG['dispersed'].
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ORIGINAL = ROOT / 'artifacts/team_tactics_20261119/split_muster.py'
COPY = ROOT / 'artifacts/protoss95_glm_20261125/team_tactics/split_muster.py'
sys.path.insert(0, str(HERE))
import opening_config


def by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Every later request for the frozen split_muster.py resolves to the study copy.
_load = importlib.util.spec_from_file_location
importlib.util.spec_from_file_location = (
    lambda name, path, *a, **k: _load(name, COPY if Path(path).resolve() == ORIGINAL else path, *a, **k))
sys.modules['split_muster'] = by_path('split_muster', COPY)
incumbent = by_path('glm_incumbent_forward_model', ROOT / 'artifacts/protoss95_20261124/skills/policy.py')

MODES = {'open_contact': 'contact', 'open_kite': 'kite', 'open_muster_kite': 'muster_kite', 'open_focus': 'focus'}


class TeamPolicy:
    def __init__(self, variant):
        if variant not in MODES:
            raise ValueError(variant)
        opening_config.CONFIG['dispersed'] = MODES[variant]
        self.variant = variant
        self.inner = incumbent.TeamPolicy('forward_model')
        self.telemetry = {}

    def act(self, payload, base_actions):
        orders = self.inner.act(payload, base_actions)
        self.telemetry = {'opening': self.variant, 'events': self.inner.telemetry.get('events', {})}
        return orders
