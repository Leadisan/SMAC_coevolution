"""One command intervention followed by the original full controller."""
from pathlib import Path
import importlib.util
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARCH = ROOT / 'artifacts/dual_track_20261122/protoss'

class TeamPolicy:
    def __init__(self, variant):
        mode, seed = variant.split('_')
        lock = 'combined' if mode == 'omit' else 'giant_cover_switch'
        config = json.loads((ARCH / 'arms' / (lock+'.json')).read_bytes())
        spec = importlib.util.spec_from_file_location('original_diagnostic_policy', ROOT / config['module'])
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.original = module.TeamPolicy(config['variant'])
        self.case = next(j for j in json.loads((HERE/'interventions.json').read_bytes())['cases']
                         if j['seed'] == int(seed) and j['mode'] == mode)
        self.i = 0

    def act(self, payload, base):
        self.i += 1
        actions = self.original.act(payload, base)
        j = self.case
        if self.i == j['step']:
            a = int(j['actor'][1:])
            old, new = (j['new'], j['old']) if j['mode'] == 'omit' else (j['old'], j['new'])
            assert actions[a] == old, (j,actions)
            actions = actions.copy()
            actions[a] = new
        return actions
