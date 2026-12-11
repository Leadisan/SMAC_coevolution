"""Segment replay: one deployment plays the whole game, except that from a given beat the commands recorded for
another deployment are copied for a number of beats, after which the first deployment decides again.

variant = "<module file>~<its variant>~<script name>". The script (trials/scripts/<name>.json) maps
"<split>/<scene>" to {"beat": t, "orders": [[five actions], ...]}. Because the two deployments share every
command before their first divergence, the copied orders are exactly what the other deployment issued on the
states the game actually passes through. The active deployment is called on every beat, also while its orders
are replaced, so its internal state follows the real history.
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))


def by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TeamPolicy:
    def __init__(self, variant):
        module_file, inner, script = variant.split('~')
        self.module = by_path('segment_inner_' + module_file.replace('.', '_'), HERE / module_file)
        self.inner = self.module.TeamPolicy(inner)
        self.table = json.loads((ROOT / 'artifacts/protoss95_glm_20261125/trials/scripts' / (script + '.json')).read_text())
        self.entry = None
        self.key = None
        self.step = 0
        self.used = []
        self.telemetry = {}

    def bind(self, split, scene):
        for key in ('%s/%03d' % (split, scene), '%s/%d' % (split, scene)):
            if key in self.table:
                self.key, self.entry = key, self.table[key]
        self.key = self.key or '%s/%03d' % (split, scene)

    def act(self, payload, base_actions):
        self.step += 1
        orders = self.inner.act(payload, base_actions)
        index = self.step - self.entry['beat'] if self.entry else -1
        if 0 <= index < len(self.entry['orders']):
            orders = list(self.entry['orders'][index])
            self.used.append(self.step)
        self.telemetry = dict(self.inner.telemetry, segment=dict(key=self.key, used=len(self.used)))
        return orders
