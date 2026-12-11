"""Baseline deployment (hold + forward model with length 64) that can switch the forward model's settings mid-game.

variant = "alt=<length>,<threshold>,<health weight>|script=<name>" . The switch happens at the beat given for that
game in trials/scripts/<name>.json ({"<split>/<scene>": {"beat": t}}), or when the gate model fires (gate=<name>).
The forward model's knobs are process-wide library globals: run one arm per pool.
"""
import ctypes
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import support11


def parse(variant):
    cfg = dict(script=None, gate=None, alt=None)
    for item in variant.split('|'):
        if '=' in item:
            key, value = item.split('=', 1)
            cfg[key] = value
    if cfg['alt']:
        length, threshold, hp = cfg['alt'].split(',')
        cfg['alt'] = dict(glm_length=float(length), glm_threshold=float(threshold), glm_w_hp=float(hp))
    return cfg


class TeamPolicy:
    def __init__(self, variant):
        base, self.cfg = [], parse(variant)
        for item in variant.split('|'):
            if not item.startswith(('alt=', 'script=', 'gate=')):
                base.append(item)
        self.inner = support11.TeamPolicy('|'.join(base))
        self.key = None
        self.entry = None
        self.step = 0
        self.switched = None
        self.telemetry = {}

    def bind(self, split, scene):
        if self.cfg['script']:
            table = json.loads((ROOT / 'artifacts/protoss95_glm_20261125/trials/scripts' / (self.cfg['script'] + '.json')).read_text())
            for key in ('%s/%03d' % (split, scene), '%s/%d' % (split, scene)):
                if key in table:
                    self.key, self.entry = key, table[key]
        if self.entry is None:
            self.key = '%s/%03d' % (split, scene)

    def switch(self):
        lib = self.inner.inner.inner.option.lib
        for symbol, value in self.cfg['alt'].items():
            ctypes.c_double.in_dll(lib, symbol).value = value
        self.switched = self.step

    def act(self, payload, base_actions):
        self.step += 1
        orders = self.inner.act(payload, base_actions)
        if self.switched is None and self.entry and self.step == self.entry['beat']:
            self.switch()
        self.telemetry = dict(self.inner.telemetry, gate=dict(key=self.key, switched=self.switched))
        return orders
