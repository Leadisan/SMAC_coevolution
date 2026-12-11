"""Baseline deployment (hold + forward model with length 64) with a mid-game switch to alternative forward-model settings,
triggered either by a per-game script or by a value gate.

At a chosen beat the deployment estimates its own win probability from public state (the logistic model fitted on
baseline trajectories, trials/scripts/value_<name>.json) and, if it is below a threshold, switches the forward
model to an alternative setting for the rest of the game. variant:
    hold=on|p_f_len=64|alt=<length>,<threshold>,<hp>|gate=<model name>|gbeat=<beat>|gtheta=<theta>
or  ...|script=<name>  (switch at the beat given for that game in trials/scripts/<name>.json)
The forward model's knobs are process-wide library globals: every game resets them to the baseline values first,
because a switch in an earlier game of the same process would otherwise leak into the next game.
"""
import ctypes
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'artifacts/protoss95_glm_20261125/trials'))
import support11
import valuefeat as V


def parse(variant):
    cfg = dict(alt=None, gate=None, gbeat=0, gtheta=0.0, script=None)
    for item in variant.split('|'):
        if '=' in item:
            key, value = item.split('=', 1)
            cfg[key] = value
    if cfg['alt']:
        length, threshold, hp = cfg['alt'].split(',')
        cfg['alt'] = dict(glm_length=float(length), glm_threshold=float(threshold), glm_w_hp=float(hp))
    cfg['gbeat'] = int(cfg['gbeat'])
    cfg['gtheta'] = float(cfg['gtheta'])
    return cfg


def pack(u):
    return [u['unit_type_id'], u['position'], u['health'], u['shield'], u.get('weapon_cooldown_loops')]  # enemies: no cooldown


class TeamPolicy:
    def __init__(self, variant):
        self.cfg = parse(variant)
        base = [item for item in variant.split('|') if not item.startswith(('alt=', 'gate=', 'gbeat=', 'gtheta=', 'script='))]
        self.inner = support11.TeamPolicy('|'.join(base))
        self.model = None
        if self.cfg['gate']:
            weights = json.loads((ROOT / 'artifacts/protoss95_glm_20261125/trials/scripts' / ('value_%s.json' % self.cfg['gate'])).read_text())
            self.model = weights['beats'][str(self.cfg['gbeat'])]
        # start every game from the baseline forward-model settings
        lib = self.inner.inner.inner.option.lib
        for symbol, value in dict(glm_length=64., glm_threshold=13., glm_w_hp=.78).items():
            ctypes.c_double.in_dll(lib, symbol).value = value
        self.key, self.entry = None, None
        if self.cfg['script']:
            table = json.loads((ROOT / 'artifacts/protoss95_glm_20261125/trials/scripts' / (self.cfg['script'] + '.json')).read_text())
            self.table = table
        self.step = 0
        self.history = []
        self.roster_max = None
        self.dispersed = None
        self.switched = None
        self.value = None
        self.telemetry = {}

    def bind(self, split, scene):
        if self.cfg['script']:
            for key in ('%s/%03d' % (split, scene), '%s/%d' % (split, scene)):
                if key in self.table:
                    self.key, self.entry = key, self.table[key]
        self.key = self.key or '%s/%03d' % (split, scene)

    def switch(self):
        lib = self.inner.inner.inner.option.lib
        for symbol, value in self.cfg['alt'].items():
            ctypes.c_double.in_dll(lib, symbol).value = value
        self.switched = self.step

    def act(self, payload, base_actions):
        self.step += 1
        state = payload['state']
        allies = {a: pack(u) for a, u in state['allies'].items() if u['alive']}
        foes = {e: pack(v) for e, v in state['visible_enemies'].items()}
        if self.roster_max is None:
            self.roster_max = sum(V.MAXHP[u[0]] for u in allies.values())
            points = [u[1] for u in allies.values()]
            self.dispersed = max((math.dist(a, b) for a in points for b in points), default=0.) > 6.
        self.history.append(V.summary(allies, foes, self.roster_max))
        orders = self.inner.act(payload, base_actions)
        if self.entry and self.switched is None and self.step == self.entry['beat']:
            self.switch()
        if self.model and self.switched is None and self.step == self.cfg['gbeat'] and len(self.history) >= 5:
            x = V.vector(self.history[-1], self.history[-5], self.step, self.dispersed)
            z = [(v - m) / s for v, m, s in zip(x, self.model['mean'], self.model['std'])] + [1.]
            self.value = 1 / (1 + math.exp(-sum(a * b for a, b in zip(z, self.model['w']))))
            if self.value < self.cfg['gtheta']:
                self.switch()
        self.telemetry = dict(self.inner.telemetry, gate=dict(switched=self.switched, value=self.value, key=self.key))
        return orders
