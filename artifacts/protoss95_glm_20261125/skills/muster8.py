"""Parameterised muster skill for scattered spawns, wrapped around the frozen deployment.

Usage as an arm: p_<weight>=<value> pairs are forwarded to the contact controller; fmt=<threshold> and
p_f_hp / p_f_shots / p_f_change go to the forward model.
An empty parameter string reproduces the incumbent's muster. Run arms of this module only
with each other: the load redirect is process-wide and would leak into plain arms.
"""
import importlib.util
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ORIGINAL = ROOT / 'artifacts/team_tactics_20261119/split_muster.py'
COPY = ROOT / 'artifacts/protoss95_glm_20261125/team_tactics/split_muster_v5.py'
sys.path.insert(0, str(HERE))
import opening_config


def by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_load = importlib.util.spec_from_file_location
importlib.util.spec_from_file_location = (
    lambda name, path, *a, **k: _load(name, COPY if Path(path).resolve() == ORIGINAL else path, *a, **k))
sys.modules['split_muster'] = by_path('split_muster', COPY)
sys.path.insert(0, str(HERE / 'fm'))
incumbent = by_path('glm_incumbent_forward_model_muster2', HERE / 'fm/policy_fm3.py')  # same chain as muster7

LEASH = 7.0


def parse(variant):
    params = {}
    for item in variant.split('|'):
        if not item:
            continue
        key, value = item.split('=')
        params[key] = value
    muster = {k: v for k, v in params.items() if k not in ('fm', 'leash') and not k.startswith('p_')}
    knobs = {k[2:]: v for k, v in params.items() if k.startswith('p_')}
    if params.get('fmt'):
        knobs['fmt'] = params['fmt']
    for key in ('shift', 'spacing', 'close'):
        if key in muster:
            muster[key] = float(muster[key])
    for key in ('wait', 'contact', 'max_age', 'skip'):
        if key in muster:
            muster[key] = int(muster[key])
    return dict(muster=muster, fm=params.get('fm', 'on'), leash=params.get('leash', 'off') == 'on', fmt=None, knobs=knobs)


class TeamPolicy:
    def __init__(self, variant):
        self.cfg = parse(variant)
        self.variant = variant
        opening_config.CONFIG.clear()
        opening_config.CONFIG.update(dispersed='muster2', muster=self.cfg['muster'], fmt=self.cfg['fmt'], p=self.cfg['knobs'],
                                   combat=self.cfg['muster'].get('combat') or 'contact')
        self.inner = incumbent.TeamPolicy('forward_model')
        self.telemetry = {}

    def leash(self, state, cmd):
        """After the muster: a unit far from the team returns instead of chasing alone."""
        live = {k: u for k, u in state['allies'].items() if u['alive']}
        if len(live) < 2:
            return cmd, []
        cx = sum(u['position'][0] for u in live.values()) / len(live)
        cy = sum(u['position'][1] for u in live.values()) / len(live)
        pulled = []
        for a, u in live.items():
            here = u['position']
            if math.dist(here, (cx, cy)) <= LEASH:
                continue
            i = int(a[1:])
            if cmd[i] >= 6 and any(math.dist(v['position'], here) <= 7.5 for v in state['visible_enemies'].values()):
                continue  # already trading with an enemy the team can also reach
            options = [(math.dist(state['movement_candidates'][a][k]['destination'], (cx, cy)), int(k))
                       for k in state['movement_candidates'][a]]
            if options and min(options)[0] < math.dist(here, (cx, cy)) - .1:
                cmd[i] = min(options)[1]
                pulled.append(a)
        return cmd, pulled

    def act(self, payload, base_actions):
        state = payload['state']
        if self.cfg['fm'] == 'on':
            orders = self.inner.act(payload, base_actions)
        else:
            orders = self.inner.original.act(payload, base_actions)
        phase = opening_config.STATE.get('phase', 'combat')
        pulled = []
        if self.cfg['leash'] and phase == 'combat' and opening_config.STATE.get('controller') == 'muster_contact':
            orders, pulled = self.leash(state, list(orders))
        inner = self.inner.original
        guard = getattr(getattr(getattr(getattr(inner, 'child', None), 'base', None), 'arch', None), 'child', None)
        guard = getattr(guard, 'controller', None)   # guarded_spacing when the roster has a Colossus
        layers = {} if guard is None else dict(
            space=guard.space_enabled, guard_event=(guard.telemetry or {}).get('guard'),
            guard_owner=(guard.telemetry or {}).get('guard_owner'), spent=guard.guard.spent,
            beam=(guard.telemetry or {}).get('beam_changed'), label=(guard.guard.team.telemetry or {}).get('controller'))
        self.telemetry = {'variant': self.variant, 'phase': phase, 'pulled': pulled, 'layers': layers,
                          'events': {} if self.cfg['fm'] == 'off' else self.inner.telemetry.get('events', {})}
        return orders
