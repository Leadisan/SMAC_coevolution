"""Residual combat policy on top of the baseline deployment, for evaluation and for rollouts.

variant = "<weights name>|prior=<a>|sample=<on|off>|temp=<t>". The network's logits are added to the baseline
command's logit through a fixed prior; with sample=off the action is the baseline's unless some other legal
action scores higher. Weights come from rl/weights/<name>.npz.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY / 'rl'))
sys.path.insert(0, str(HERE))
import rlnet
import rlfeat
import support11


class Residual:
    def __init__(self, weights, prior=3., sample=False, temp=1., seed=0):
        self.w = {k: np.asarray(v, np.float32) for k, v in weights.items()}
        self.prior, self.sample, self.temp = prior, sample, temp
        self.rng = np.random.default_rng(seed)

    def choose(self, x, mask, base, alive):
        logits, _ = rlnet.forward(self.w, x)
        logits = logits / self.temp
        logits[~mask] = -1e9
        rows = np.arange(len(base))
        logits[rows, base] += self.prior
        shifted = logits - logits.max(1, keepdims=True)
        prob = np.exp(shifted)
        prob /= prob.sum(1, keepdims=True)
        if self.sample:
            action = np.array([self.rng.choice(rlfeat.N_ACT, p=prob[i]) if alive[i] else 0 for i in rows], np.int64)
        else:
            action = logits.argmax(1).astype(np.int64)
            action[~alive] = 0
        logp = np.array([math.log(max(1e-9, prob[i, action[i]])) for i in rows])
        return action, logp, rlnet.value_of(self.w, x, alive.astype(np.float32))


class TeamPolicy:
    def __init__(self, variant):
        cfg = dict(prior='3', sample='off', temp='1', baseline='hold=on|p_f_len=64')
        name, parts = variant.split('|')[0], variant.split('|')[1:]
        for item in parts:
            key, value = item.split('=', 1)
            cfg[key] = value
        weights = np.load(STUDY / 'rl' / 'weights' / (name + '.npz'))
        self.residual = Residual(weights, float(cfg['prior']), cfg['sample'] == 'on', float(cfg['temp']), seed=0)
        self.inner = support11.TeamPolicy(cfg['baseline'])
        self.tracker = rlfeat.Tracker()
        self.telemetry = {}

    def act(self, payload, base_actions):
        state = payload['state']
        x, mask = rlfeat.features(state, self.tracker)
        orders = list(self.inner.act(payload, base_actions))
        alive = np.array([state['allies']['u%d' % i]['alive'] for i in range(5)])
        base = np.array([orders[i] if alive[i] else 0 for i in range(5)], np.int64)
        action, _, value = self.residual.choose(x, mask, base, alive)
        self.tracker.update(state)
        self.telemetry = dict(self.inner.telemetry, rl=dict(changed=[i for i in range(5) if alive[i] and action[i] != base[i]], value=value))
        return [int(a) for a in action]
