"""Residual combat policy (second version) for whole-game evaluation.

variant = "<arm>/<snapshot>|feat=<memless|hist|histshuf>|prior=<p>|sample=<on|off>". With sample=off every unit
takes the highest-scoring legal action after the fixed prior is added to the baseline's command.
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY / 'rl'))
sys.path.insert(0, str(HERE))
import rlnet2
import rlfeat2
import support11


class TeamPolicy:
    def __init__(self, variant):
        cfg = dict(prior='4.2', sample='off', feat='memless')
        head, *rest = variant.split('|')
        cfg['arm'], cfg['snapshot'] = head.split('/')      # "<arm>/<snapshot>|feat=...|prior=...|sample=..."
        for item in rest:
            key, _, value = item.partition('=')
            cfg[key] = value
        with np.load(STUDY / 'rl' / 'runs' / cfg['arm'] / 'weights' / (cfg['snapshot'] + '.npz')) as data:
            self.w = {k: np.asarray(data[k], np.float32) for k in data.files}
        self.prior, self.sample, self.feat = float(cfg['prior']), cfg['sample'] == 'on', cfg['feat']
        self.rng = np.random.default_rng(0)
        self.inner = support11.TeamPolicy('hold=on|p_f_len=64')
        self.tracker = rlfeat2.Tracker()
        self.telemetry = {}

    def act(self, payload, base_actions):
        state = payload['state']
        orders = list(self.inner.act(payload, base_actions))
        obs = rlfeat2.from_payload(state, orders)
        x, alive, compact = rlfeat2.features(obs, orders, self.tracker, self.feat)
        logits, _ = rlnet2.forward(self.w, x)
        logits = logits.copy()
        for i in range(5):
            logits[i, ~obs['legal']['u%d' % i]] = -1e9
        logits[np.arange(5), np.array(orders)] += self.prior
        shifted = logits - logits.max(1, keepdims=True)
        prob = np.exp(shifted)
        prob /= prob.sum(1, keepdims=True)
        action = (np.array([self.rng.choice(rlfeat2.N_ACT, p=prob[i]) if alive[i] else 0 for i in range(5)]) if self.sample
                  else logits.argmax(1))
        action[~alive] = 0
        self.tracker.update(obs, compact)
        # every deviation from the baseline's own command: [unit, baseline action, action taken]
        self.telemetry = dict(self.inner.telemetry, rl=dict(changed=[[i, orders[i], int(action[i])] for i in range(5) if alive[i] and int(action[i]) != orders[i]]))
        return [int(a) for a in action]
