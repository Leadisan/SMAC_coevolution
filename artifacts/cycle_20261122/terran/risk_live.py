"""Trained risk-conditioned alternative from the first shared observable prefix."""
from pathlib import Path
import json, math
from collections import Counter
from statistics import median
from outcome_features import State
from switch_features import compact_state
from support_shot import TeamPolicy as Default
from crossfire import TeamPolicy as Crossfire
from medical_risk import TeamPolicy as Support


def score(models, state):
    probabilities = []
    for model in models.values():
        z = model['bias'] + sum(w * (x - mean) / scale for w, x, mean, scale in zip(model['slope'], state, model['center'], model['scale']))
        probabilities.append(1 / (1 + math.exp(-max(-60, min(60, z)))))
    return sum(probabilities) / len(probabilities)


class TeamPolicy:
    def __init__(self):
        path = Path(__file__).parent
        self.models = json.loads((path / 'outcome_model.json').read_text())['models']
        choices = list(json.loads((path / 'risk_gate_fit.json').read_text())['training'].values())
        self.name = Counter(c['arm'] for c in choices).most_common(1)[0][0]
        self.cut = median(c['cut'] for c in choices if c['arm'] == self.name)
        self.default = Default()
        self.alternative = {'crossfire':Crossfire, 'medical_risk':Support}[self.name]()
        self.state = State()
        self.committed = None

    def act(self, s, actions):
        if self.committed:
            return self.committed.act(s, actions)
        own, visible = compact_state(s)
        if not self.state.t and not any(u[0] == 54 for u in own.values()):
            self.committed = self.default
            return self.default.act(s, actions)
        z = self.state.update(own, visible)
        a, mode = self.default.act(s, actions.copy())
        b, alt_mode = self.alternative.act(s, actions.copy())
        if a == b:
            return a, mode
        p = score(self.models, z)
        if p <= self.cut:
            self.committed = self.alternative
            return b, f'risk_adopt_{p:.6f}/{alt_mode}'
        self.committed = self.default
        return a, f'risk_keep_{p:.6f}/{mode}'
