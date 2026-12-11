"""The current best deployment with a few commands replaced at one beat of a given game.

variant = name of a script file under trials/scripts/. The file maps "<split>/<scene>" to
{"beat": t, "cmd": {"u4": action, ...}}. Everything else, before and after beat t, is the
frozen deployment (support.TeamPolicy('hold=on'), i.e. arm hold_combat). The runner must
call bind(split, scene) once per game; branchrun.py does.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import support


def legal(state, unit, action):
    if action == 1:
        return True
    if 2 <= action <= 5:
        return str(action) in state['movement_candidates'][unit]
    return bool(state['relations'][unit].get('e' + str(action - 6), {}).get('smac_attack_available'))


class TeamPolicy:
    def __init__(self, variant):
        self.path = ROOT / 'artifacts/protoss95_glm_20261125/trials/scripts' / (variant + '.json')
        raw = self.path.read_bytes()
        self.table = json.loads(raw)
        self.sha = hashlib.sha256(raw).hexdigest()
        self.inner = support.TeamPolicy('hold=on')
        self.key = None
        self.script = None
        self.step = 0
        self.applied = []
        self.telemetry = {}

    def bind(self, split, scene):
        self.key = '%s/%03d' % (split, scene)
        self.script = self.table.get(self.key) or self.table.get('%s/%d' % (split, scene))

    def act(self, payload, base_actions):
        self.step += 1
        orders = self.inner.act(payload, base_actions)
        state = payload['state']
        if self.script and self.step == self.script['beat']:
            for unit, action in self.script['cmd'].items():
                if unit not in state['allies'] or not state['allies'][unit]['alive']:
                    continue
                ok = legal(state, unit, action)
                self.applied.append(dict(unit=unit, old=orders[int(unit[1:])], new=action if ok else None))
                if ok:
                    orders[int(unit[1:])] = action
        self.telemetry = dict(self.inner.telemetry, script=dict(key=self.key, sha=self.sha[:12], step=self.step,
                                                                beat=self.script['beat'] if self.script else None,
                                                                applied=self.applied))
        return orders
