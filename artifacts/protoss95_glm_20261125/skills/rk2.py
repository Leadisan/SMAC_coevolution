"""Baseline deployment plus early kiting: a Stalker on reload that a visible Zealot is walking toward steps away.

variant = "<baseline settings>|rk=<on|off>|rk_dist=<D>|rk_motion=<on|off>|rk_zealot_only=<on|off>"
The rule differs from the rejected adjacent-dodge: it acts while the pursuer is still up to D away and only
while the Stalker cannot fire this beat, so it never costs a shot. Once ready, the baseline stops it to fire.
"""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import support16 as support11

RANGE = {73: .1, 74: 6., 4: 7.}
RADIUS = {73: .5, 74: .625, 4: 1.}


def parse(variant):
    own = dict(rk=False, rk_dist=4.5, rk_motion=True, rk_zealot_only=True)
    rest = []
    for item in variant.split('|'):
        key, _, value = item.partition('=')
        if key.startswith('rk'):
            own[key] = (value == 'on') if value in ('on', 'off') else float(value)
        else:
            rest.append(item)
    return '|'.join(rest), own


class TeamPolicy(support11.TeamPolicy):
    def __init__(self, variant):
        base, self.rk = parse(variant)
        super().__init__(base)
        self.previous = {}

    def pursuers(self, state, a, u):
        foes = state['visible_enemies']
        out = []
        for e, v in foes.items():
            if self.rk['rk_zealot_only'] and v['unit_type_id'] != 73:
                continue
            here, there = u['position'], v['position']
            if math.dist(here, there) > self.rk['rk_dist']:
                continue
            if self.rk['rk_motion']:
                old = self.previous.get(e)
                if old is None:
                    continue
                step = (there[0] - old[0], there[1] - old[1])
                to_us = (here[0] - old[0], here[1] - old[1])
                norm = math.hypot(*step) * math.hypot(*to_us)
                if norm < .01 or (step[0] * to_us[0] + step[1] * to_us[1]) / norm < .6:
                    continue
            out.append(e)
        return out

    def act(self, payload, base_actions):
        orders = list(super().act(payload, base_actions))
        state = payload['state']
        moved = []
        if self.rk['rk'] and self.telemetry.get('phase') == 'combat':
            live = state['allies']
            for a, u in live.items():
                if not u['alive'] or u['unit_type_id'] != 74 or u['weapon_cooldown_loops'] is None or u['weapon_cooldown_loops'] <= 8:
                    continue
                chasing = self.pursuers(state, a, u)
                if not chasing:
                    continue
                gap = lambda p: min(math.dist(p, state['visible_enemies'][e]['position']) for e in chasing)
                best = None
                for j, m in state['movement_candidates'][a].items():
                    p = m['destination']
                    if any(b != a and w['alive'] and math.dist(p, w['position']) < RADIUS[74] + RADIUS[w['unit_type_id']] + .1 for b, w in live.items()):
                        continue
                    if best is None or gap(p) > best[0]:
                        best = (gap(p), int(j))
                if best and best[0] > gap(u['position']) + .3:
                    orders[int(a[1:])] = best[1]
                    moved.append(a)
        self.previous = {e: v['position'] for e, v in state['visible_enemies'].items()}
        self.telemetry = dict(self.telemetry, kite=dict(moved=moved))
        return orders
