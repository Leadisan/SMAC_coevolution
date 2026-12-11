"""Two Protoss options: help an isolated ally at spawn, or coordinate early attacks on a Colossus."""
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'artifacts/races_20261121/specialist'))
from giant_cover_switch import TeamPolicy as Incumbent
from micro import reach, tools


def armed(s, a, e):
    row = s['relations'][a][e]
    return row['smac_attack_available'] and row['in_weapon_range']


def near(p, q):
    return math.dist(p, q)


def step_toward(s, a, goal, live, enemies, risk_weight):
    actor = live[a]
    def cost(p):
        pressure = sum(max(0, reach(e, actor) + .7 - near(p, e['position'])) for e in enemies)
        overlap = sum(max(0, actor['radius'] + peer['radius'] - near(p, peer['position'])) for b, peer in live.items() if b != a)
        return near(p, goal) + risk_weight * pressure + overlap * .65
    options = [(cost(actor['position']) - .15, 1)]
    options.extend((cost(p), k) for k, p in tools.destinations(s, a))
    return min(options)[1]


class TeamPolicy:
    def __init__(self, variant):
        self.incumbent = Incumbent('giant_cover_switch')
        self.variant = variant
        self.step = 0
        self.charge = None
        self.helpers = []
        self.target = None
        self.deadline = 0
        self.telemetry = {}

    def act(self, payload, base):
        old = self.incumbent.act(payload, base)
        self.step += 1
        s = payload['state']
        live = {a: u for a, u in s['allies'].items() if u['alive']}
        foes = s['visible_enemies']
        self.telemetry = {}
        if self.variant == 'isolated_meet':
            return self.meet(s, old, live, foes)
        return self.giant(s, old, live, foes)

    def meet(self, s, old, live, foes):
        if self.step == 1:
            peers = {a: sorted((near(u['position'], v['position']), b) for b, v in live.items() if a != b) for a, u in live.items()}
            a = max(live, key=lambda a: peers[a][0][0])
            if peers[a][0][0] < 7 or sum(v['unit_type_id'] == 74 for v in live.values()) < 2:
                return old
            self.charge = a
            self.helpers = [b for _, b in peers[a][:2]]
        if self.step > 16 or self.charge not in live or any(b not in live for b in self.helpers):
            return old
        a = self.charge
        hero = live[a]
        p = hero['position']
        if all(near(p, live[b]['position']) < 5.7 for b in self.helpers):
            self.charge = None
            return old
        middle = tuple(sum(live[b]['position'][i] for b in self.helpers) / 2 for i in (0, 1))
        # Meet halfway by moving both helpers; the other two retain the existing plan.
        q = tuple(p[i] * .45 + middle[i] * .55 for i in (0, 1))
        out = old.copy()
        for b in [a, *self.helpers]:
            u = live[b]
            if u['weapon_cooldown_loops'] <= 7 and any(armed(s, b, e) for e in foes):
                continue
            out[int(b[1:])] = step_toward(s, b, q, live, foes.values(), .45 if b == a else .09)
        self.telemetry = {'phase': 'paired_meet', 'protected': a, 'helpers': self.helpers, 'events': [i for i in range(5) if out[i] != old[i]]}
        return out

    def giant(self, s, old, live, foes):
        if not 2 <= len(live) <= 4:
            return old
        giants = [e for e, v in foes.items() if v['unit_type_id'] == 4]
        choices = []
        for e in giants:
            v = foes[e]
            risk = sum(s['relations'][a][e]['in_enemy_weapon_range'] is True for a in live)
            shooters = [a for a, u in live.items() if armed(s, a, e)]
            if risk < 1 or len(shooters) < 2:
                continue
            choices.append((len(shooters), risk, -v['effective_health'], e, shooters))
        if not choices:
            self.target = None
            return old
        _, _, _, e, shooters = max(choices)
        out = old.copy()
        projected = {}
        for a, u in live.items():
            j = old[int(a[1:])] - 6
            key = f'e{j}'
            if key in foes and u['weapon_cooldown_loops'] <= 7 and armed(s, a, key):
                hit = 15 if u['unit_type_id'] == 73 else (17 if u['unit_type_id'] == 74 else 24)
                projected[key] = projected.get(key, 0) + hit
        for a in shooters:
            i = int(a[1:])
            orig = f'e{old[i]-6}'
            if orig in foes and foes[orig]['effective_health'] <= projected.get(orig, 0) + 1:
                continue
            out[i] = 6 + int(e[1:])
        self.telemetry = {'phase': 'giant_debt', 'giant': e, 'shooters': shooters, 'events': [i for i in range(5) if old[i] != out[i]]}
        return out
