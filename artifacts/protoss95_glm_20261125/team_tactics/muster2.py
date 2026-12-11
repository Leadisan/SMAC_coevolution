"""Parameterised muster for scattered spawns, derived from team_tactics_20261119/rotation.py.

The decision flow is the original one; every tunable choice is a named parameter so
the study can vary one at a time. Parameters arrive through opening_config.CONFIG['muster'].
"""
import math
import statistics
import sys
from pathlib import Path

SKILLS = Path(__file__).resolve().parents[2] / 'SMAC_skills/skills'
if str(SKILLS) not in sys.path:
    sys.path.insert(0, str(SKILLS))
from current.skills.movement_scoring import predicted_move

DEFAULT = dict(skip=0, anchor='rear2', shift=0., layout='legacy', spacing=1.35, wait=8, contact=2,
               close=1.35, enroute='close', max_age=30)


class TeamPolicy:
    def __init__(self, variant):
        import opening_config
        if variant != 'rally_volley':
            raise ValueError(variant)
        self.cfg = dict(DEFAULT, **opening_config.CONFIG.get('muster', {}))
        self.phase = 'start'
        self.age = 0
        self.slots = {}
        self.ready_age = 0
        self.anchor = None

    def initial_orders(self, state, allies):
        cfg = self.cfg
        if cfg['skip']:
            self.phase = 'combat'
            return
        positions = {k: u['position'] for k, u in allies.items()}
        extent = max(math.dist(a, b) for a in positions.values() for b in positions.values())
        if extent <= 6:
            self.phase = 'combat'
            return
        center_x, center_y = state.get('search_location') or (16., 16.)
        xs = [p[0] for p in positions.values()]
        ys = [p[1] for p in positions.values()]
        toward_center = 1 if center_x >= statistics.median(xs) else -1
        if cfg['anchor'] == 'rear2':
            x = sorted(xs, reverse=toward_center < 0)[1]
        elif cfg['anchor'] == 'median':
            x = statistics.median(xs)
        elif cfg['anchor'] == 'rearmost':
            x = min(xs) if toward_center > 0 else max(xs)
        else:
            x = sum(xs) / len(xs)
        self.anchor = [x, statistics.median(ys)]
        foes = state['visible_enemies']
        if cfg['shift'] > 0 and foes:
            fx = sum(f['position'][0] for f in foes.values()) / len(foes)
            fy = sum(f['position'][1] for f in foes.values()) / len(foes)
            dx, dy = self.anchor[0] - fx, self.anchor[1] - fy
            length = max(.001, math.hypot(dx, dy))
            self.anchor = [self.anchor[0] + cfg['shift'] * dx / length, self.anchor[1] + cfg['shift'] * dy / length]
        ax = max(2.0, min(30.0, self.anchor[0]))
        ay = max(2.5, min(29.5, self.anchor[1]))
        self.anchor = (ax, ay)
        melee = sorted((k for k, u in allies.items() if u['unit_type_id'] == 73), key=lambda k: positions[k][1])
        ranged = sorted((k for k, u in allies.items() if u['unit_type_id'] != 73), key=lambda k: positions[k][1])
        gap = cfg['spacing']
        if cfg['layout'] == 'legacy':
            for n, k in enumerate(melee):
                self.slots[k] = (ax + toward_center * 1.15, ay + (n - (len(melee) - 1) / 2) * gap)
            for n, k in enumerate(ranged):
                self.slots[k] = (ax - toward_center * .8, ay + (n - (len(ranged) - 1) / 2) * gap)
        elif cfg['layout'] == 'compact':
            for n, k in enumerate(melee):
                self.slots[k] = (ax + toward_center * .8, ay + (n - (len(melee) - 1) / 2) * .9)
            for n, k in enumerate(ranged):
                self.slots[k] = (ax - toward_center * .5, ay + (n - (len(ranged) - 1) / 2) * .9)
        else:  # 'cluster': everyone on the anchor; collision pushes them apart
            for k in allies:
                self.slots[k] = (ax, ay)
        self.phase = 'muster'

    def act(self, payload, base_actions):
        state = payload['state']
        cfg = self.cfg
        orders = list(base_actions)
        live = {k: u for k, u in state['allies'].items() if u['alive']}
        if self.phase == 'start':
            self.initial_orders(state, live)
        if self.phase == 'combat':
            return orders
        self.age += 1
        distance = {k: math.dist(u['position'], self.slots[k]) for k, u in live.items()}
        gathered = sum(v <= 3.4 for v in distance.values())
        ready = gathered >= min(4, len(live)) and max(distance.values(), default=0) <= 7
        self.ready_age = self.ready_age + 1 if ready else 0
        attackable = {k: [e for e, rel in state['relations'][k].items() if rel['smac_attack_available']] for k in live}
        near_contact = sum(bool(v) for v in attackable.values())
        if ready and (near_contact >= cfg['contact'] or self.ready_age >= cfg['wait']) or self.age > cfg['max_age'] or len(live) < 3:
            self.phase = 'combat'
            return orders
        for k, u in live.items():
            i = int(k[1:])
            close = distance[k] <= cfg['close']
            can_shoot = attackable[k] and u['weapon_cooldown_loops'] <= state['step_mul']
            fires = cfg['enroute'] == 'always' or (cfg['enroute'] == 'close' and close)
            if can_shoot and fires:
                if orders[i] not in [6 + int(e[1:]) for e in attackable[k]]:
                    enemy = min(attackable[k], key=lambda e: (state['visible_enemies'][e]['effective_health'], state['relations'][k][e]['distance']))
                    orders[i] = 6 + int(enemy[1:])
                continue
            if close:
                orders[i] = 1
                continue
            options = [(distance[k], 1)]
            for a in state['movement_candidates'][k]:
                a = int(a)
                dest = predicted_move(state, k, a)['destination']
                options.append((math.dist(dest, self.slots[k]), a))
            orders[i] = min(options)[1]
        return orders
