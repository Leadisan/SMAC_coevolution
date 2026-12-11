"""Protoss 5v5 group positioning, restricted to scattered openings with allied Colossi."""
import importlib.util
import math
from itertools import combinations
from pathlib import Path

INCUMBENT = Path(__file__).resolve().parents[1] / 'team_tactics_20261119'
VARIANTS = ('giant_screen', 'beam_spacing')


def source(stem):
    spec = importlib.util.spec_from_file_location('team_opt_formation_' + stem, INCUMBENT / (stem + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


baseline = source('split_muster')
opening = source('rotation')
combat = source('policy')


class GiantScreen(opening.TeamPolicy):
    def initial_orders(self, state, allies):
        super().initial_orders(state, allies)
        if self.phase != 'muster':
            return
        giants = [k for k, u in allies.items() if combat.species(u) == 'colossus']
        # Use the Colossus closest to the original staging point, avoiding a
        # march towards an isolated, more distant Colossus in multi-Colossus teams.
        key = min(giants, key=lambda k: math.dist(allies[k]['position'], self.anchor))
        gx, gy = allies[key]['position']
        bx, by = self.anchor
        ax = min(28.5, max(3., bx + .45 * (gx - bx)))
        ay = min(27.5, max(4.5, by + .65 * (gy - by)))
        self.anchor = (ax, ay)
        center = state.get('search_location') or (16., 16.)
        front = 1 if center[0] >= ax else -1
        for kind, depth, spacing in [('zealot', 2.3, 2.1), ('stalker', .2, 2.3), ('colossus', -1.7, 2.8)]:
            members = sorted((k for k,u in allies.items() if combat.species(u)==kind),
                             key=lambda k: allies[k]['position'][1])
            for rank, k in enumerate(members):
                y = ay + (rank - (len(members) - 1) / 2) * spacing
                self.slots[k] = (ax + front * depth, max(1.5, min(30.5, y)))


def overlapping_beam_risk(point, mates, colossi):
    """Visible enemy Colossi can aim at any teammate; orientations are unknown."""
    risk = 0.
    for enemy in colossi:
        ex, ey = enemy['position']
        dx, dy = point[0] - ex, point[1] - ey
        distance = math.hypot(dx, dy)
        if distance > 9. or distance < .01:
            continue
        # An uncalibrated rectangular coverage proxy, like the incumbent's
        # outward coverage score. It is not an expected damage estimate.
        reach_weight = min(1., 9. - distance)
        for mate in mates:
            mx, my = mate[0] - point[0], mate[1] - point[1]
            along = abs(mx*dx + my*dy) / distance
            transverse = abs(my*dx - mx*dy) / distance
            risk += reach_weight * max(0., 1. - along / 1.55) * max(0., 1. - transverse / 2.7)
    return risk


def spaced_orders(state, orders):
    colossi = [e for e in state['visible_enemies'].values() if combat.species(e) == 'colossus']
    if not colossi:
        return orders
    result = list(orders)
    positions = {k:u['position'] for k,u in state['allies'].items() if u['alive']}
    for k,u in state['allies'].items():
        if k not in positions:
            continue
        index = int(k[1:])
        action = orders[index]
        # Ready attackers keep their incumbent order. During cooldown keep
        # the incumbent target reachable from the proposed new position.
        if action < 6 or u['weapon_cooldown_loops'] <= state['step_mul'] + 3:
            continue
        target = 'e' + str(action - 6)
        reach = combat.engagement_reach(state, k, target)
        if reach is None:
            continue
        mates = [xy for other,xy in positions.items() if other != k]
        origin = positions[k]
        best = overlapping_beam_risk(origin, mates, colossi)
        if best <= .35:
            continue
        target_xy = state['visible_enemies'][target]['position']
        chosen_position = origin
        for move in state['movement_candidates'][k]:
            move = int(move)
            dest = combat.predicted_move(state, k, move)['destination']
            if math.dist(dest, target_xy) > reach-.1:
                continue
            # Do not exchange beam separation for stepping noticeably closer
            # to any visible enemy Colossus.
            if any(math.dist(dest,e['position'])+.6 < math.dist(origin,e['position']) for e in colossi):
                continue
            cost = .35 + overlapping_beam_risk(dest, mates, colossi)
            if cost < best:
                best, result[index], chosen_position = cost, move, dest
        positions[k] = chosen_position
    return result


class TeamPolicy:
    def __init__(self, variant):
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.incumbent = baseline.TeamPolicy('split_muster')
        self.active = None
        self.telemetry = {}

    def act(self, payload, base_actions):
        state = payload['state']
        if self.active is None:
            allies = [u for u in state['allies'].values() if u['alive']]
            diameter = max((math.dist(a['position'],b['position']) for a,b in combinations(allies,2)), default=0.)
            self.active = diameter>6 and any(combat.species(u)=='colossus' for u in allies)
            if self.active:
                self.opening = GiantScreen('rally_volley') if self.variant=='giant_screen' else opening.TeamPolicy('rally_volley')
                self.fight = combat.TeamPolicy('contact')
        if not self.active:
            orders = self.incumbent.act(payload, base_actions)
            self.telemetry = self.incumbent.telemetry
            return orders
        orders = self.opening.act(payload, base_actions)
        self.telemetry = {'controller':self.variant, 'phase':self.opening.phase}
        if self.opening.phase!='combat':
            return orders
        orders = self.fight.act(payload, base_actions)
        return spaced_orders(state, orders) if self.variant=='beam_spacing' else orders
