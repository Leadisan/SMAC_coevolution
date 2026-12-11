"""Public-observation, race-specific 1-friendly/1-visible-enemy execution in SMACv2."""
import json
import math
from pathlib import Path


def opportunity(state):
    live = [(a, u) for a, u in state['allies'].items() if u['alive']]
    enemies = list(state['visible_enemies'].items())
    if len(live) == len(enemies) == 1:
        (actor, unit), (target, enemy) = live[0], enemies[0]
        return actor, unit, target, enemy


class SoloSkill:
    def __init__(self, selection=None):
        if selection is None:
            path = Path(__file__).with_name('selected.json')
            selection = json.loads(path.read_text())['accepted'] if path.is_file() else {}
        self.selection = selection
        self.observation = None

    def act(self, payload, base_actions):
        state = payload['state']
        context = opportunity(state)
        self.observation = None
        if context is None:
            return base_actions
        actor, unit, target, enemy = context
        pair = f"{unit['unit_type_id']}-{enemy['unit_type_id']}"
        mode = self.selection.get(pair, self.selection.get('*', 'baseline'))
        index = int(actor[1:])
        original = base_actions[index]
        relation = state['relations'][actor][target]
        distance = relation['distance']
        hit = 6 + int(target[1:])
        attackable = relation['smac_attack_available']
        cd = unit['weapon_cooldown_loops']
        moves = []
        for action, item in state['movement_candidates'][actor].items():
            # Raw SMAC move destinations can be farther than one decision's travel.
            dx, dy = (b-a for a,b in zip(unit['position'], item['destination']))
            length = math.hypot(dx, dy)
            if not length:
                continue
            profiles = state['unit_type_profiles'][str(unit['unit_type_id'])]
            # SC2 data movement_speed is per 16 loops. At step_mul=8 one can traverse half.
            stride = min(length, profiles['movement_speed_native'] * state['step_mul'] / 16)
            point = [unit['position'][0] + dx*stride/length, unit['position'][1] + dy*stride/length]
            moves.append((math.dist(point, enemy['position']), int(action)))
        action = original
        if mode == 'press':
            if attackable:
                action = hit
            elif moves and min(moves)[0] < distance:
                action = min(moves)[1]
        elif mode == 'hold':
            action = hit if attackable else 1
        elif mode == 'kite':
            # Retreat during the part of a cooldown long enough for a full movement decision.
            # If the route cannot keep next fire reachable, retain attack/approach.
            native = relation['native_weapon_range']
            reach = min(relation['smac_attack_distance_limit'], native + unit['radius'] + enemy['radius']) if native is not None else 0
            options = [m for m in moves if distance+.05 < m[0] <= reach+.01]
            if cd > state['step_mul'] and options and unit['unit_type_id'] in (4, 74):
                action = max(options)[1]
            elif attackable:
                action = hit
            elif moves and min(moves)[0] < distance:
                action = min(moves)[1]
        elif mode != 'baseline':
            raise ValueError(mode)
        self.observation = dict(actor=actor,target=target,pair=pair,mode=mode,cd=cd,distance=distance,
            attackable=attackable,in_range=relation['in_weapon_range'],incoming=relation['in_enemy_weapon_range'],
            own=unit['effective_health'],foe=enemy['effective_health'],old=original,new=action)
        result = base_actions.copy()
        result[index] = action
        return result
