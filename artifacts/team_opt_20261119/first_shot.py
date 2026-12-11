"""Compare one Colossus firing opportunity with the existing muster order."""
from copy import copy
import importlib.util
import math
from pathlib import Path

PREVIOUS = Path(__file__).resolve().parents[1] / 'team_tactics_20261119'
spec = importlib.util.spec_from_file_location('frozen_split_muster', PREVIOUS / 'split_muster.py')
split_muster = importlib.util.module_from_spec(spec)
spec.loader.exec_module(split_muster)


def has_front_support(state, owner, target):
    giant = state['allies'][owner]
    enemy = state['visible_enemies'][target]
    gap = math.dist(giant['position'], enemy['position'])
    return any(
        key != owner and ally['alive'] and ally['unit_type_id'] != 4
        and math.dist(ally['position'], giant['position']) <= 6.
        and math.dist(ally['position'], enemy['position']) < gap
        for key, ally in state['allies'].items()
    )


class TeamPolicy:
    def __init__(self, variant):
        if variant not in ('first_shot', 'covered_shot', 'forced_case'):
            raise ValueError(variant)
        self.original = split_muster.TeamPolicy('split_muster')
        self.variant = variant
        self.seen = set()
        self.step = 0
        self.forced = None
        self.changes = 0
        self.telemetry = {}

    def act(self, payload, base_actions):
        self.step += 1
        orders = self.original.act(payload, base_actions)
        branch = self.original.telemetry['controller']
        self.telemetry = dict(controller=branch, changed_owner=None, total=self.changes)
        if branch != 'muster_contact' or self.original.controller.muster.phase != 'muster':
            return orders
        state = payload['state']
        candidates = []
        for key, unit in sorted(state['allies'].items()):
            if not unit['alive'] or unit['unit_type_id'] != 4 or unit['weapon_cooldown_loops'] > state['step_mul']:
                continue
            if not any(r['smac_attack_available'] for r in state['relations'][key].values()):
                continue
            first = key not in self.seen
            self.seen.add(key)
            if self.variant == 'first_shot' and not first:
                continue
            if self.variant == 'forced_case' and self.forced != (self.step, key):
                continue
            if orders[int(key[1:])] < 6:
                candidates.append(key)
        if not candidates:
            return orders
        # The contact controller stores only a variant and its last focus tag.
        # Preview its normal joint choice without advancing the baseline's memory.
        preview = copy(self.original.controller.combat)
        attacks = preview.act(payload, base_actions)
        for key in candidates:
            i = int(key[1:])
            attack = attacks[i]
            target = f'e{attack-6}'
            assert attack >= 6 and state['relations'][key][target]['smac_attack_available']
            support = has_front_support(state,key,target)
            if self.variant == 'covered_shot' and not support:
                continue
            prior = orders[i]
            orders[i] = attack
            self.changes += 1
            self.telemetry = dict(controller=branch, changed_owner=key, target=target, prior=prior,
                                  front_support=support, total=self.changes)
            break
        return orders
