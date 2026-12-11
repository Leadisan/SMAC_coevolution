"""Local attack override, applied before the existing manager commits history.

This module neither calls SC2 nor owns duration. The caller must keep the
initial controlled set fixed, enforce its step budget, and restore any temporary
allocator binding. All inputs are treated as immutable.
"""
from __future__ import annotations

import copy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from skill_evolution import pilot

FOCUS = pilot.skill_runtime._load_module('skills.focus_fire')
REQUIRED_FLAGS = ('window_fire', 'range_preserving_move', 'target_scoring')
UNSUPPORTED_FLAGS = (
    'coordinated_approach', 'safe_reentry', 'accurate_damage', 'critical_escape',
    'planned_reentry', 'engagement_commitment', 'approach_progress_guard',
    'combat_positioning', 'enable_combat_positioning', 'enable_regroup',
    'enable_cohesive_search', 'auto_spatial_dispatch', 'disable_retreat',
    'disable_all_in',
)
FOCUS_PARAMETERS = ('window_fire', 'target_scoring', 'window_tolerance', 'accurate_damage')
DIAGNOSTICS = (
    'movement_diagnostics', 'safe_reentry_diagnostics',
    'critical_escape_diagnostics', 'planned_reentry_diagnostics',
    'approach_diagnostics', 'engagement_diagnostics',
)


def _actor_order(actor):
    return int(actor[1:])


def _check_preset(parameters, result):
    missing = [key for key in REQUIRED_FLAGS if parameters.get(key) is not True]
    incompatible = [key for key in UNSUPPORTED_FLAGS if parameters.get(key)]
    incompatible += [key for key in (
        'approach_state_updates', 'engagement_state_updates', 'unit_value_diagnostics',
        'race_memory', 'race_telemetry',
    ) if result.get(key)]
    incompatible += [key for key in result
                     if key.endswith('_enabled') and result[key]
                     and key[:-8] not in REQUIRED_FLAGS]
    if missing or incompatible:
        raise ValueError(f'unsupported local override preset: missing={missing}, '
                         f'incompatible={sorted(set(incompatible))}')


def _budgets(state, assignments, parameters):
    """Recompute this observation's budget from actually submitted attacks."""
    predicted = {enemy: 0.0 for enemy in state['visible_enemies']}
    immediate = dict(predicted)
    window_only = dict(predicted)
    unknown = {}
    for actor, enemy in assignments.items():
        relation = state.get('relations', {}).get(actor, {}).get(enemy, {})
        if not relation.get('smac_attack_available'):
            raise ValueError(f'illegal assigned attack: {actor} -> {enemy}')
        if FOCUS._countable(state, actor, enemy, relation, parameters):
            amount = FOCUS.expected_damage(state, actor, enemy, parameters)
            if amount is None:
                unknown[actor] = enemy
                continue
            predicted[enemy] += amount
            if state['allies'][actor]['weapon_ready']:
                immediate[enemy] += amount
            else:
                window_only[enemy] += amount
    return predicted, immediate, window_only, unknown


def local_result(state, result, *, unit_states, parameters, previous_assignments,
                 controlled_units):
    """Replace only controlled, currently retreating units' legal attacks.

    Uncontrolled units retain their exact action and assignment. Their original
    attack budget is reserved first; controlled units fill remaining target
    budgets in existing FocusFire target order, then use its overflow rule.
    The returned roles and counters' inputs describe the executed proposal.
    The caller must separately enforce race_profile='off', unit-value/spatial
    modes off, the native Protoss protocol and a single-threaded manager step.
    """
    _check_preset(parameters, result)
    modified = copy.deepcopy(result)
    controlled = sorted(set(controlled_units), key=_actor_order)
    focus_params = {key: parameters[key] for key in FOCUS_PARAMETERS if key in parameters}
    details = {
        'controlled_units': controlled,
        'changed_units': [],
        'baseline_actions': list(result['actions']),
        'selected_actions': list(result['actions']),
        'target_assignments': copy.deepcopy(result['attack_assignments']),
        'baseline_diagnostics': {key: copy.deepcopy(result.get(key, {}))
                                 for key in DIAGNOSTICS},
        'baseline_retreat_units': list(result['retreat_units']),
        'budget_basis': 'current_observation_actual_fixed_attack_assignments',
        'budget_is_prediction': True,
    }
    eligible = [actor for actor in controlled
                if actor in result['retreat_units']
                and actor in state['allies'] and state['allies'][actor]['alive']
                and 0 <= _actor_order(actor) < len(result['actions'])
                and any(enemy in state['visible_enemies']
                        and relation.get('smac_attack_available')
                        for enemy, relation in state.get('relations', {}).get(actor, {}).items())]
    details['eligible_units'] = eligible
    if not eligible:
        return modified, details

    for actor, enemy in result['attack_assignments'].items():
        if result['actions'][_actor_order(actor)] != 6 + int(enemy[1:]):
            raise ValueError(f'baseline assignment does not match action for {actor}')
    # Ranking sees only units that will attack; another retreating unit cannot
    # contribute imaginary firepower to the target-order calculation.
    participants = sorted(set(result['attack_assignments']) | set(eligible), key=_actor_order)
    ranking_state = {**state,
                     'allies': {a: state['allies'][a] for a in participants},
                     'relations': {a: state.get('relations', {}).get(a, {}) for a in participants}}
    prior = {a: target for a, target in (previous_assignments or {}).items() if a in participants}
    targets = FOCUS.target_priority(ranking_state, previous_assignments=prior,
                                    parameters=focus_params)
    predicted, _, _, _ = _budgets(state, result['attack_assignments'], focus_params)
    details['reserved_damage'] = dict(predicted)
    details['target_priority'] = list(targets)
    overflow = {}
    for actor in eligible:
        legal = [enemy for enemy in targets
                 if state.get('relations', {}).get(actor, {}).get(enemy, {}).get('smac_attack_available')]
        if not legal:
            continue
        available = [enemy for enemy in legal
                     if predicted[enemy] < FOCUS.effective_health(state['visible_enemies'][enemy])]
        target = (available or legal)[0]
        if not available:
            overflow[actor] = target
        action = 6 + int(target[1:])
        if action == result['actions'][_actor_order(actor)]:
            continue
        modified['actions'][_actor_order(actor)] = action
        modified['roles'][actor] = 'all_in_attack' if modified['all_in'] else 'attack'
        modified['attack_assignments'][actor] = target
        modified['retreat_units'].remove(actor)
        modified['retreat_actions'].pop(actor, None)
        modified['retreat_reasons'].pop(actor, None)
        modified['reentry_decisions'].pop(actor, None)
        for key in DIAGNOSTICS:
            modified.get(key, {}).pop(actor, None)
        details['changed_units'].append(actor)
        relation = state['relations'][actor][target]
        if FOCUS._countable(state, actor, target, relation, focus_params):
            amount = FOCUS.expected_damage(state, actor, target, focus_params)
            if amount is not None:
                predicted[target] += amount

    if not details['changed_units']:
        return modified, details
    modified['attack_units'] = sorted(
        (a for a, role in modified['roles'].items() if role in ('attack', 'all_in_attack')),
        key=_actor_order)
    modified['phase'] = ('all_in' if modified['all_in'] else
                         ('mixed' if modified['retreat_units'] else 'engage'))
    modified['reengaged'] = sorted(
        (a for a in modified['attack_units']
         if (unit_states or {}).get(a, {}).get('role') in ('retreat', 'recover')),
        key=_actor_order)
    predicted, immediate, window_only, unknown = _budgets(
        state, modified['attack_assignments'], focus_params)
    for key, amounts in (('predicted_damage', predicted), ('immediate_damage', immediate),
                         ('window_only_damage', window_only)):
        modified[key] = {enemy: round(value, 2) for enemy, value in amounts.items()}
    modified['estimated_overkill'] = {
        enemy: round(max(0.0, amount - FOCUS.effective_health(state['visible_enemies'][enemy])), 2)
        for enemy, amount in predicted.items()}
    modified['focus_fire_terminated'] = None
    details.update(selected_actions=list(modified['actions']),
                   target_assignments=copy.deepcopy(modified['attack_assignments']),
                   overflow_attackers=overflow, unknown_damage_attackers=unknown,
                   predicted_damage=copy.deepcopy(modified['predicted_damage']))
    return modified, details
