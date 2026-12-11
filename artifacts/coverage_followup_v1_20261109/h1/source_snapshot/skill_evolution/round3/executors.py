"""Three distinct pure proposals, committed before adaptive manager history.

The wrapper owns the maximum number of environment steps. A returned plan is
prospective execution memory and must be retained only when this proposal is
actually selected. No input is mutated; no environment or hidden state is read.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from skill_evolution import pilot
from skill_evolution.round2 import executors as previous

FOCUS = previous.FOCUS
MOVEMENT = pilot.skill_runtime._load_module('skills.movement_scoring')
CANDIDATES = ('cooldown_kite', 'shot_commit', 'precision_volley')


def _order(actor):
    return int(actor[1:])


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _native_legal(state, actor, target):
    relation = state.get('relations', {}).get(actor, {}).get(target, {})
    return (target in state['visible_enemies']
            and relation.get('smac_attack_available') is True
            and relation.get('in_weapon_range') is True)


def _new_plan(cid, actors, targets=None):
    return {'candidate_id': cid, 'controlled_units': sorted(actors, key=_order),
            'targets': dict(targets or {})}


def _finish(cid, state, baseline, result, plan, facts, *, done, initial):
    changed = [f'u{i}' for i, (old, new) in enumerate(zip(baseline['actions'], result['actions']))
               if old != new]
    if plan is not None and not set(changed).issubset(plan['controlled_units']):
        raise AssertionError('proposal changed an actor outside its fixed plan')
    facts.update(candidate_id=cid, baseline_actions=list(baseline['actions']),
                 selected_actions=list(result['actions']),
                 baseline_retreat_units=list(baseline['retreat_units']),
                 target_assignments=copy.deepcopy(result['attack_assignments']),
                 budget_is_prediction=True)
    return {'result': result, 'plan': plan, 'changed_units': changed, 'facts': facts,
            'done': bool(done), 'eligible': bool(changed) if initial else not done}


def _refresh(state, result, kwargs, *, accurate=False):
    """Keep the normal manager's role transitions and fire counters coherent."""
    roles = result['roles']
    result['attack_units'] = sorted((a for a, r in roles.items()
                                     if r in ('attack', 'all_in_attack')), key=_order)
    result['retreat_units'] = sorted((a for a, r in roles.items() if r == 'retreat'), key=_order)
    result['support_units'] = sorted((a for a, r in roles.items() if r == 'support'), key=_order)
    result['phase'] = ('all_in' if result['all_in'] else
                       ('mixed' if result['retreat_units'] else 'engage'))
    histories = kwargs.get('unit_states') or {}
    result['reengaged'] = sorted((a for a in result['attack_units']
                                 if histories.get(a, {}).get('role') in ('retreat', 'recover')),
                                key=_order)
    params = {**kwargs['parameters'], 'accurate_damage': accurate}
    predicted, immediate, window, unknown = previous._budgets(state, result['attack_assignments'], params)
    for field, amounts in (('predicted_damage', predicted), ('immediate_damage', immediate),
                           ('window_only_damage', window)):
        result[field] = {e: round(value, 2) for e, value in amounts.items()}
    result['estimated_overkill'] = {
        e: round(max(0.0, amount - FOCUS.effective_health(state['visible_enemies'][e])), 2)
        for e, amount in predicted.items()}
    result['focus_fire_terminated'] = (None if result['attack_assignments'] else
                                      ('no_legal_attacks' if state['visible_enemies'] else 'no_visible_targets'))
    return unknown


def _clear_actor_diagnostics(result, actor):
    for field in previous.DIAGNOSTICS:
        result.get(field, {}).pop(actor, None)


def _attack(state, result, actor, target):
    result['actions'][_order(actor)] = 6 + int(target[1:])
    result['roles'][actor] = 'all_in_attack' if result['all_in'] else 'attack'
    result['attack_assignments'][actor] = target
    result['retreat_actions'].pop(actor, None)
    result['retreat_reasons'].pop(actor, None)
    result['reentry_decisions'].pop(actor, None)
    _clear_actor_diagnostics(result, actor)


def _residual_target(state, baseline, kwargs, actor):
    participants = sorted(set(baseline['attack_assignments']) | {actor}, key=_order)
    restricted = {**state, 'allies': {a: state['allies'][a] for a in participants},
                  'relations': {a: state.get('relations', {}).get(a, {}) for a in participants}}
    prior = {a: t for a, t in (kwargs.get('previous_attack_assignments') or {}).items()
             if a in participants}
    ordered = FOCUS.target_priority(restricted, previous_assignments=prior, parameters=kwargs['parameters'])
    legal = [e for e in ordered if _native_legal(state, actor, e)]
    if not legal:
        return None, {}
    reserved, _, _, _ = previous._budgets(state, baseline['attack_assignments'], kwargs['parameters'])
    available = [e for e in legal if reserved[e] < FOCUS.effective_health(state['visible_enemies'][e])]
    return (available or legal)[0], reserved


def _kite(state, baseline, kwargs, plan):
    initial = plan is None
    result, facts = copy.deepcopy(baseline), {'reason': 'no_eligible_kite', 'moves': {}}
    active = (sorted(baseline['attack_assignments'], key=_order) if initial
              else list(plan['controlled_units']))
    params = kwargs['parameters']
    selected = {}
    if not baseline['all_in']:
        for actor in active:
            target = baseline['attack_assignments'].get(actor)
            unit = state['allies'].get(actor, {})
            cooldown = unit.get('weapon_cooldown_loops')
            relation = state.get('relations', {}).get(actor, {}).get(target, {})
            native_range = relation.get('native_weapon_range')
            history = (kwargs.get('unit_states') or {}).get(actor, {})
            if (target is None or not unit.get('alive') or not _finite(cooldown)
                    or cooldown <= state['step_mul'] or not _finite(native_range) or native_range <= 1.5
                    or not _native_legal(state, actor, target)
                    or history.get('retreat_steps', 0) >= params.get('max_retreat_steps', 2)):
                continue
            move, reason, diagnostic = MOVEMENT.select_movement(
                state, actor, target, 'tactical',
                previous_action=(kwargs.get('move_history') or {}).get(actor), parameters=params)
            if move is None:
                continue
            destination = MOVEMENT.predicted_move(state, actor, move)['destination']
            reach = MOVEMENT.engagement_reach(state, actor, target)
            before = MOVEMENT.threat_count(state, actor, unit['position'], params)
            after = MOVEMENT.threat_count(state, actor, destination, params)
            if (reach is None or math.dist(destination, state['visible_enemies'][target]['position']) > reach
                    or after >= before):
                continue
            selected[actor] = target
            result['actions'][_order(actor)] = int(move)
            result['roles'][actor] = 'retreat'
            result['attack_assignments'].pop(actor, None)
            result['retreat_actions'][actor] = int(move)
            result['retreat_reasons'][actor] = 'cooldown_kite;strictly_lower_visible_threat;retains_target_reach'
            result['reentry_decisions'].pop(actor, None)
            _clear_actor_diagnostics(result, actor)
            result['movement_diagnostics'][actor] = {
                **diagnostic, 'movement_mode': 'tactical', 'reason': reason,
                'proposed_action': int(move), 'selected_action': int(move),
                'retreat_accepted': True, 'retreat_value_reason': 'cooldown_kite'}
            facts['moves'][actor] = {'target': target, 'cooldown_loops': cooldown,
                                    'threat_before': before, 'threat_after': after,
                                    'predicted_destination': destination, 'engagement_reach': reach}
    if selected:
        facts['reason'] = 'cooldown_kite'
        _refresh(state, result, kwargs)
        if initial:
            plan = _new_plan('cooldown_kite', selected, selected)
    return _finish('cooldown_kite', state, baseline, result, plan, facts,
                   done=not selected, initial=initial)


def _shot(state, baseline, kwargs, plan):
    initial = plan is None
    result, facts = copy.deepcopy(baseline), {'reason': 'no_eligible_commit',
        'shot_proxy': False, 'shot_proxy_meaning': 'observed cooldown restart; not a hit or damage attribution'}
    actor = target = None
    if initial:
        for candidate in sorted(baseline['retreat_units'], key=_order):
            unit = state['allies'].get(candidate, {})
            cooldown = unit.get('weapon_cooldown_loops')
            maximum = max(1.0, unit.get('max_health', 0) + unit.get('max_shield', 0))
            ratio = (unit.get('health', 0) + unit.get('shield', 0)) / maximum
            if (not unit.get('alive') or ratio < .30 or not _finite(cooldown)
                    or not state['step_mul'] < cooldown <= 3 * state['step_mul']):
                continue
            chosen, reserved = _residual_target(state, baseline, kwargs, candidate)
            if chosen is not None:
                actor, target = candidate, chosen
                plan = _new_plan('shot_commit', [actor], {actor: target})
                facts.update(initial_health_fraction=ratio, reserved_damage=reserved)
                break
        if actor is None:
            return _finish('shot_commit', state, baseline, result, plan, facts, done=True, initial=True)
    else:
        actor = plan['controlled_units'][0]
        target = plan['targets'][actor]
    unit = state['allies'].get(actor, {})
    cooldown = unit.get('weapon_cooldown_loops')
    reason = None
    if not unit.get('alive'):
        reason = 'actor_dead'
    elif not _finite(cooldown):
        reason = 'missing_cooldown'
    elif not initial:
        elapsed = state['game_loop'] - plan['last_loop']
        if elapsed < 0 or elapsed > 2 * state['step_mul']:
            reason = 'observation_timeline_gap'
        elif (elapsed > 0 and plan.get('last_submitted_attack')
              and cooldown > max(0.0, plan['last_cooldown'] - elapsed) + .5):
            facts['shot_proxy'] = True
            reason = 'observed_cooldown_restart'
    if reason is None and not _native_legal(state, actor, target):
        reason = 'target_no_longer_visible_legal_or_in_range'
    facts.update(actor=actor, target=target, cooldown_loops=cooldown)
    if reason is not None:
        facts['reason'] = reason
        return _finish('shot_commit', state, baseline, result, plan, facts, done=True, initial=initial)
    action = 6 + int(target[1:])
    if result['actions'][_order(actor)] != action:
        _attack(state, result, actor, target)
        _refresh(state, result, kwargs)
    plan.update(last_loop=state['game_loop'], last_cooldown=float(cooldown), last_submitted_attack=True)
    facts['reason'] = 'fixed_target_until_cooldown_restart'
    return _finish('shot_commit', state, baseline, result, plan, facts, done=False, initial=initial)


def _precision(state, baseline, kwargs, plan):
    initial = plan is None
    result, facts = copy.deepcopy(baseline), {'reason': 'no_attack_assignment_disagreement'}
    attacking = set(baseline['attack_assignments'])
    if not initial and attacking - set(plan['controlled_units']):
        facts.update(reason='new_attacker_outside_initial_scope',
                     new_attackers=sorted(attacking - set(plan['controlled_units']), key=_order))
        return _finish('precision_volley', state, baseline, result, plan, facts, done=True, initial=False)
    if not attacking:
        facts['reason'] = 'no_current_attackers'
        return _finish('precision_volley', state, baseline, result, plan, facts, done=True, initial=initial)
    ordered = sorted(attacking, key=_order)
    restricted = {**state, 'allies': {a: state['allies'][a] for a in ordered},
                  'relations': {a: state.get('relations', {}).get(a, {}) for a in ordered}}
    prior = {a: t for a, t in (kwargs.get('previous_attack_assignments') or {}).items() if a in attacking}
    precise = FOCUS.allocate_focus_fire(restricted, len(result['actions']),
        previous_assignments=prior, parameters={**kwargs['parameters'], 'accurate_damage': True})
    if set(precise['assignments']) != attacking:
        raise ValueError('precision allocation unexpectedly lost an existing legal attacker')
    for actor in ordered:
        result['actions'][_order(actor)] = precise['actions'][_order(actor)]
        result['attack_assignments'][actor] = precise['assignments'][actor]
    changed = result['actions'] != baseline['actions']
    if not changed:
        return _finish('precision_volley', state, baseline, copy.deepcopy(baseline), plan, facts,
                       done=True, initial=initial)
    if initial:
        plan = _new_plan('precision_volley', ordered, precise['assignments'])
    facts.update(reason='precision_current_attack_group',
                 damage_model=copy.deepcopy(precise.get('damage_model', {})),
                 unknown_damage_attackers=copy.deepcopy(precise.get('unknown_damage_attackers', {})))
    result['damage_model'] = copy.deepcopy(precise.get('damage_model', {}))
    result['accurate_damage_enabled'] = True
    _refresh(state, result, kwargs, accurate=True)
    return _finish('precision_volley', state, baseline, result, plan, facts, done=False, initial=initial)


def propose(cid, state, baseline_result, kwargs, plan=None):
    """Return a bounded-scope proposal without mutating its source snapshot.

    ``kwargs`` are the current adaptive allocator keyword arguments. Baseline
    results must use the frozen three-flag round2 preset. For active plans the
    caller enforces its environment-step cap; a shot plan may legitimately
    continue with zero action changes while waiting for its observation event.
    """
    if cid not in CANDIDATES:
        raise ValueError(f'unknown candidate: {cid}')
    previous._check_preset(kwargs['parameters'], baseline_result)
    if plan is not None:
        if plan.get('candidate_id') != cid or not plan.get('controlled_units'):
            raise ValueError('active plan must match the candidate and retain a nonempty actor set')
        plan = copy.deepcopy(plan)
    return {'cooldown_kite': _kite, 'shot_commit': _shot,
            'precision_volley': _precision}[cid](state, baseline_result, kwargs, plan)
