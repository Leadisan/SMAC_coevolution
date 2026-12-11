"""Pure, legal-observation features for bounded local Skill interventions.

Only the supplied current observation, proposed actions and baseline preview
are read. No outcomes, scenario IDs, hidden enemies or future frames are used.
Threat counts and fire budgets remain heuristic predictions, not damage facts.
"""
from __future__ import annotations

import math
import statistics


# Retain the first study's feature names and numerical definitions for audit.
BASE_FEATURES = (
    'alive_fraction', 'visible_per_alive', 'mean_ally_hp', 'min_ally_hp',
    'mean_enemy_hp', 'min_enemy_hp', 'visible_hp_ratio', 'low_ally_fraction',
    'ready_fraction', 'available_attack_fraction', 'recent_ally_loss',
    'retreat_fraction', 'base_attack_fraction', 'candidate_attack_fraction',
    'changed_fraction', 'ranged_fraction', 'team_spread', 'elapsed_steps',
)
AFFECTED_FEATURES = (
    'affected_hp_min', 'cooldown_windows_mean', 'is_stalker_fraction',
    'candidate_target_distance_mean', 'threat_reduction_mean', 'target_hp_min',
    'focus_existing_damage_ratio', 'affected_recent_loss_mean',
)
MISSING_FEATURES = tuple(name + '_missing_fraction' for name in AFFECTED_FEATURES)
FEATURE_NAMES = BASE_FEATURES + AFFECTED_FEATURES + MISSING_FEATURES

# Keep the learned search space small; the remaining fields are diagnostics.
TRAIN_FEATURES = (
    'affected_hp_min', 'cooldown_windows_mean', 'is_stalker_fraction',
    'threat_reduction_mean', 'candidate_target_distance_mean',
    'mean_ally_hp', 'team_spread', 'visible_hp_ratio',
)


def _number(value):
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


def _hp_ratio(unit):
    values = [_number(unit.get(key)) for key in
              ('health', 'shield', 'max_health', 'max_shield')]
    if any(value is None for value in values):
        return None
    health, shield, max_health, max_shield = values
    return (health + shield) / max(1.0, max_health + max_shield)


def _base_features(payload, baseline, candidate, telemetry, n_agents):
    state = payload['state']
    allies = [u for u in state['allies'].values() if u['alive']]
    enemies = list(state['visible_enemies'].values())
    if not allies or not enemies:
        raise ValueError('Features require living allies and visible enemies.')
    ah, eh = list(map(_hp_ratio, allies)), list(map(_hp_ratio, enemies))
    if any(value is None for value in ah + eh):
        raise ValueError('The base observation must include unit health maxima.')
    n = len(allies)
    ax = statistics.mean(u['position'][0] for u in allies)
    ay = statistics.mean(u['position'][1] for u in allies)
    values = (
        n / n_agents, len(enemies) / n, statistics.mean(ah), min(ah),
        statistics.mean(eh), min(eh),
        min(10, sum(u['effective_health'] for u in allies) /
            max(1, sum(u['effective_health'] for u in enemies))),
        sum(v < .3 for v in ah) / n,
        sum(u['weapon_ready'] for u in allies) / n,
        sum(any(int(a) >= 6 for a in q['criteria'])
            for q in payload['questions'].values()) / n,
        sum(u['health_lost_since_previous_decision'] +
            u['shield_lost_since_previous_decision'] for u in allies) /
        max(1, sum(u['max_health'] + u['max_shield'] for u in allies)),
        len(telemetry.get('retreat_units', [])) / n,
        sum(a >= 6 for a in baseline) / n,
        sum(a >= 6 for a in candidate) / n,
        sum(a != b for a, b in zip(baseline, candidate)) / n,
        sum(u['unit_type_id'] != 73 for u in allies) / n,
        statistics.mean(math.hypot(u['position'][0] - ax,
                                   u['position'][1] - ay) for u in allies) / 32,
        state['game_loop'] / state['step_mul'],
    )
    return dict(zip(BASE_FEATURES, values))


def extract(payload, baseline_actions, baseline_telemetry, candidate_actions,
            controlled_units, n_agents):
    """Return a fixed finite scalar dictionary without mutating its inputs.

    ``controlled_units`` is the actor-ID collection fixed for this candidate.
    HP fields are effective-health fractions; distance is in SC2 world units.
    Cooldown is divided by actual ``step_mul``, without fire-model tolerance.
    Existing damage is the baseline's predicted current-window budget divided
    by the candidate target's current effective health (capped at 10).

    Each affected feature averages its available actor values (HP uses min).
    Unavailable values are omitted, with 0 when none are available, and an
    explicit missing fraction. In particular, absent threat diagnostics never
    assert that a retreat provides no safety improvement. The fixed training
    list intentionally excludes missing indicators: train only fully observed
    eligible examples, or explicitly audit missingness before interpreting a
    learned threshold on a zero-filled feature.
    """
    if n_agents <= 0 or any(len(actions) != n_agents
                            for actions in (baseline_actions, candidate_actions)):
        raise ValueError('Action arrays must match a positive n_agents.')
    controlled = tuple(sorted(set(controlled_units)))
    if not controlled:
        raise ValueError('A local candidate must control at least one unit.')
    state = payload['state']
    step_mul = _number(state.get('step_mul'))
    if step_mul is None or step_mul <= 0:
        raise ValueError('step_mul must be finite and positive.')
    result = _base_features(payload, baseline_actions, candidate_actions,
                            baseline_telemetry, n_agents)
    samples = {name: [] for name in AFFECTED_FEATURES}
    for actor in controlled:
        unit = state['allies'].get(actor)
        if not actor.startswith('u') or not actor[1:].isdigit():
            raise ValueError(f'Invalid controlled actor ID: {actor!r}')
        index = int(actor[1:])
        if unit is None or not unit.get('alive') or index >= n_agents:
            raise ValueError(f'Controlled actor must be alive and indexed: {actor!r}')

        def add(name, value):
            value = _number(value)
            if value is not None:
                samples[name].append(value)

        add('affected_hp_min', _hp_ratio(unit))
        cooldown = _number(unit.get('weapon_cooldown_loops'))
        add('cooldown_windows_mean', cooldown / step_mul
            if cooldown is not None else None)
        unit_type = _number(unit.get('unit_type_id'))
        add('is_stalker_fraction', float(unit_type == 74)
            if unit_type is not None else None)
        loss = [_number(unit.get(key)) for key in
                ('health_lost_since_previous_decision',
                 'shield_lost_since_previous_decision', 'max_health', 'max_shield')]
        add('affected_recent_loss_mean', (loss[0] + loss[1]) /
            max(1.0, loss[2] + loss[3]) if all(v is not None for v in loss) else None)

        action = candidate_actions[index]
        target_id = f'e{action - 6}' if isinstance(action, int) and action >= 6 else None
        target = state['visible_enemies'].get(target_id)
        relation = state.get('relations', {}).get(actor, {}).get(target_id, {})
        if target is not None:
            add('candidate_target_distance_mean', relation.get('distance'))
            add('target_hp_min', _hp_ratio(target))
            budget = baseline_telemetry.get('predicted_damage')
            damage = _number(budget.get(target_id)) if isinstance(budget, dict) else None
            health = _number(target.get('effective_health'))
            add('focus_existing_damage_ratio', min(10.0, damage / max(1.0, health))
                if damage is not None and health is not None else None)

        movement = baseline_telemetry.get('movement_diagnostics', {}).get(actor, {})
        # These counts describe the scorer's predicted endpoint, not the full
        # movement command destination. Accept them only for the selected move.
        proposed = movement.get('proposed_action', movement.get('selected_action'))
        baseline_action = baseline_actions[index]
        if (actor in baseline_telemetry.get('retreat_units', ())
                and baseline_action in (2, 3, 4, 5) and proposed == baseline_action):
            before = _number(movement.get('standing_threat_count'))
            after = _number(movement.get('selected_threat_count'))
            add('threat_reduction_mean', before - after
                if before is not None and after is not None else None)

    for name, values in samples.items():
        reducer = min if name in ('affected_hp_min', 'target_hp_min') else statistics.mean
        result[name] = reducer(values) if values else 0.0
        result[name + '_missing_fraction'] = 1.0 - len(values) / len(controlled)
    if set(result) != set(FEATURE_NAMES) or not all(math.isfinite(v) for v in result.values()):
        raise ValueError('Feature schema or finite-value invariant failed.')
    return result
