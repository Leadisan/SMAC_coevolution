"""One anchored shot-commit invocation: skip, now, or a fixed launch delay.

The trigger receives actor-local/masked features only. BASE, anchor detection,
target binding, and the frozen executor still use the existing shared-observation
controller; this is not a claim of fully decentralized execution.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from skill_evolution import pilot as p
from skill_evolution.round3 import executors as ex
from skill_evolution.round3 import runtime as previous

BASE, MODULE, ALLOCATOR = previous.BASE, previous.MODULE, previous.ALLOCATOR
ARMS = ('skip', 'now', 'd2', 'd4', 'selected')
DELAYS = {'skip': None, 'now': 0, 'd2': 2, 'd4': 4}
MAX_SLOTS = 4
FEATURES = ('own_hp_fraction', 'own_shield_fraction', 'own_cooldown_windows',
            'own_recent_loss_fraction', 'legal_target_count', 'legal_target_hp_min',
            'legal_target_hp_mean', 'bound_target_hp_fraction',
            'bound_target_distance', 'lower_hp_target_fraction', 'elapsed_steps')
FEATURE_SCOPE = ('Actor own state/history plus enemies in this actor legal attack menu; '
                 'shared-observation BASE/executor and anchor selection remain unchanged.')


def _health_fraction(unit):
    return (unit['health'] + unit['shield']) / max(1., unit['max_health'] + unit['max_shield'])


def local_features(payload, actor, target):
    """No other ally or non-attackable enemy contributes to trigger features."""
    state = payload['state']
    unit = state['allies'][actor]
    menu = payload['questions'][actor]['criteria']
    targets = [f'e{int(action)-6}' for action in menu if int(action) >= 6]
    targets = [enemy for enemy in targets if enemy in state['visible_enemies']
               and state['relations'].get(actor, {}).get(enemy, {}).get('smac_attack_available') is True]
    if target not in targets:
        raise ValueError('Bound target must be in actor legal attack menu at the common anchor')
    hp = [_health_fraction(state['visible_enemies'][enemy]) for enemy in targets]
    target_hp = _health_fraction(state['visible_enemies'][target])
    maximum = max(1., unit['max_health'] + unit['max_shield'])
    values = (
        _health_fraction(unit),
        unit['shield'] / max(1., unit['max_shield']),
        unit['weapon_cooldown_loops'] / state['step_mul'],
        (unit.get('health_lost_since_previous_decision', 0.)
         + unit.get('shield_lost_since_previous_decision', 0.)) / maximum,
        len(targets), min(hp), statistics.mean(hp), target_hp,
        state['relations'][actor][target]['distance'],
        sum(value < target_hp for value in hp) / len(hp),
        state['game_loop'] / state['step_mul'],
    )
    result = dict(zip(FEATURES, values))
    if not all(type(value) in (int, float) and math.isfinite(value) for value in result.values()):
        raise ValueError('Nonfinite timing features')
    return result


def launch_plan(state, actor, target):
    """Bind the original actor/target, without rerunning strategic entry rules.

    No attack has yet been submitted by this option. In particular, a cooldown
    restart caused by BASE during the waiting interval cannot end it at launch.
    Missing cooldown is left for the executor's explicit abort classification.
    """
    return {'candidate_id': 'shot_commit', 'controlled_units': [actor],
            'targets': {actor: target}, 'last_loop': state['game_loop'],
            'last_cooldown': state.get('allies', {}).get(actor, {}).get('weapon_cooldown_loops'),
            'last_submitted_attack': False}


class Manager:
    def __init__(self, *, arm, selector=None, **kwargs):
        if arm not in ARMS:
            raise ValueError(arm)
        if (arm == 'selected') != callable(selector):
            raise ValueError('Only selected arm requires a callable selector(features) -> None|0|2|4')
        self.manager = BASE(**kwargs)
        self.arm, self.selector = arm, selector
        if (self.manager.race_profile != 'off' or self.manager.unit_value_params['mode'] != 'off'
                or self.manager._spatial_features_enabled()
                or {k for k, v in self.manager.combat_params.items() if v is True}
                != {'window_fire', 'range_preserving_move', 'target_scoring'}):
            raise ValueError('Timing runtime requires the frozen three-flag baseline preset')
        self._reset_timing()

    def __getattr__(self, name):
        return getattr(self.manager, name)

    def _reset_timing(self):
        self.step_index = 0
        self.anchor = None
        self.chosen_delay = None
        self.plan = None
        self.slots = 0
        self.phase = 'seeking_anchor'
        self.end_reason = None

    def reset(self):
        self.manager.reset()
        self._reset_timing()

    def step(self, payload, n_agents):
        if MODULE.allocate_adaptive_focus_fire is not ALLOCATOR:
            raise RuntimeError('Concurrent or nested allocator interception')
        memory_hash = p.digest({k: v for k, v in vars(self.manager).items() if k != 'stats'})
        input_hash = p.digest(payload)
        traces = []

        def allocate(state, n, **kwargs):
            baseline = ALLOCATOR(state, n, **kwargs)
            selected, window, end, anchor_now = baseline, None, None, False
            if self.anchor is None:
                proposal = ex.propose('shot_commit', state, baseline, kwargs)
                if proposal['eligible']:
                    actor = proposal['plan']['controlled_units'][0]
                    target = proposal['plan']['targets'][actor]
                    feature = local_features(payload, actor, target)
                    self.anchor = {'step': self.step_index, 'game_loop': state['game_loop'],
                        'actor': actor, 'target': target, 'features': feature,
                        'local_feature_sha256': p.digest(feature), 'state_input_sha256': input_hash,
                        'memory_sha256': memory_hash, 'feature_scope': FEATURE_SCOPE}
                    decision = self.selector(copy.deepcopy(feature)) if self.arm == 'selected' else DELAYS[self.arm]
                    if decision is not None and (type(decision) is not int or decision not in (0, 2, 4)):
                        raise ValueError('selector must return None, 0, 2, or 4')
                    self.chosen_delay = decision
                    self.phase = 'skipped' if decision is None else 'waiting'
                    anchor_now = True
            if self.phase == 'waiting':
                due = self.anchor['step'] + self.chosen_delay
                if self.step_index == due:
                    self.plan = launch_plan(state, self.anchor['actor'], self.anchor['target'])
                    self.phase = 'running'
                elif self.step_index > due:
                    raise RuntimeError('Missed fixed launch deadline')
            if self.phase == 'running':
                proposal = ex.propose('shot_commit', state, baseline, kwargs, self.plan)
                if proposal['done']:
                    self.end_reason = proposal['facts']['reason']
                    self.phase = 'aborted' if self.slots == 0 else 'completed'
                    end = {'reason': self.end_reason, 'slots': self.slots,
                           'started': self.slots > 0, 'facts': proposal['facts']}
                    self.plan = None
                else:
                    selected = proposal['result']
                    self.plan = copy.deepcopy(proposal['plan'])
                    self.slots += 1
                    window = {'slot': self.slots, 'max_slots': MAX_SLOTS,
                        'controlled_units': [self.anchor['actor']], 'target': self.anchor['target'],
                        'baseline_actions': list(baseline['actions']),
                        'selected_actions': list(selected['actions']),
                        'changed_units': [f'u{i}' for i, (a, b) in enumerate(zip(baseline['actions'], selected['actions'])) if a != b],
                        'execution_facts': proposal['facts']}
                    if self.slots == MAX_SLOTS:
                        self.phase = 'completed'
                        self.end_reason = 'timing_slot_cap'
                        end = {'reason': self.end_reason, 'slots': self.slots, 'started': True}
                        self.plan = None
            if not previous.legal(payload, selected['actions'], n):
                raise RuntimeError('Illegal timing action')
            traces.append({'version': 1, 'arm': self.arm, 'step': self.step_index,
                'phase': self.phase, 'anchor_now': anchor_now, 'anchor': copy.deepcopy(self.anchor),
                'chosen_delay': self.chosen_delay, 'window': window, 'end': end,
                'baseline_actions': list(baseline['actions']), 'selected_actions': list(selected['actions']),
                'memory_sha256': memory_hash, 'state_input_sha256': input_hash,
                'outcome_scope': 'one anchored intent per episode; delay failures and absent launch remain in terminal outcomes'})
            return selected

        MODULE.allocate_adaptive_focus_fire = allocate
        try:
            actions, telemetry = self.manager.step(payload, n_agents)
        finally:
            MODULE.allocate_adaptive_focus_fire = ALLOCATOR
        if len(traces) != 1:
            raise RuntimeError('Expected one adaptive allocation')
        telemetry['h1_timing'] = traces[0]
        self.step_index += 1
        return actions, telemetry
