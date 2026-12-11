"""Round 2 runtime: bounded global/local commitments, no upstream edits."""
from __future__ import annotations
import copy
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pilot as p
from executors import local_result
from features import extract, TRAIN_FEATURES

CANDIDATES = {
    'local1': {'scope': 'local', 'duration': 1},
    'local2': {'scope': 'local', 'duration': 2},
    'global1': {'scope': 'global', 'duration': 1},
    'global2': {'scope': 'global', 'duration': 2},
}
BASE = p.BASE_MANAGER
MODULE = sys.modules[BASE.__module__]
ORIGINAL_ALLOCATOR = MODULE.allocate_adaptive_focus_fire


def features_complete(features):
    return all(isinstance(features.get(name), (int,float)) and math.isfinite(features[name])
               and features.get(name + '_missing_fraction', 0) == 0
               for name in TRAIN_FEATURES)


def memory_hash(manager):
    return p.digest({k: v for k, v in vars(manager).items() if k != 'stats'})


def legal(payload, actions, n):
    if not isinstance(actions, list) or len(actions) != n:
        return False
    for i, a in enumerate(actions):
        if type(a) is not int:
            return False
        q = payload['questions'].get(f'u{i}')
        if not (str(a) in q['criteria'] if q else a == 0):
            return False
    return True


def local_step(before, payload, n, controlled):
    """Intercept pure allocator output before the manager commits histories."""
    candidate = copy.deepcopy(before)
    captured = []
    if MODULE.allocate_adaptive_focus_fire is not ORIGINAL_ALLOCATOR:
        raise RuntimeError('Nested/concurrent allocator wrapping is unsupported')
    def patched(state, n_agents, **kwargs):
        result = ORIGINAL_ALLOCATOR(state, n_agents, **kwargs)
        modified, details = local_result(state, result,
            unit_states=kwargs.get('unit_states'), parameters=kwargs.get('parameters'),
            previous_assignments=kwargs.get('previous_attack_assignments'), controlled_units=controlled)
        captured.append(details)
        return modified
    MODULE.allocate_adaptive_focus_fire = patched
    try:
        actions, telemetry = candidate.step(payload, n)
    finally:
        MODULE.allocate_adaptive_focus_fire = ORIGINAL_ALLOCATOR
    if len(captured) != 1:
        raise RuntimeError('Expected one adaptive allocation per local decision')
    if not legal(payload, actions, n):
        raise RuntimeError('Local executor produced an illegal action')
    return candidate, actions, telemetry, captured[0]


class Manager:
    def __init__(self, *, arm, candidate_id=None, model=None, **kwargs):
        self.manager = BASE(**kwargs)
        self.arm, self.candidate_id, self.model = arm, candidate_id, model
        assert self.manager.race_profile == 'off'
        assert self.manager.unit_value_params['mode'] == 'off'
        assert not self.manager._spatial_features_enabled()
        expected = {'window_fire','range_preserving_move','target_scoring'}
        assert {k for k,v in self.manager.combat_params.items() if v is True} == expected
        self.used = False
        self.window_id = None
        self.window_index = 0
        self.controlled = []

    def __getattr__(self, name):
        return getattr(self.manager, name)

    def reset(self):
        self.manager.reset()
        self.used = False
        self.window_id = None
        self.window_index = 0
        self.controlled = []

    def finish_window_step(self, actions, telemetry, baseline_actions):
        spec = CANDIDATES[self.window_id]
        self.window_index += 1
        window = {'candidate_id': self.window_id, **spec, 'step_index': self.window_index,
                  'controlled_units': list(self.controlled), 'baseline_actions': baseline_actions,
                  'selected_actions': actions}
        if self.window_index >= spec['duration'] or not self.manager.active:
            if spec['scope'] == 'global' and self.manager.active:
                self.manager._terminate('round2_window_completed')
                telemetry['termination_reason'] = 'round2_window_completed'
            self.window_id = None
        return window

    def step(self, payload, n_agents):
        before = self.manager
        base = copy.deepcopy(before)
        # The baseline preview during global commitment resumes adaptive control
        # on the actually visited state. It never becomes executed history.
        if self.window_id and CANDIDATES[self.window_id]['scope'] == 'global':
            base.select('adaptive_focus_fire', posture='balanced')
        actions, telemetry = base.step(payload, n_agents)
        baseline_actions = list(actions)
        event, window = None, None
        if self.window_id:
            cid = self.window_id
            if CANDIDATES[cid]['scope'] == 'local':
                chosen, actions, telemetry, details = local_step(before, payload, n_agents, self.controlled)
                telemetry['local_execution'] = details
            else:
                chosen = copy.deepcopy(before)
                actions, telemetry = chosen.step(payload, n_agents)
            self.manager = chosen
            window = self.finish_window_step(actions, telemetry, baseline_actions)
        elif not self.used and telemetry.get('retreat_units') and payload['state']['visible_enemies']:
            local, la, lt, details = local_step(before, payload, n_agents, telemetry['retreat_units'])
            controlled = [f'u{i}' for i,(a,b) in enumerate(zip(actions,la)) if a != b]
            global_manager = copy.deepcopy(before)
            global_manager.select('focus_fire_budget', posture='balanced')
            ga, gt = global_manager.step(payload, n_agents)
            if controlled and legal(payload, ga, n_agents) and ga != actions:
                candidates = {}
                for cid,spec in CANDIDATES.items():
                    proposed = la if spec['scope']=='local' else ga
                    candidates[cid] = {'actions': proposed,
                        'features': extract(payload, actions, telemetry, proposed, controlled, n_agents)}
                selected = self.arm if self.arm in CANDIDATES else 'BASE'
                prediction = None
                incomplete = False
                if self.arm == 'model':
                    x = candidates[self.candidate_id]['features']
                    incomplete = not features_complete(x)
                    if not incomplete:
                        prediction = p.predict(self.model['tree'], x)
                        selected = self.candidate_id if prediction > 0 else 'BASE'
                event = {'candidates': candidates, 'controlled_units': controlled,
                         'memory_sha256': memory_hash(before), 'selected': selected,
                         'predicted_gain_win': prediction, 'base_retreat_units': telemetry['retreat_units'],
                         'missing_feature_fallback': incomplete}
                self.used = True
                if selected != 'BASE':
                    self.window_id, self.window_index, self.controlled = selected, 0, controlled
                    if CANDIDATES[selected]['scope'] == 'local':
                        self.manager, actions, telemetry = local, la, lt
                        telemetry['local_execution'] = details
                    else:
                        self.manager, actions, telemetry = global_manager, ga, gt
                    window = self.finish_window_step(actions, telemetry, baseline_actions)
                else:
                    self.manager = base
            else:
                self.manager = base
        else:
            self.manager = base
        if not legal(payload, actions, n_agents):
            raise RuntimeError('Final round2 actions are illegal')
        telemetry['round2_router'] = {'opportunity': event, 'window': window,
                                      'opportunity_consumed': self.used}
        return actions, telemetry
