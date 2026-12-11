"""One common-anchor two-role experiment, with disjoint action ownership.

A retains the frozen feedback-guarded kite behavior: anchor actor membership is
fixed but each actor's reference target follows that branch's current BASE
attack assignment. B retains one fixed anchor actor and target, launched after
0/2/4 BASE steps. BASE and the executor use existing shared observations; this
experiment is not fully decentralized role coordination.
"""
from __future__ import annotations

import copy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from skill_evolution.round3 import runtime as old
from skill_evolution.behavior_repair.runtime import ProgressGuard, VERSION as GUARD_VERSION
from skill_evolution.timing_study.runtime import launch_plan

BASE, MODULE, ALLOCATOR = old.BASE, old.MODULE, old.ALLOCATOR
ex = old.executors
ARMS = ('skip', 'a', 'b0', 'b2', 'b4', 'ab0', 'ab2', 'ab4')
MAX_SLOTS = 4


def arm_spec(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return {'enabled_a': arm == 'a' or arm.startswith('ab'),
            'enabled_b': arm.startswith('b') or arm.startswith('ab'),
            'b_delay': int(arm[-1]) if arm not in ('skip', 'a') else None}


def _window(role, slot, controlled, before, after, original, facts, target=None):
    """Actions describe this role's processing stage, not both roles together."""
    changed = [f'u{i}' for i, (a, b) in enumerate(zip(before, after)) if a != b]
    if not set(changed) <= set(controlled):
        raise RuntimeError('Role modified an actor outside its anchor membership')
    return {'role': role, 'slot': slot, 'max_slots': MAX_SLOTS,
            'controlled_units': list(controlled), 'target': target,
            'baseline_actions': list(before), 'selected_actions': list(after),
            'original_baseline_actions': list(original), 'changed_units': changed,
            'execution_facts': copy.deepcopy(facts)}


class Manager:
    def __init__(self, *, arm, **kwargs):
        self.spec = arm_spec(arm)
        self.arm = arm
        self.manager = BASE(**kwargs)
        if (self.manager.race_profile != 'off' or self.manager.unit_value_params['mode'] != 'off'
                or self.manager._spatial_features_enabled()
                or {k for k,v in self.manager.combat_params.items() if v is True}
                != {'window_fire', 'range_preserving_move', 'target_scoring'}):
            raise ValueError('Collaboration runtime requires the frozen three-flag baseline')
        self.guard = ProgressGuard()
        self._reset_roles()

    def __getattr__(self, name):
        return getattr(self.manager, name)

    def _reset_roles(self):
        self.step_index = 0
        self.anchor = None
        self.a_plan = self.b_plan = None
        self.a_slots = self.b_slots = 0
        self.a_phase = self.b_phase = 'seeking_anchor'
        self._staged = None

    def reset(self):
        self.manager.reset()
        self.guard.reset()
        self._reset_roles()

    def commit_final_actions(self, final_actions):
        result = self.manager.commit_final_actions(final_actions)
        if self._staged is not None:
            staged = self._staged
            self.guard.commit(staged['state'], staged['moves'], staged['selected_actions'], final_actions)
            self._staged = None
        return result

    def step(self, payload, n_agents):
        if MODULE.allocate_adaptive_focus_fire is not ALLOCATOR:
            raise RuntimeError('Concurrent or nested allocator interception')
        state = payload['state']
        outcomes = self.guard.observe(state)
        memory_hash = old.p.digest({k:v for k,v in vars(self.manager).items() if k != 'stats'})
        input_hash = old.p.digest(payload)
        traces = []

        def allocate(current, n, **kwargs):
            baseline = ALLOCATOR(current, n, **kwargs)
            original = baseline['actions']
            result = baseline
            a_window = b_window = a_end = b_end = None
            anchor_now = False
            excluded = {}
            if self.anchor is None:
                a_candidate = ex.propose('cooldown_kite', current, baseline, kwargs)
                b_candidate = ex.propose('shot_commit', current, baseline, kwargs)
                if a_candidate['eligible'] and b_candidate['eligible']:
                    a_actors = a_candidate['plan']['controlled_units']
                    b_actor = b_candidate['plan']['controlled_units'][0]
                    if b_actor not in a_actors:
                        b_target = b_candidate['plan']['targets'][b_actor]
                        self.anchor = {
                            'step': self.step_index, 'game_loop': current['game_loop'],
                            'a_actors': list(a_actors),
                            'a_targets': copy.deepcopy(a_candidate['plan']['targets']),
                            'a_target_semantics': 'initial diagnostic targets only; A follows current BASE attack assignments',
                            'b_actor': b_actor, 'b_target': b_target,
                            'state_input_sha256': input_hash, 'memory_sha256': memory_hash,
                            'information_scope': 'Shared-observation BASE and executor; no decentralized coordination claim',
                        }
                        self.a_phase = 'running' if self.spec['enabled_a'] else 'skipped'
                        self.b_phase = 'waiting' if self.spec['enabled_b'] else 'skipped'
                        if self.spec['enabled_a']:
                            self.a_plan = copy.deepcopy(a_candidate['plan'])
                        anchor_now = True
            if self.a_phase == 'running':
                filtered, excluded = self.guard.filtered_state(current)
                proposal = ex.propose('cooldown_kite', filtered, baseline, kwargs, self.a_plan)
                if proposal['done']:
                    self.a_phase = 'completed' if self.a_slots else 'aborted'
                    a_end = {'reason': proposal['facts']['reason'], 'slots': self.a_slots,
                             'started': self.a_slots > 0, 'facts': proposal['facts']}
                    self.a_plan = None
                else:
                    self.a_plan = copy.deepcopy(proposal['plan'])
                    self.a_slots += 1
                    result = proposal['result']
                    a_window = _window('a', self.a_slots, self.anchor['a_actors'],
                        original, result['actions'], original, proposal['facts'])
                    if self.a_slots == MAX_SLOTS:
                        self.a_phase = 'completed'
                        a_end = {'reason': 'collaboration_slot_cap', 'slots': self.a_slots, 'started': True}
                        self.a_plan = None
            if self.b_phase == 'waiting':
                due = self.anchor['step'] + self.spec['b_delay']
                if self.step_index == due:
                    self.b_plan = launch_plan(current, self.anchor['b_actor'], self.anchor['b_target'])
                    self.b_phase = 'running'
                elif self.step_index > due:
                    raise RuntimeError('Missed B launch deadline')
            if self.b_phase == 'running':
                # B owns a disjoint actor, but refreshes shared role/budget
                # metadata on the already chosen A result before one commit.
                before_b = list(result['actions'])
                proposal = ex.propose('shot_commit', current, result, kwargs, self.b_plan)
                if proposal['done']:
                    self.b_phase = 'completed' if self.b_slots else 'aborted'
                    b_end = {'reason': proposal['facts']['reason'], 'slots': self.b_slots,
                             'started': self.b_slots > 0, 'facts': proposal['facts']}
                    self.b_plan = None
                else:
                    self.b_plan = copy.deepcopy(proposal['plan'])
                    self.b_slots += 1
                    result = proposal['result']
                    b_window = _window('b', self.b_slots, [self.anchor['b_actor']],
                        before_b, result['actions'], original, proposal['facts'], self.anchor['b_target'])
                    if self.b_slots == MAX_SLOTS:
                        self.b_phase = 'completed'
                        b_end = {'reason': 'collaboration_slot_cap', 'slots': self.b_slots, 'started': True}
                        self.b_plan = None
            if not old.legal(payload, result['actions'], n):
                raise RuntimeError('Illegal collaboration action')
            changed = [f'u{i}' for i,(a,b) in enumerate(zip(original, result['actions'])) if a != b]
            allowed = set(a_window['controlled_units'] if a_window else []) | set(b_window['controlled_units'] if b_window else [])
            if not set(changed) <= allowed:
                raise RuntimeError('Combined action escaped active role ownership')
            if a_window and b_window and set(a_window['controlled_units']) & set(b_window['controlled_units']):
                raise RuntimeError('Overlapping role control')
            traces.append({'version': 1, 'arm': self.arm, 'step': self.step_index, **self.spec,
                'anchor_now': anchor_now, 'anchor': copy.deepcopy(self.anchor),
                'a_phase': self.a_phase, 'b_phase': self.b_phase,
                'a_window': a_window, 'b_window': b_window, 'a_end': a_end, 'b_end': b_end,
                'baseline_actions': list(original), 'selected_actions': list(result['actions']),
                'changed_units': changed, 'memory_sha256': memory_hash, 'state_input_sha256': input_hash,
                'repair_guard': {'version': GUARD_VERSION, 'outcomes': outcomes,
                                 'blocked_until': copy.deepcopy(self.guard.blocked_until),
                                 'excluded_directions': copy.deepcopy(excluded)},
                'scope': 'One common anchor; at most one bounded A and B role invocation; failed and absent launches remain in terminal outcomes'})
            return result

        MODULE.allocate_adaptive_focus_fire = allocate
        try:
            actions, telemetry = self.manager.step(payload, n_agents)
        finally:
            MODULE.allocate_adaptive_focus_fire = ALLOCATOR
        if len(traces) != 1:
            raise RuntimeError('Expected one adaptive allocation')
        trace = traces[0]
        self._staged = {'state': copy.deepcopy(state),
            'moves': copy.deepcopy(trace['a_window']['execution_facts'].get('moves', {})) if trace['a_window'] else {},
            'selected_actions': list(actions)}
        telemetry['h2_collaboration'] = trace
        self.step_index += 1
        return actions, telemetry
