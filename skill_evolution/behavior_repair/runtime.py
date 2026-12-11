"""Versioned no-progress feedback for the frozen cooldown-kite executor.

Only candidate movement menus are filtered. BASE and other Skills are unchanged.
Learning from an attempted move requires commit_final_actions(), a matching SC2
accepted response, and the immediately following observation. No preview state
or estimated destination is treated as an actual execution result.
"""
from __future__ import annotations

import copy
import math

from skill_evolution.round3 import runtime as old

VERSION = 'kite-observed-progress-v1'
PROGRESS_EPSILON = 0.05
# Detection at loop L suppresses the failed direction at L,L+S,L+2S,L+3S.
# Four steps cover an active-window exit followed by the two-BASE-step gap.
BLOCK_STEPS = 4
ORIGINAL_PROPOSE = old.executors.propose


class ProgressGuard:
    def __init__(self):
        self.reset()

    def reset(self):
        self.pending = {}
        self.blocked_until = {}
        self.last_observation_loop = None
        self.last_commit_loop = None

    def snapshot(self):
        return {'pending': copy.deepcopy(self.pending),
                'blocked_until': copy.deepcopy(self.blocked_until),
                'last_observation_loop': self.last_observation_loop,
                'last_commit_loop': self.last_commit_loop}

    def observe(self, state):
        loop, step_mul = state['game_loop'], state['step_mul']
        events = []
        if self.last_observation_loop is not None and loop < self.last_observation_loop:
            self.reset()
            events.append({'status': 'unknown_clock_reversed_state_cleared'})
        self.last_observation_loop = loop
        live = {a for a, u in state['allies'].items() if u.get('alive')}
        for actor in list(self.blocked_until):
            self.blocked_until[actor] = {action: expiry for action, expiry in self.blocked_until[actor].items()
                                         if expiry > loop and actor in live}
            if not self.blocked_until[actor]:
                del self.blocked_until[actor]
        feedback = state.get('last_action_result') or {}
        for actor, record in list(self.pending.items()):
            # A repeated same-frame observation supplies no new outcome.
            if loop == record['loop']:
                continue
            del self.pending[actor]
            event = {'actor': actor, 'action': record['action'],
                     'from_loop': record['loop'], 'to_loop': loop}
            own = state['allies'].get(actor)
            if own is None or not own.get('alive'):
                event['status'] = 'unknown_actor_missing_or_dead'
            elif loop - record['loop'] != record['step_mul'] or step_mul != record['step_mul']:
                event['status'] = 'unknown_nonadjacent_observation'
            else:
                response = feedback.get('actors', {}).get(actor, {})
                matches = (feedback.get('from_game_loop') == record['loop']
                           and feedback.get('to_game_loop') == loop
                           and feedback.get('response_mapping') == 'exact'
                           and response.get('requested_action_id') == str(record['action'])
                           and response.get('submission') == 'accepted'
                           and (response.get('command') or {}).get('kind') == 'move')
                if not matches:
                    event['status'] = 'unknown_unconfirmed_command'
                else:
                    delta = [b-a for a,b in zip(record['origin'], own['position'])]
                    vector = [b-a for a,b in zip(record['origin'], record['predicted_destination'])]
                    norm = math.hypot(*vector)
                    if norm <= 0 or not all(math.isfinite(v) for v in delta + vector):
                        event['status'] = 'unknown_invalid_geometry'
                    else:
                        projection = sum(a*b for a,b in zip(delta,vector))/norm
                        event.update(displacement=math.hypot(*delta),
                                     forward_projection=projection,
                                     observation_errors=copy.deepcopy(response.get('observation_errors', [])))
                        if projection <= PROGRESS_EPSILON:
                            until = loop + BLOCK_STEPS * step_mul
                            self.blocked_until.setdefault(actor, {})[str(record['action'])] = until
                            event.update(status='observed_no_progress', blocked_until_loop=until)
                        else:
                            event['status'] = 'observed_progress'
            events.append(event)
        return events

    def filtered_state(self, state):
        excluded = {}
        menus = state.get('movement_candidates', {})
        filtered = dict(menus)
        for actor, actions in self.blocked_until.items():
            blocked = [a for a in menus.get(actor, {}) if a in actions]
            if blocked:
                excluded[actor] = sorted(blocked, key=int)
                filtered[actor] = {a: value for a, value in menus[actor].items() if a not in actions}
        return ({**state, 'movement_candidates': filtered} if excluded else state), excluded

    def commit(self, state, moves, selected_actions, final_actions):
        loop = state['game_loop']
        if self.last_commit_loop == loop:
            return []
        self.last_commit_loop = loop
        committed = []
        for actor, facts in moves.items():
            i = int(actor[1:])
            action = final_actions[i]
            if action != selected_actions[i] or action not in (2,3,4,5):
                continue
            own = state['allies'].get(actor, {})
            if not own.get('alive'):
                continue
            self.pending[actor] = {'loop': loop, 'step_mul': state['step_mul'],
                'origin': list(own['position']), 'predicted_destination': list(facts['predicted_destination']),
                'action': int(action)}
            committed.append(actor)
        return committed


class Manager(old.Manager):
    """Drop-in round3 Manager, with repair_enabled explicitly frozen per arm.

    Use arm='cooldown_kite' for both old and repaired variants; metadata must
    separately record VERSION and repair_enabled. round3_router retains its
    event contract, but its proposals are post-guard feasible proposals.
    """
    def __init__(self, *, arm, repair_enabled=True, **kwargs):
        self.repair_enabled = bool(repair_enabled) and arm == 'cooldown_kite'
        self.guard = ProgressGuard()
        self._staged = None
        super().__init__(arm=arm, **kwargs)

    def reset(self):
        super().reset()
        self.guard.reset()
        self._staged = None

    def step(self, payload, n_agents):
        if not self.repair_enabled:
            return super().step(payload, n_agents)
        if old.executors.propose is not ORIGINAL_PROPOSE:
            raise RuntimeError('Concurrent or nested feedback-guard interception')
        state = payload['state']
        outcomes = self.guard.observe(state)
        guard_before = self.guard.snapshot()
        exclusions = []

        def guarded_propose(cid, current_state, baseline, kwargs, plan=None):
            if cid != 'cooldown_kite':
                return ORIGINAL_PROPOSE(cid, current_state, baseline, kwargs, plan)
            filtered, excluded = self.guard.filtered_state(current_state)
            proposal = ORIGINAL_PROPOSE(cid, filtered, baseline, kwargs, plan)
            # Preserve the original proposal facts before any actual failed
            # move, including the BASE/candidate first-intervention prefix.
            if excluded:
                proposal['facts']['movement_feedback_guard'] = {
                    'version': VERSION, 'excluded_directions': excluded,
                    'active_plan': plan is not None,
                    'policy': 'select another eligible legal move or return BASE'}
            exclusions.append({'active_plan': plan is not None,
                               'excluded_directions': copy.deepcopy(excluded),
                               'eligible': proposal['eligible'], 'done': proposal['done']})
            return proposal

        old.executors.propose = guarded_propose
        try:
            actions, telemetry = super().step(payload, n_agents)
        finally:
            old.executors.propose = ORIGINAL_PROPOSE
        window = telemetry['round3_router']['window']
        moves = window['execution_facts'].get('moves', {}) if window else {}
        self._staged = {'state': copy.deepcopy(state), 'moves': copy.deepcopy(moves),
                        'selected_actions': list(actions)}
        telemetry['behavior_repair'] = {
            'version': VERSION, 'repair_enabled': True,
            'progress_epsilon': PROGRESS_EPSILON, 'block_steps': BLOCK_STEPS,
            'outcomes': outcomes, 'guard_before_sha256': old.p.digest(guard_before),
            'blocked_until': copy.deepcopy(self.guard.blocked_until),
            'proposal_filtering': exclusions,
            'semantics': 'Only committed kite moves with matching accepted feedback train progress memory; proposals already obey the guard. BASE is never filtered.'}
        return actions, telemetry

    def commit_final_actions(self, final_actions):
        result = self.manager.commit_final_actions(final_actions)
        if self.repair_enabled and self._staged is not None:
            staged = self._staged
            self.guard.commit(staged['state'], staged['moves'], staged['selected_actions'], final_actions)
            self._staged = None
        return result
