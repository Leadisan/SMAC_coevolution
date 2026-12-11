"""Offline role-ownership and timing contracts; no new simulated games."""
import copy
import json
import unittest
from unittest.mock import patch

from skill_evolution.collaboration_study import runtime as r

FIXTURE = r.ROOT / 'artifacts/skill_evolution/round3_v1_20261109/screen/base/events.jsonl'
PRESET = {'max_steps': 4, 'combat_params': {
    'window_fire': True, 'range_preserving_move': True, 'target_scoring': True}}


def advance(manager, payload):
    if not manager.active:
        manager.select('adaptive_focus_fire', posture='balanced')
    actions, telemetry = manager.step(payload, 5)
    manager.commit_final_actions(actions)
    return actions, telemetry


@unittest.skipUnless(FIXTURE.exists(), 'Historical development observations missing')
class CollaborationRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episodes = {}
        wanted = {4, 5, 7, 9, 15}
        with FIXTURE.open() as stream:
            for line in stream:
                event = json.loads(line)
                if event.get('episode') in wanted and event['event'] == 'skill_observation':
                    cls.episodes.setdefault(event['episode'], []).append(event['payload'])
                if event['event'] == 'episode_completed' and event['episode'] == max(wanted):
                    break

    def test_skip_is_exact_base_and_preserves_full_anchor_actor_set(self):
        count = 0
        for observations in self.episodes.values():
            base, manager = r.BASE(**PRESET), r.Manager(arm='skip', **PRESET)
            for payload in observations:
                snapshot = copy.deepcopy(payload)
                a, base_t = advance(base, payload)
                b, timing_t = advance(manager, payload)
                trace = timing_t.pop('h2_collaboration')
                self.assertEqual((a, base_t), (b, timing_t))
                self.assertEqual(vars(base), vars(manager.manager))
                self.assertEqual(payload, snapshot)
                self.assertIsNone(trace['a_window'])
                self.assertIsNone(trace['b_window'])
                if trace['anchor_now']:
                    count += 1
                    self.assertNotIn(trace['anchor']['b_actor'], trace['anchor']['a_actors'])
        self.assertEqual(count, len(self.episodes))

    def test_eight_arms_share_anchor_and_keep_disjoint_bounded_roles(self):
        both_active = 0
        for observations in self.episodes.values():
            by_arm = {}
            for arm in r.ARMS:
                manager = r.Manager(arm=arm, **PRESET)
                rows = []
                for payload in observations:
                    actions, telemetry = advance(manager, payload)
                    trace = telemetry['h2_collaboration']
                    rows.append(trace)
                    self.assertTrue(r.old.legal(payload, actions, 5))
                    self.assertEqual(actions, trace['selected_actions'])
                    self.assertIs(r.MODULE.allocate_adaptive_focus_fire, r.ALLOCATOR)
                    aw, bw = trace['a_window'], trace['b_window']
                    intermediate = aw['selected_actions'] if aw else trace['baseline_actions']
                    if aw:
                        self.assertTrue(trace['enabled_a'])
                        self.assertEqual(aw['controlled_units'], trace['anchor']['a_actors'])
                        self.assertEqual(aw['baseline_actions'], trace['baseline_actions'])
                    if bw:
                        self.assertTrue(trace['enabled_b'])
                        self.assertEqual(bw['controlled_units'], [trace['anchor']['b_actor']])
                        self.assertEqual(bw['target'], trace['anchor']['b_target'])
                        self.assertEqual(bw['baseline_actions'], intermediate)
                        self.assertEqual(actions, bw['selected_actions'])
                    else:
                        self.assertEqual(actions, intermediate)
                    allowed = set()
                    for window in (aw, bw):
                        if window:
                            changed = [f'u{i}' for i,(x,y) in enumerate(zip(window['baseline_actions'],window['selected_actions'])) if x != y]
                            self.assertEqual(changed, window['changed_units'])
                            self.assertLessEqual(set(changed), set(window['controlled_units']))
                            allowed.update(window['controlled_units'])
                    if aw and bw:
                        both_active += 1
                        self.assertFalse(set(aw['controlled_units']) & set(bw['controlled_units']))
                    for i, action in enumerate(actions):
                        if f'u{i}' not in allowed:
                            self.assertEqual(action, trace['baseline_actions'][i])
                    self.assertEqual(manager.manager.target_assignments, telemetry['attack_assignments'])
                by_arm[arm] = rows
                anchors = [row['anchor'] for row in rows if row['anchor_now']]
                self.assertEqual(len(anchors), 1)
                anchor = anchors[0]
                self.assertTrue(all(row['anchor'] == anchor for row in rows[anchor['step']:]))
                for role in ('a', 'b'):
                    windows = [row for row in rows if row[role+'_window']]
                    self.assertLessEqual(len(windows), 4)
                    self.assertEqual([row[role+'_window']['slot'] for row in windows], list(range(1,len(windows)+1)))
                    if windows:
                        start = anchor['step'] + (trace['b_delay'] if role == 'b' else 0)
                        self.assertEqual([row['step'] for row in windows], list(range(start,start+len(windows))))
                    self.assertLessEqual(sum(row[role+'_end'] is not None for row in rows), 1)
            common = next(row['anchor'] for row in by_arm['skip'] if row['anchor_now'])
            for arm, rows in by_arm.items():
                self.assertEqual(rows[common['step']]['anchor'], common)
                first = next((row['step'] for row in rows if row['a_window'] or row['b_window']), len(rows))
                for step in range(first):
                    self.assertEqual(rows[step]['selected_actions'], by_arm['skip'][step]['selected_actions'])
                    self.assertEqual(rows[step]['memory_sha256'], by_arm['skip'][step]['memory_sha256'])
        self.assertGreater(both_active, 0)

    def test_a_uses_original_full_group_and_dynamic_base_targets(self):
        observed = 0
        original_propose = r.ex.propose
        manager = r.Manager(arm='a', **PRESET)
        expected_members = None

        def checked(cid, state, baseline, kwargs, plan=None):
            nonlocal observed, expected_members
            proposal = original_propose(cid, state, baseline, kwargs, plan)
            if cid == 'cooldown_kite':
                if plan is None and proposal['eligible']:
                    expected_members = list(proposal['plan']['controlled_units'])
                if plan is not None and not proposal['done']:
                    # A's plan target map is diagnostic only. Changing it must
                    # not turn the original dynamic-target executor into a lock.
                    changed_plan = copy.deepcopy(plan)
                    changed_plan['targets'] = {actor:'e999' for actor in plan['controlled_units']}
                    diagnostic = original_propose(cid, state, baseline, kwargs, changed_plan)
                    self.assertEqual(diagnostic['result'], proposal['result'])
                    self.assertEqual(plan['controlled_units'], expected_members)
                    for actor, move in proposal['facts']['moves'].items():
                        self.assertEqual(move['target'], baseline['attack_assignments'][actor])
                    observed += 1
            return proposal

        with patch.object(r.ex, 'propose', checked):
            for payload in self.episodes[15]:
                advance(manager, payload)
        self.assertGreater(observed, 0)
        self.assertEqual(manager.anchor['a_actors'], ['u2', 'u3'])
        self.assertEqual(manager.anchor['b_actor'], 'u4')

    def test_uncommitted_a_movement_does_not_enter_guard_and_reset_clears_roles(self):
        manager = r.Manager(arm='ab2', **PRESET)
        found = False
        for payload in self.episodes[4]:
            if not manager.active:
                manager.select('adaptive_focus_fire', posture='balanced')
            actions, telemetry = manager.step(payload, 5)
            if telemetry['h2_collaboration']['a_window']:
                found = True
                self.assertFalse(manager.guard.pending)
                manager.commit_final_actions(actions)
                expected = telemetry['h2_collaboration']['a_window']['execution_facts']['moves']
                self.assertEqual(set(manager.guard.pending), set(expected))
                break
            manager.commit_final_actions(actions)
        self.assertTrue(found)
        manager.reset()
        self.assertIsNone(manager.anchor)
        self.assertIsNone(manager.a_plan)
        self.assertIsNone(manager.b_plan)
        self.assertEqual((manager.a_slots, manager.b_slots, manager.step_index), (0,0,0))
        self.assertFalse(manager.guard.pending)
        self.assertFalse(manager.guard.blocked_until)

    def test_b_delayed_death_or_target_loss_aborts_original_binding_and_never_restarts(self):
        for missing in ('actor', 'target'):
            manager = r.Manager(arm='b2', **PRESET)
            anchor = None
            aborted = False
            for original in self.episodes[4]:
                payload = copy.deepcopy(original)
                if anchor is not None and manager.step_index == anchor['step']+2:
                    # Patch only executor-visible feasibility after BASE
                    # allocated; avoid fabricating incompatible action masks.
                    original_propose = r.ex.propose

                    def invalid_at_launch(cid, state, baseline, kwargs, plan=None):
                        if cid == 'shot_commit' and plan is not None:
                            state = copy.deepcopy(state)
                            if missing == 'actor':
                                state['allies'][anchor['b_actor']]['alive'] = False
                            else:
                                state['visible_enemies'].pop(anchor['b_target'], None)
                        return original_propose(cid,state,baseline,kwargs,plan)

                    with patch.object(r.ex,'propose',invalid_at_launch):
                        _, telemetry = advance(manager,payload)
                    trace = telemetry['h2_collaboration']
                    self.assertIsNone(trace['b_window'])
                    self.assertEqual(trace['b_phase'],'aborted')
                    expected = 'actor_dead' if missing == 'actor' else 'target_no_longer_visible_legal_or_in_range'
                    self.assertEqual(trace['b_end']['reason'], expected)
                    self.assertEqual(trace['selected_actions'],trace['baseline_actions'])
                    self.assertEqual(trace['anchor']['b_actor'], anchor['b_actor'])
                    self.assertEqual(trace['anchor']['b_target'], anchor['b_target'])
                    aborted = True
                else:
                    _, telemetry = advance(manager,payload)
                    trace = telemetry['h2_collaboration']
                    if aborted:
                        self.assertIsNone(trace['b_window'])
                        self.assertIsNone(trace['b_end'])
                if trace['anchor_now']:
                    anchor = trace['anchor']
            self.assertTrue(aborted)


if __name__ == '__main__':
    unittest.main()
