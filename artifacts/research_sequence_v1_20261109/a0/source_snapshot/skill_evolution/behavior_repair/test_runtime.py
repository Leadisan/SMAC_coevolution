"""Execution-feedback semantics and historical no-progress regression tests."""
import copy
import json
from pathlib import Path
import unittest

from skill_evolution.behavior_repair import runtime as repair

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / 'artifacts/skill_behavior_acceptance_v1_20261109/fresh/cooldown_kite/events.jsonl'
PRESET = {'max_steps': 4, 'combat_params': {
    'window_fire': True, 'range_preserving_move': True, 'target_scoring': True}}


def state(loop=16, position=(1., 1.)):
    return {'game_loop': loop, 'step_mul': 8,
            'allies': {'u0': {'alive': True, 'position': list(position)},
                       'u1': {'alive': True, 'position': [4., 4.]}},
            'movement_candidates': {'u0': {'2': {'destination': [1., 3.]},
                                            '3': {'destination': [1., -1.]}},
                                    'u1': {'2': {'destination': [4., 6.]}}}}


def next_state(before, position=(1., 1.), *, accepted=True):
    after = state(before['game_loop'] + 8, position)
    after['last_action_result'] = {
        'from_game_loop': before['game_loop'], 'to_game_loop': after['game_loop'],
        'response_mapping': 'exact', 'actors': {'u0': {
            'requested_action_id': '2', 'submission': 'accepted' if accepted else 'rejected',
            'command': {'kind': 'move'}, 'observation_errors': []}}}
    return after


def stage(guard, before, final=(2, 1)):
    guard.commit(before, {'u0': {'predicted_destination': [1., 2.]}}, [2, 1], list(final))


class GuardTests(unittest.TestCase):
    def test_only_matching_committed_and_accepted_adjacent_move_creates_failure(self):
        before = state()
        for kind in ('preview', 'overwritten', 'rejected', 'missing_feedback', 'nonadjacent', 'mismatched_action'):
            guard = repair.ProgressGuard()
            if kind != 'preview':
                stage(guard, before, (1,1) if kind == 'overwritten' else (2,1))
            after = next_state(before, accepted=kind != 'rejected')
            if kind == 'missing_feedback': after.pop('last_action_result')
            if kind == 'nonadjacent': after['game_loop'] += 8
            if kind == 'mismatched_action': after['last_action_result']['actors']['u0']['requested_action_id'] = '3'
            guard.observe(after)
            self.assertEqual(guard.blocked_until, {}, kind)
        guard = repair.ProgressGuard(); stage(guard, before)
        event = guard.observe(next_state(before))[0]
        self.assertEqual(event['status'], 'observed_no_progress')
        self.assertEqual(guard.blocked_until, {'u0': {'2': 56}})

    def test_ttl_covers_four_decisions_without_refresh_from_baseline(self):
        before = state(); guard = repair.ProgressGuard(); stage(guard, before)
        guard.observe(next_state(before))
        for loop in (24,32,40,48):
            current = state(loop)
            guard.observe(current)
            original = copy.deepcopy(current)
            filtered, excluded = guard.filtered_state(current)
            self.assertEqual(excluded, {'u0': ['2']})
            self.assertEqual(set(filtered['movement_candidates']['u0']), {'3'})
            self.assertEqual(filtered['movement_candidates']['u1'], original['movement_candidates']['u1'])
            self.assertEqual(current, original)
            # Intervening BASE moves are not candidate execution attempts.
            guard.commit(current, {}, [2,1], [2,1])
        guard.observe(state(56))
        self.assertEqual(guard.blocked_until, {})

    def test_sideways_is_not_forward_progress_but_successful_move_is(self):
        for position, expected in [((2.,1.), 'observed_no_progress'),
                                   ((1.,2.), 'observed_progress')]:
            guard = repair.ProgressGuard(); before = state(); stage(guard,before)
            self.assertEqual(guard.observe(next_state(before,position))[0]['status'], expected)

    def test_duplicate_frame_does_not_consume_pending_or_extend_block(self):
        guard = repair.ProgressGuard(); before = state(); stage(guard,before)
        self.assertEqual(guard.observe(before), [])
        self.assertIn('u0', guard.pending)
        guard.observe(next_state(before))
        saved = guard.snapshot()
        self.assertEqual(guard.observe(next_state(before)), [])
        self.assertEqual(guard.snapshot(), saved)

    def test_death_gap_and_reset_do_not_leave_stale_actor_state(self):
        guard = repair.ProgressGuard(); before = state(); stage(guard,before)
        after = next_state(before); after['allies']['u0']['alive'] = False
        self.assertEqual(guard.observe(after)[0]['status'], 'unknown_actor_missing_or_dead')
        self.assertFalse(guard.pending); self.assertFalse(guard.blocked_until)
        guard = repair.ProgressGuard(); stage(guard,before); guard.observe(next_state(before))
        self.assertTrue(guard.blocked_until)
        guard.reset()
        self.assertEqual(guard.snapshot(), repair.ProgressGuard().snapshot())


def advance(manager, payload):
    if not manager.active:
        manager.select('adaptive_focus_fire', posture='balanced')
    actions, telemetry = manager.step(payload, 5)
    manager.commit_final_actions(actions)
    return actions, telemetry


@unittest.skipUnless(FIXTURE.exists(), 'A0 recorded observations absent')
class RecordedRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episodes = {}
        with FIXTURE.open() as stream:
            for line in stream:
                event = json.loads(line)
                if event['event'] == 'skill_observation':
                    cls.episodes.setdefault(event['episode'], []).append(event['payload'])

    def test_disabled_repair_and_base_are_exact_old_behavior(self):
        for arm in ('base', 'cooldown_kite', 'shot_commit', 'precision_volley'):
            old = repair.old.Manager(arm=arm, **PRESET)
            new = repair.Manager(arm=arm, repair_enabled=False, **PRESET)
            for payload in self.episodes[1]:
                a,ta = advance(old,payload); b,tb = advance(new,payload)
                self.assertEqual((a,ta),(b,tb))
                self.assertEqual(vars(old.manager), vars(new.manager))
        base = repair.old.Manager(arm='base', **PRESET)
        guarded_base = repair.Manager(arm='base', repair_enabled=True, **PRESET)
        for payload in self.episodes[5][:7]:
            self.assertEqual(advance(base,payload),advance(guarded_base,payload))

    def test_fresh_a0_recorded_stall_excludes_same_direction_next_step(self):
        old = repair.old.Manager(arm='cooldown_kite', **PRESET)
        new = repair.Manager(arm='cooldown_kite', repair_enabled=True, **PRESET)
        for step,payload in enumerate(self.episodes[5][:7]):
            untouched = copy.deepcopy(payload)
            a,ta = advance(old,payload); b,tb = advance(new,payload)
            self.assertEqual(payload,untouched)
            self.assertIs(repair.old.executors.propose,repair.ORIGINAL_PROPOSE)
            if step < 6:
                self.assertEqual(a,b)
                self.assertEqual(ta['round3_router'],tb['round3_router'])
            if step == 6:
                failed = [x for x in tb['behavior_repair']['outcomes'] if x['status']=='observed_no_progress']
                self.assertTrue(any(x['actor']=='u3' and x['action']==2 for x in failed))
                self.assertEqual(a[3],2)
                # A retained BASE action may in general be the same direction;
                # here the historical baseline attacks, so the fix differs.
                self.assertNotEqual(b[3],2)
                self.assertTrue(repair.old.legal(payload,b,5))
                self.assertEqual(tb['behavior_repair']['blocked_until']['u3']['2'],
                                 payload['state']['game_loop']+4*8)
                self.assertEqual(new.manager.target_assignments,tb['attack_assignments'])
        new.reset()
        self.assertIsNone(new._staged)
        self.assertEqual(new.guard.snapshot(),repair.ProgressGuard().snapshot())
        self.assertEqual(new.activation_count,0)

    def test_uncommitted_proposal_does_not_train_guard(self):
        # Replay only through the first failing movement proposal, intentionally
        # omit the final commit, then inspect the subsequent real observation.
        manager = repair.Manager(arm='cooldown_kite', repair_enabled=True, **PRESET)
        for payload in self.episodes[5][:5]: advance(manager,payload)
        payload = self.episodes[5][5]
        if not manager.active: manager.select('adaptive_focus_fire',posture='balanced')
        manager.step(payload,5)
        actions,telemetry = manager.step(self.episodes[5][6],5)
        self.assertFalse(any(x.get('actor')=='u3' and x['status']=='observed_no_progress'
                             for x in telemetry['behavior_repair']['outcomes']))
        self.assertNotIn('u3',manager.guard.blocked_until)


if __name__ == '__main__':
    unittest.main()
