"""Timing semantics checked on recorded observations, without claiming new rollouts."""
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from skill_evolution.timing_study import runtime as r

FIXTURE = r.ROOT / 'artifacts/skill_behavior_acceptance_v1_20261109/fresh/base/events.jsonl'
PRESET = {'max_steps': 4, 'combat_params': {
    'window_fire': True, 'range_preserving_move': True, 'target_scoring': True}}


def advance(manager, payload):
    if not manager.active:
        manager.select('adaptive_focus_fire', posture='balanced')
    actions, telemetry = manager.step(payload, 5)
    manager.commit_final_actions(actions)
    return actions, telemetry


@unittest.skipUnless(FIXTURE.exists(), 'A0 baseline recording unavailable')
class TimingRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episodes = {}
        with FIXTURE.open() as stream:
            for line in stream:
                event = json.loads(line)
                if event['event'] == 'skill_observation':
                    cls.episodes.setdefault(event['episode'], []).append(event['payload'])
                if event['event'] == 'episode_completed' and len(cls.episodes) >= 4:
                    break
        cls.case = None
        for observations in cls.episodes.values():
            manager = r.BASE(**PRESET)
            for payload in observations:
                captured = {}

                def capture(state, n, **kwargs):
                    baseline = r.ALLOCATOR(state, n, **kwargs)
                    proposed = r.ex.propose('shot_commit', state, baseline, kwargs)
                    if proposed['eligible']:
                        captured.update(state=copy.deepcopy(state), baseline=copy.deepcopy(baseline),
                                        kwargs=copy.deepcopy(kwargs), payload=copy.deepcopy(payload),
                                        plan=copy.deepcopy(proposed['plan']))
                    return baseline

                with patch.object(r.MODULE, 'allocate_adaptive_focus_fire', capture):
                    advance(manager, payload)
                if captured:
                    cls.case = captured
                    break
            if cls.case:
                break
        if cls.case is None:
            raise AssertionError('Fixture has no eligible anchor')

    def test_skip_keeps_full_base_actions_state_and_stats(self):
        anchors = 0
        for observations in self.episodes.values():
            plain, wrapper = r.BASE(**PRESET), r.Manager(arm='skip', **PRESET)
            for payload in observations:
                saved = copy.deepcopy(payload)
                a, plain_telemetry = advance(plain, payload)
                b, telemetry = advance(wrapper, payload)
                trace = telemetry.pop('h1_timing')
                self.assertEqual(a, b)
                self.assertEqual(vars(plain), vars(wrapper.manager))
                self.assertEqual(plain_telemetry, telemetry)
                self.assertEqual(saved, payload)
                self.assertIsNone(trace['window'])
                anchors += trace['anchor_now']
        self.assertGreater(anchors, 0)

    def test_common_anchor_waiting_and_one_bounded_call(self):
        for observations in self.episodes.values():
            traces = {}
            for arm in ('skip', 'now', 'd2', 'd4'):
                manager = r.Manager(arm=arm, **PRESET)
                rows = []
                for payload in observations:
                    actions, telemetry = advance(manager, payload)
                    trace = telemetry['h1_timing']
                    rows.append(trace)
                    self.assertTrue(r.previous.legal(payload, actions, 5))
                    self.assertEqual(actions, trace['selected_actions'])
                    self.assertIs(r.MODULE.allocate_adaptive_focus_fire, r.ALLOCATOR)
                    if trace['window']:
                        window = trace['window']
                        actor = trace['anchor']['actor']
                        self.assertEqual(window['controlled_units'], [actor])
                        self.assertEqual(window['target'], trace['anchor']['target'])
                        self.assertLessEqual(set(window['changed_units']), {actor})
                        for i, action in enumerate(actions):
                            if f'u{i}' != actor:
                                self.assertEqual(action, trace['baseline_actions'][i])
                        self.assertEqual(manager.manager.target_assignments, telemetry['attack_assignments'])
                    else:
                        self.assertEqual(actions, trace['baseline_actions'])
                traces[arm] = rows
                starts = [row for row in rows if row['anchor_now']]
                self.assertLessEqual(len(starts), 1)
                windows = [row for row in rows if row['window']]
                self.assertLessEqual(len(windows), 4)
                if windows:
                    self.assertEqual([row['window']['slot'] for row in windows], list(range(1, len(windows)+1)))
                    self.assertEqual(windows[0]['step'], starts[0]['step'] + r.DELAYS[arm])
                    self.assertEqual([row['step'] for row in windows], list(range(windows[0]['step'], windows[0]['step']+len(windows))))
                if starts:
                    anchor = starts[0]['anchor']
                    self.assertTrue(all(row['anchor'] == anchor for row in rows[anchor['step']:]))
            anchor_rows = [row for row in traces['skip'] if row['anchor_now']]
            if anchor_rows:
                anchor = anchor_rows[0]['anchor']
                step = anchor['step']
                for arm, rows in traces.items():
                    self.assertEqual(rows[step]['anchor'], anchor)
                    for s in range(step):
                        self.assertEqual(rows[s]['selected_actions'], traces['skip'][s]['selected_actions'])
                        self.assertEqual(rows[s]['memory_sha256'], traces['skip'][s]['memory_sha256'])

    def test_delayed_launch_ignores_strategic_hp_cooldown_entry_gate(self):
        case = copy.deepcopy(self.case)
        actor = case['plan']['controlled_units'][0]
        target = case['plan']['targets'][actor]
        case['state']['game_loop'] += 32
        case['state']['allies'][actor]['health'] = 1.
        case['state']['allies'][actor]['shield'] = 0.
        case['state']['allies'][actor]['weapon_cooldown_loops'] = 0.
        plan = r.launch_plan(case['state'], actor, target)
        out = r.ex.propose('shot_commit', case['state'], case['baseline'], case['kwargs'], plan)
        self.assertFalse(out['done'])
        self.assertEqual(out['result']['actions'][int(actor[1:])], 6+int(target[1:]))
        self.assertFalse(out['facts']['shot_proxy'])
        # A cooldown reset from BASE before launch cannot terminate the option.
        case['state']['allies'][actor]['weapon_cooldown_loops'] = 24.
        out = r.ex.propose('shot_commit', case['state'], case['baseline'], case['kwargs'],
                           r.launch_plan(case['state'], actor, target))
        self.assertFalse(out['done'])
        self.assertFalse(out['facts']['shot_proxy'])

    def test_dead_or_invalid_bound_actor_target_aborts_without_reselection(self):
        for kind in ('dead', 'target_lost'):
            case = copy.deepcopy(self.case)
            actor = case['plan']['controlled_units'][0]
            target = case['plan']['targets'][actor]
            if kind == 'dead':
                case['state']['allies'][actor]['alive'] = False
            else:
                case['state']['visible_enemies'].pop(target)
            out = r.ex.propose('shot_commit', case['state'], case['baseline'], case['kwargs'],
                               r.launch_plan(case['state'], actor, target))
            self.assertTrue(out['done'])
            self.assertEqual(out['result']['actions'], case['baseline']['actions'])
            self.assertEqual(out['plan']['controlled_units'], [actor])
            self.assertEqual(out['plan']['targets'], {actor: target})

    def test_features_ignore_other_allies_and_nonmenu_enemies(self):
        case = copy.deepcopy(self.case)
        actor = case['plan']['controlled_units'][0]
        target = case['plan']['targets'][actor]
        expected = r.local_features(case['payload'], actor, target)
        for other, unit in case['payload']['state']['allies'].items():
            if other != actor:
                unit.update(health=-1000, position=[-9999, 9999], alive=False)
        case['payload']['state']['visible_enemies']['e999'] = {'health': -999999, 'position': [0, 0]}
        case['payload']['state']['relations'][actor]['e999'] = {'distance': 0, 'smac_attack_available': True}
        self.assertEqual(expected, r.local_features(case['payload'], actor, target))

    def test_selector_is_called_once_on_copy_and_reset_clears_intent(self):
        seen = []

        def selector(features):
            seen.append(dict(features))
            features['own_hp_fraction'] = -999
            return 2

        manager = r.Manager(arm='selected', selector=selector, **PRESET)
        observations = next(iter(self.episodes.values()))
        for payload in observations:
            advance(manager, payload)
        self.assertEqual(len(seen), 1)
        self.assertNotEqual(manager.anchor['features']['own_hp_fraction'], -999)
        manager.reset()
        self.assertIsNone(manager.anchor)
        self.assertIsNone(manager.plan)
        self.assertEqual(manager.slots, 0)
        self.assertEqual(manager.step_index, 0)
        self.assertEqual(manager.phase, 'seeking_anchor')

    def test_invalid_selector_result_restores_allocator(self):
        for invalid in (True, 1, 3, '2', 2.0):
            manager = r.Manager(arm='selected', selector=lambda features: invalid, **PRESET)
            with self.assertRaises(ValueError):
                for payload in next(iter(self.episodes.values())):
                    advance(manager, payload)
            self.assertIs(r.MODULE.allocate_adaptive_focus_fire, r.ALLOCATOR)


if __name__ == '__main__':
    unittest.main()
