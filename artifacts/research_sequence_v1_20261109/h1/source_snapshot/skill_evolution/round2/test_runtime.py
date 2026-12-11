"""Full wrapper checks using recorded observations, without launching SC2.

Replaying observations tests routing and memory semantics only; it is not a
counterfactual environment evaluation and makes no claim about win rate.
"""
import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import runtime

FIXTURE = HERE.parents[1] / 'artifacts/skill_evolution/pilot_v2_20261108/development/base/events.jsonl'
PRESET = {'max_steps': 4, 'combat_params': {
    'window_fire': True, 'range_preserving_move': True, 'target_scoring': True}}


def advance(manager, payload):
    # Mirror the runner's window restart and final-action commit boundary.
    if not manager.active:
        manager.select('adaptive_focus_fire', posture='balanced')
    actions, telemetry = manager.step(payload, 5)
    manager.commit_final_actions(actions)
    return actions, telemetry


@unittest.skipUnless(FIXTURE.exists(), 'first-round recorded observations are absent')
class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episodes = {}
        with FIXTURE.open() as stream:
            for line in stream:
                event = json.loads(line)
                if event['event'] == 'skill_observation':
                    cls.episodes.setdefault(event['episode'], []).append(event['payload'])
                if event['event'] == 'episode_completed' and len(cls.episodes) >= 6:
                    break
        if len(cls.episodes) < 6:
            raise AssertionError('Expected six complete recorded development episodes')

    def test_plain_base_actions_and_all_manager_memory_are_identical(self):
        plain = runtime.BASE(**PRESET)
        shadow = runtime.Manager(arm='base', **PRESET)
        total_opportunities = 0
        for episode, observations in self.episodes.items():
            plain.reset()
            shadow.reset()
            self.assertFalse(shadow.used)
            self.assertIsNone(shadow.window_id)
            opportunities = 0
            for payload in observations:
                untouched = copy.deepcopy(payload)
                expected, expected_telemetry = advance(plain, payload)
                actual, telemetry = advance(shadow, payload)
                self.assertEqual(actual, expected, (episode, payload['state']['game_loop']))
                self.assertEqual(runtime.memory_hash(shadow.manager), runtime.memory_hash(plain))
                self.assertEqual(shadow.manager.stats, plain.stats)
                router = telemetry.pop('round2_router')
                self.assertEqual(telemetry, expected_telemetry)
                self.assertIsNone(router['window'])
                if router['opportunity']:
                    opportunities += 1
                    self.assertEqual(router['opportunity']['selected'], 'BASE')
                self.assertEqual(payload, untouched)
            self.assertEqual(opportunities, 1)
            total_opportunities += opportunities
        self.assertEqual(total_opportunities, 6)

    def test_local_fixed_actor_set_and_duration_cap(self):
        for candidate_id in ('local1', 'local2'):
            spec = runtime.CANDIDATES[candidate_id]
            observed_lengths = []
            for episode, observations in self.episodes.items():
                manager = runtime.Manager(arm=candidate_id, **PRESET)
                windows, opportunities = [], []
                initial_controlled = None
                for payload in observations:
                    if not manager.active:
                        manager.select('adaptive_focus_fire', posture='balanced')
                    # Preview the actual chosen manager's history, so the
                    # locality assertion also holds after the first step.
                    baseline = copy.deepcopy(manager.manager)
                    expected, _ = baseline.step(payload, 5)
                    actions, telemetry = advance(manager, payload)
                    router = telemetry['round2_router']
                    if router['opportunity']:
                        opportunities.append(router['opportunity'])
                        self.assertEqual(router['opportunity']['selected'], candidate_id)
                        initial_controlled = router['opportunity']['controlled_units']
                        self.assertTrue(initial_controlled)
                    window = router['window']
                    if window:
                        windows.append(window)
                        self.assertEqual(window['controlled_units'], initial_controlled)
                        self.assertEqual(window['baseline_actions'], expected)
                        self.assertEqual(window['selected_actions'], actions)
                        self.assertEqual(window['scope'], 'local')
                        self.assertEqual(window['duration'], spec['duration'])
                        for i, (base_action, chosen_action) in enumerate(zip(expected, actions)):
                            if f'u{i}' not in initial_controlled:
                                self.assertEqual(chosen_action, base_action)
                        details = telemetry['local_execution']
                        self.assertLessEqual(set(details['changed_units']), set(initial_controlled))
                        for actor in details['changed_units']:
                            self.assertEqual(manager.unit_states[actor]['role'], 'attack')
                            self.assertEqual(manager.unit_states[actor]['retreat_steps'], 0)
                    else:
                        self.assertEqual(actions, expected)
                    self.assertTrue(runtime.legal(payload, actions, 5))
                    self.assertEqual(manager.current_skill, 'adaptive_focus_fire')
                    self.assertIs(runtime.MODULE.allocate_adaptive_focus_fire, runtime.ORIGINAL_ALLOCATOR)
                self.assertEqual(len(opportunities), 1, episode)
                self.assertGreaterEqual(len(windows), 1)
                self.assertLessEqual(len(windows), spec['duration'])
                self.assertEqual([w['step_index'] for w in windows], list(range(1, len(windows) + 1)))
                self.assertIsNone(manager.window_id)
                observed_lengths.append(len(windows))
            # At least one real prefix must exercise the full intended window;
            # an implementation that always stops at one step fails local2.
            self.assertIn(spec['duration'], observed_lengths)

    def test_global_window_ends_exactly_and_returns_to_adaptive(self):
        for candidate_id in ('global1', 'global2'):
            duration = runtime.CANDIDATES[candidate_id]['duration']
            for episode, observations in self.episodes.items():
                manager = runtime.Manager(arm=candidate_id, **PRESET)
                windows, opportunities = [], 0
                initial_controlled = None
                for payload in observations:
                    actions, telemetry = advance(manager, payload)
                    router = telemetry['round2_router']
                    if router['opportunity']:
                        opportunities += 1
                        initial_controlled = router['opportunity']['controlled_units']
                    window = router['window']
                    if window:
                        windows.append(window)
                        self.assertEqual(window['candidate_id'], candidate_id)
                        self.assertEqual(window['scope'], 'global')
                        self.assertEqual(window['controlled_units'], initial_controlled)
                        self.assertEqual(window['selected_actions'], actions)
                        self.assertEqual(manager.current_skill, 'focus_fire_budget')
                        if window['step_index'] == duration:
                            self.assertFalse(manager.active)
                            self.assertIsNone(manager.window_id)
                            self.assertEqual(telemetry['termination_reason'], 'round2_window_completed')
                    else:
                        self.assertEqual(manager.current_skill, 'adaptive_focus_fire')
                    self.assertTrue(runtime.legal(payload, actions, 5))
                self.assertEqual(opportunities, 1, episode)
                self.assertEqual([w['step_index'] for w in windows], list(range(1, duration + 1)))
                self.assertIsNone(manager.window_id)

    def test_model_rejection_preserves_plain_full_episode_identity(self):
        for candidate_id in ('local2', 'global2'):
            plain = runtime.BASE(**PRESET)
            rejected = runtime.Manager(arm='model', candidate_id=candidate_id,
                                       model={'tree': {'gain_win': -1.0}}, **PRESET)
            for observations in self.episodes.values():
                plain.reset()
                rejected.reset()
                opportunities = 0
                for payload in observations:
                    expected, expected_telemetry = advance(plain, payload)
                    actual, telemetry = advance(rejected, payload)
                    self.assertEqual(actual, expected)
                    self.assertEqual(runtime.memory_hash(rejected.manager), runtime.memory_hash(plain))
                    self.assertEqual(rejected.stats, plain.stats)
                    router = telemetry.pop('round2_router')
                    self.assertEqual(telemetry, expected_telemetry)
                    self.assertIsNone(router['window'])
                    if router['opportunity']:
                        opportunities += 1
                        self.assertEqual(router['opportunity']['selected'], 'BASE')
                self.assertEqual(opportunities, 1)

    def test_positive_model_falls_back_when_required_features_are_missing(self):
        # Remove observations only at the feature-extraction boundary. The
        # existing controller still receives its valid original payload;
        # this models a missing router input without corrupting combat state.
        original_extract = runtime.extract
        observations = next(iter(self.episodes.values()))
        for missing in ('cooldown', 'threat'):
            for candidate_id in ('local2', 'global2'):
                with self.subTest(missing=missing, candidate=candidate_id):
                    def incomplete_extract(payload, baseline_actions, baseline_telemetry,
                                           candidate_actions, controlled_units, n_agents):
                        feature_payload = copy.deepcopy(payload)
                        feature_telemetry = copy.deepcopy(baseline_telemetry)
                        if missing == 'cooldown':
                            for unit in feature_payload['state']['allies'].values():
                                unit.pop('weapon_cooldown_loops', None)
                        else:
                            for row in feature_telemetry.get('movement_diagnostics', {}).values():
                                row.pop('standing_threat_count', None)
                                row.pop('selected_threat_count', None)
                        return original_extract(feature_payload, baseline_actions, feature_telemetry,
                                                candidate_actions, controlled_units, n_agents)

                    model = {'tree': {'gain_win': 1.0}}
                    plain = runtime.BASE(**PRESET)
                    guarded = runtime.Manager(arm='model', candidate_id=candidate_id,
                                              model=model, **PRESET)
                    opportunities = 0
                    with patch.object(runtime, 'extract', incomplete_extract):
                        for payload in observations:
                            untouched = copy.deepcopy(payload)
                            expected, expected_telemetry = advance(plain, payload)
                            actual, telemetry = advance(guarded, payload)
                            self.assertEqual(actual, expected)
                            self.assertEqual(runtime.memory_hash(guarded.manager), runtime.memory_hash(plain))
                            self.assertEqual(guarded.stats, plain.stats)
                            router = telemetry.pop('round2_router')
                            self.assertEqual(telemetry, expected_telemetry)
                            self.assertIsNone(router['window'])
                            if router['opportunity']:
                                opportunities += 1
                                event = router['opportunity']
                                x = event['candidates'][candidate_id]['features']
                                missing_key = ('cooldown_windows_mean_missing_fraction'
                                               if missing == 'cooldown'
                                               else 'threat_reduction_mean_missing_fraction')
                                self.assertEqual(x[missing_key], 1.0)
                                self.assertFalse(runtime.features_complete(x))
                                self.assertEqual(runtime.p.predict(model['tree'], x), 1.0)
                                self.assertTrue(event['missing_feature_fallback'])
                                self.assertEqual(event['selected'], 'BASE')
                                self.assertIsNone(event['predicted_gain_win'])
                            self.assertEqual(payload, untouched)
                    self.assertEqual(opportunities, 1)


if __name__ == '__main__':
    unittest.main()
