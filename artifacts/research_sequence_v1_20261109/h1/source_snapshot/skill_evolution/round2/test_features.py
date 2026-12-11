"""Recorded-observation checks; no SC2 process or optional packages required."""
import copy
import json
from pathlib import Path
import unittest

from .features import BASE_FEATURES, FEATURE_NAMES, TRAIN_FEATURES, extract


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2]
        path = root / 'artifacts/skill_evolution/pilot_v2_20261108/development/base/events.jsonl'
        if not path.exists():
            raise unittest.SkipTest('Recorded development fixture is not present.')
        observations, cls.cases = {}, {}
        with path.open() as stream:
            for line in stream:
                event = json.loads(line)
                key = (event.get('episode'), event.get('step'))
                if event['event'] == 'skill_observation':
                    observations[key] = event['payload']
                if event['event'] != 'skill_step':
                    continue
                opportunity = event['skill_router']['opportunity']
                if opportunity:
                    cls.cases[event['episode']] = (observations[key], event, opportunity)

    def inputs(self, episode=10):
        payload, telemetry, opportunity = copy.deepcopy(self.cases[episode])
        return (payload, opportunity['base_actions'], telemetry,
                opportunity['candidate_actions'], opportunity['base_retreat_units'], 5)

    def test_recorded_schema_original_feature_parity_and_purity(self):
        self.assertEqual(len(self.cases), 32)
        for episode in self.cases:
            args = self.inputs(episode)
            before = copy.deepcopy(args)
            result = extract(*args)
            self.assertEqual(args, before)
            self.assertEqual(set(result), set(FEATURE_NAMES))
            original = self.cases[episode][2]['features']
            for name in BASE_FEATURES:
                self.assertAlmostEqual(result[name], original[name])
            for name in TRAIN_FEATURES:
                self.assertIn(name, result)
            for name in ('affected_hp_min', 'cooldown_windows_mean',
                         'is_stalker_fraction', 'threat_reduction_mean',
                         'candidate_target_distance_mean'):
                self.assertEqual(result[name + '_missing_fraction'], 0)

    def test_positive_and_negative_same_hp_cases_retain_geometry(self):
        gain, harm = extract(*self.inputs(10)), extract(*self.inputs(13))
        self.assertEqual(gain['affected_hp_min'], .55)
        self.assertEqual(harm['affected_hp_min'], .55)
        self.assertEqual(gain['affected_recent_loss_mean'], .225)
        self.assertEqual(harm['affected_recent_loss_mean'], .225)
        self.assertEqual(gain['threat_reduction_mean'], 0)
        self.assertEqual(harm['threat_reduction_mean'], 2)
        self.assertEqual(gain['candidate_target_distance_mean'], 5.61)
        self.assertAlmostEqual(gain['cooldown_windows_mean'], 13.01 / 8)
        self.assertAlmostEqual(gain['focus_existing_damage_ratio'], 18 / 120)

    def test_missing_or_stale_diagnostics_not_false_observed_zero(self):
        args = self.inputs()
        args[2].pop('movement_diagnostics')
        result = extract(*args)
        self.assertEqual(result['threat_reduction_mean'], 0)
        self.assertEqual(result['threat_reduction_mean_missing_fraction'], 1)
        args = self.inputs()
        args[2]['movement_diagnostics']['u3']['proposed_action'] = 5
        result = extract(*args)
        self.assertEqual(result['threat_reduction_mean_missing_fraction'], 1)
        args = self.inputs()
        args[2]['predicted_damage'] = {}
        args[0]['state']['relations']['u3'].pop('e4')
        result = extract(*args)
        self.assertEqual(result['focus_existing_damage_ratio_missing_fraction'], 1)
        self.assertEqual(result['candidate_target_distance_mean_missing_fraction'], 1)

    def test_future_outcome_and_hidden_fields_do_not_affect_features(self):
        args = self.inputs()
        expected = extract(*args)
        args[0]['state']['future_win'] = False
        args[0]['state']['hidden_enemies'] = {'e999': {'health': 999999}}
        args[2]['final_outcome'] = 'loss'
        args[2]['skill_router']['opportunity']['features'] = {'spoofed': 123}
        self.assertEqual(extract(*args), expected)

    def test_empty_control_set_rejected(self):
        args = list(self.inputs())
        args[4] = []
        with self.assertRaises(ValueError):
            extract(*args)


if __name__ == '__main__':
    unittest.main()
