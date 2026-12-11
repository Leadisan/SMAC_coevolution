"""Offline selection and independent-confirmation gate checks; no SC2."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from skill_evolution.round3 import study


def summary(good, bad=0, failures=0):
    return {'net_wins': good - bad, 'gained_wins': good, 'lost_wins': bad,
            'execution_failure_games': failures}


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cid = study.rt.CANDIDATES[0]

    def tearDown(self):
        self.temp.cleanup()

    def screen(self, name, scores):
        path = self.root / name
        path.mkdir()
        study.p.write(path / 'protocol.json', {'fixed': 'unit test protocol'})
        protocol = study.p.sha(path / 'protocol.json')
        results = {}
        for cid, score in zip(study.rt.CANDIDATES, scores):
            result = {'status': 'complete', 'candidate_id': cid, 'protocol_sha256': protocol,
                      'base': str(path / 'screen/base'), 'other': str(path / 'screen' / cid),
                      'n_pairs': 32, 'summary': score, 'rows': [], 'pairs': []}
            study.p.write(path / f'screen_{cid}_comparison.json', result)
            results[cid] = result
        study.select(path, results)
        return path

    def confirmation(self, path, score):
        result = {'status': 'complete', 'candidate_id': self.cid,
                  'protocol_sha256': study.p.sha(path / 'protocol.json'),
                  'base': str(path / 'confirmation/base'), 'other': str(path / 'confirmation' / self.cid),
                  'n_pairs': 48, 'summary': score, 'rows': [], 'pairs': []}
        study.p.write(path / f'confirmation_{self.cid}_comparison.json', result)
        study.confirm(path, self.cid, result)
        return study.p.read(path / 'confirmation_decision.json')

    def test_selection_needs_two_net_wins_and_has_deterministic_ties(self):
        ids = study.rt.CANDIDATES
        for name, scores, expected in (
                ('too_weak', [summary(1), summary(1, 1), summary(0, 2)], None),
                ('net', [summary(2), summary(4, 1), summary(2)], ids[1]),
                ('harm', [summary(5, 3), summary(2), summary(1)], ids[1]),
                ('order', [summary(2), summary(2), summary(2)], ids[0])):
            with self.subTest(name=name):
                path = self.screen(name, scores)
                selection = study.p.read(path / 'selection.json')
                self.assertEqual(selection['selected'], expected)
                body = {k: v for k, v in selection.items() if k != 'selection_sha256'}
                self.assertEqual(selection['selection_sha256'], study.p.digest(body))
                for cid in ids:
                    self.assertEqual(selection['comparison_sha256'][cid],
                                     study.p.sha(path / f'screen_{cid}_comparison.json'))

    def test_confirmation_significance_is_not_pooled_with_screen(self):
        path = self.screen('case', [summary(12), summary(0), summary(0)])
        decision = self.confirmation(path, summary(4))
        self.assertTrue(decision['repeated_positive_gate'])
        self.assertEqual(decision['confirmation_one_sided_exact_p'], .0625)
        self.assertFalse(decision['stronger_confirmed_gain_gate'])
        self.assertEqual(decision['status'], 'repeated_positive_exploratory')
        self.assertFalse(decision['training_started'])
        self.assertFalse(decision['default_policy_replaced'])

    def test_five_clean_confirmation_gains_pass_stronger_gate(self):
        path = self.screen('case', [summary(2), summary(0), summary(0)])
        decision = self.confirmation(path, summary(5))
        self.assertTrue(decision['repeated_positive_gate'])
        self.assertTrue(decision['stronger_confirmed_gain_gate'])
        self.assertEqual(decision['confirmation_one_sided_exact_p'], .03125)
        self.assertFalse((path / 'model').exists())

    def test_failed_gates_cannot_be_rescued_by_other_statistics(self):
        for name, screen, confirm in (
                ('confirmation_one', summary(10), summary(1)),
                ('combined_four', summary(2), summary(3, 1)),
                ('execution_failure', summary(2), summary(5, failures=1))):
            with self.subTest(name=name):
                path = self.screen(name, [screen, summary(0), summary(0)])
                decision = self.confirmation(path, confirm)
                self.assertFalse(decision['repeated_positive_gate'])
                self.assertFalse(decision['stronger_confirmed_gain_gate'])
                self.assertEqual(decision['status'], 'not_admitted')

    def test_screen_comparison_cannot_change_after_selection(self):
        path = self.screen('case', [summary(2), summary(0), summary(0)])
        comparison_path = path / f'screen_{self.cid}_comparison.json'
        changed = study.p.read(comparison_path)
        changed['summary']['net_wins'] = 3
        comparison_path.write_text(json.dumps(changed))
        with self.assertRaises(AssertionError):
            study.frozen_selection(path)

    def test_screen_results_cannot_be_reused_as_confirmation(self):
        path = self.screen('case', [summary(5), summary(0), summary(0)])
        result = study.p.read(path / f'screen_{self.cid}_comparison.json')
        with self.assertRaises(AssertionError):
            study.confirm(path, self.cid, result)
        self.assertFalse((path / 'confirmation_decision.json').exists())


if __name__ == '__main__':
    unittest.main()
