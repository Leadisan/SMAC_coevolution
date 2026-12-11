"""Offline tests for the predeclared selection, replication and stump fit."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import study


def rows(labels, values=None):
    values = list(range(len(labels))) if values is None else values
    result = []
    for i, (label, value) in enumerate(zip(labels, values)):
        features = dict.fromkeys(study.TRAIN_FEATURES, 0.)
        features[study.TRAIN_FEATURES[0]] = float(value)
        result.append({'group_id': f'group-{i}', 'delta_win': label,
                       'delta_reward': -1000 * label, 'features': features})
    return result


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cid = next(iter(study.rt.CANDIDATES))

    def tearDown(self):
        self.temp.cleanup()

    def prepare(self, name='case'):
        path = self.root / name
        path.mkdir()
        study.p.write(path / 'protocol.json', {'fixed': 'test protocol'})
        return path

    def admission_fixture(self, name='case', screen_net=1, replication_net=2,
                          count=12, failures=0, missing_extra=False):
        path = self.prepare(name)
        protocol = study.p.sha(path / 'protocol.json')
        study.p.write(path / 'selection.json', {'selected': self.cid, 'protocol_sha256': protocol})
        screen = {'candidate_id': self.cid, 'protocol_sha256': protocol,
                  'summary': {'net_wins': screen_net, 'execution_failure_games': failures}}
        study.p.write(path / f'screen_{self.cid}_comparison.json', screen)
        training = rows(([1] * 7 + [-1] * 5)[:count])
        if missing_extra:
            extra = copy.deepcopy(training[-1])
            extra['group_id'] = 'group-missing'
            extra['delta_win'] = 0
            extra['features'][study.TRAIN_FEATURES[0] + '_missing_fraction'] = 1.
            training.append(extra)
        result = {'candidate_id': self.cid, 'protocol_sha256': protocol,
                  'base': str(path / 'replication/base'), 'other': str(path / 'replication' / self.cid),
                  'summary': {'net_wins': replication_net, 'execution_failure_games': 0},
                  'rows': training, 'pairs': [{'delta_win': r['delta_win']} for r in training]}
        study.p.write(path / f'replication_{self.cid}_comparison.json', result)
        study.p.write(path / 'replication.json', {'episodes': [{'sha256': r['group_id']} for r in training]})
        return path, result

    def test_win_labels_define_split_and_reward_does_not(self):
        training = rows([1] * 6 + [-1] * 6)
        tree = study.fit_tree(training)
        self.assertEqual(tree['feature'], study.TRAIN_FEATURES[0])
        self.assertEqual(tree['threshold'], 5.5)
        self.assertEqual(tree['left']['gain_win'], 1.)
        self.assertEqual(tree['right']['gain_win'], -1.)
        reversed_rewards = copy.deepcopy(training)
        for row in reversed_rewards:
            row['delta_reward'] *= -1
        self.assertEqual(tree, study.fit_tree(reversed_rewards))

    def test_depth_is_one_even_when_children_can_be_split(self):
        tree = study.fit_tree(rows([1] * 6 + [-1] * 6 + [1] * 6 + [-1] * 6))
        self.assertIn('feature', tree)
        for child in (tree['left'], tree['right']):
            self.assertNotIn('feature', child)
            self.assertGreaterEqual(child['n_groups'], 6)
        self.assertEqual(tree['left']['n_groups'] + tree['right']['n_groups'], 24)

    def test_five_group_leaf_is_forbidden(self):
        tree = study.fit_tree(rows([1] * 5 + [-1] * 7, [0] * 5 + [1] * 7))
        self.assertNotIn('feature', tree)
        self.assertAlmostEqual(tree['gain_win'], -2 / 12)

    def test_reward_signal_cannot_create_a_split_without_win_signal(self):
        training = rows([0] * 12)
        for i, row in enumerate(training):
            row['delta_reward'] = i
        tree = study.fit_tree(training)
        self.assertNotIn('feature', tree)
        self.assertEqual(tree['gain_win'], 0)

    def test_selection_orders_net_wins_then_harm_then_fixed_order(self):
        ids = list(study.rt.CANDIDATES)
        for name, scores, expected in (
                ('net', [(2, 0), (2, 0), (3, 8), (3, 9)], ids[2]),
                ('harm', [(2, 4), (2, 1), (1, 0), (0, 0)], ids[1]),
                ('tie', [(1, 0)] * 4, ids[0]),
                ('none', [(0, 0), (-1, 1), (0, 0), (-2, 2)], None)):
            with self.subTest(name=name):
                path = self.prepare(name)
                results = {cid: {'summary': {'net_wins': net, 'lost_wins': lost}}
                           for cid, (net, lost) in zip(ids, scores)}
                study.select(path, results)
                self.assertEqual(study.p.read(path / 'selection.json')['selected'], expected)

    def test_gate_requires_positive_replication_combined_three_and_coverage(self):
        for name, args, expected in (
                ('passes', {}, True),
                ('combined_two', {'replication_net': 1}, False),
                ('replication_zero', {'replication_net': 0, 'screen_net': 4}, False),
                ('screen_zero', {'screen_net': 0, 'replication_net': 4}, False),
                ('too_few', {'count': 11}, False),
                ('execution_failure', {'failures': 1}, False)):
            with self.subTest(name=name):
                path, result = self.admission_fixture(name, **args)
                self.assertEqual(study.admit(path, self.cid, result), expected)

    def test_missing_feature_rows_remain_in_outcomes_but_not_fitting(self):
        path, result = self.admission_fixture(missing_extra=True)
        before = copy.deepcopy(result)
        self.assertTrue(study.admit(path, self.cid, result))
        self.assertEqual(result, before)
        admission = study.p.read(path / 'admission.json')
        self.assertEqual(admission['replication_rows'], 13)
        self.assertEqual(admission['complete_feature_rows'], 12)
        self.assertEqual(admission['excluded_training_groups'], ['group-missing'])
        study.fit(path, self.cid)
        model = study.p.read(path / 'model/model.json')
        self.assertEqual(len(model['training_groups']), 12)
        self.assertNotIn('group-missing', model['training_groups'])
        self.assertEqual(model['target'], 'candidate_win_minus_base_win')
        lock = study.p.read(path / 'model/freeze.json')
        self.assertEqual(lock['model_sha256'], study.p.sha(path / 'model/model.json'))
        self.assertEqual(lock['export_sha256'], study.p.sha(path / 'model/router_export.py'))

    def test_foreign_training_group_rejected(self):
        path, result = self.admission_fixture()
        self.assertTrue(study.admit(path, self.cid, result))
        manifest = study.p.read(path / 'replication.json')
        manifest['episodes'].pop()
        (path / 'replication.json').write_text(json.dumps(manifest))
        with self.assertRaises(AssertionError):
            study.fit(path, self.cid)
        self.assertFalse((path / 'model/model.json').exists())

    def test_feature_completeness_rejects_nonfinite_and_missing_values(self):
        complete = rows([0])[0]['features']
        self.assertTrue(study.rt.features_complete(complete))
        for value in (None, float('nan'), float('inf')):
            broken = {**complete, study.TRAIN_FEATURES[0]: value}
            self.assertFalse(study.rt.features_complete(broken))
        broken = dict(complete)
        del broken[study.TRAIN_FEATURES[0]]
        self.assertFalse(study.rt.features_complete(broken))


if __name__ == '__main__':
    unittest.main()
