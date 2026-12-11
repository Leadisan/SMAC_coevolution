"""Synthetic complete logs exercise causal and accounting failures without SC2."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit


CID = 'local_2'


def fixture(path, arm, *, opportunity=True, select=True):
    path.mkdir()
    (path / 'replays').mkdir()
    (path / 'replays/episode-0001.SC2Replay').write_bytes(b'synthetic replay')
    env = {'step_mul': 8, 'capability_config': {'n_units': 2}}
    scenario = {'test_scene': 1}
    manifest = {'version': 1, 'seed': 100, 'env_args': env,
                'episodes': [{'index': 0, 'sc2_seed': 100, 'episode_config': scenario,
                              'sha256': audit.digest(scenario)}]}
    manifest['sha256'] = audit.digest(manifest)
    selected = CID if opportunity and select and arm not in ('base', 'plain') else 'BASE'
    win = selected != 'BASE'
    record = {'episode': 1, 'scenario_sha256': audit.digest(scenario), 'initial_state_sha256': 'initial',
              'outcome': 'win' if win else 'loss', 'steps': 2, 'reward': float(win),
              'replay': str(path / 'replays/episode-0001.SC2Replay')}
    metadata = {'manifest_sha256': manifest['sha256'], 'source_hashes': {'a.py': 'hash'},
                'versions': {'SC2': '4.10'}, 'env_args': env, 'skill_parameters': {'max_steps': 4},
                'round2_experiment': {'arm': arm, 'candidate_id': None if arm in ('base', 'plain') else CID,
                                     'split': 'screen', 'protocol_sha256': 'protocol',
                                     'source_hashes': {'round2.py': 'hash'},
                                     'model_sha256': 'model' if arm == 'model' else None}}
    summary = {'status': 'complete', 'error': None, 'completed_episodes': 1, 'expected_episodes': 1,
               'manifest_sha256': manifest['sha256'], 'outcomes': {'win': int(win), 'loss': int(not win),
                                                                 'draw': 0, 'timeout': 0},
               'win_rate': float(win)}
    events = [{'event': 'episode_started', 'episode': 1, 'scenario_sha256': audit.digest(scenario),
               'initial_state_sha256': 'initial', 'game_loop': 0, 'game_version': '4.10'}]
    for step in range(2):
        payload = {'state': {'game_loop': step * 8},
                   'questions': {f'u{i}': {'criteria': {'2': {}, '6': {}}} for i in range(2)}}
        actions = [6, 2] if win else [2, 2]
        decision = {'event': 'skill_step', 'episode': 1, 'step': step, 'game_loop': step * 8}
        if arm != 'plain':
            event = {'candidates': {CID: {'actions': [6, 2], 'features': {'x': .5}}},
                     'controlled_units': ['u0'], 'memory_sha256': 'memory', 'selected': selected}
            window = {'candidate_id': CID, 'step_index': step + 1, 'duration': 2, 'scope': 'local',
                      'controlled_units': ['u0'], 'baseline_actions': [2, 2], 'selected_actions': actions}
            decision['round2_router'] = {'opportunity': event if opportunity and step == 0 else None,
                                         'window': window if win else None}
        events.extend([{'event': 'skill_observation', 'episode': 1, 'step': step, 'payload': payload},
                       decision,
                       {'event': 'step', 'episode': 1, 'step': step + 1, 'game_loop': step * 8,
                        'actions': actions, 'reward': float(win and step == 1), 'terminated': step == 1,
                        'feedback': {'response_mapping': 'exact', 'from_game_loop': step * 8,
                                     'to_game_loop': (step + 1) * 8,
                                     'actors': {f'u{i}': {'requested_action_id': str(a),
                                                         'submission': 'accepted'}
                                                for i, a in enumerate(actions)}}}])
    events.append({'event': 'episode_completed', **record})
    for name, value in [('run', metadata), ('manifest', manifest), ('episodes', [record]), ('summary', summary)]:
        (path / f'{name}.json').write_text(json.dumps(value))
    save_events(path, events)
    return path


def save_events(path, events):
    (path / 'events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))


def mutate(path, transform):
    with (path / 'events.jsonl').open() as stream:
        events = [json.loads(line) for line in stream]
    transform(events)
    save_events(path, events)


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def pair(self, **kwargs):
        return fixture(self.root / 'base', 'base', **kwargs), fixture(self.root / 'candidate', CID, **kwargs)

    def test_complete_pair_and_second_step_execution_failure_retained(self):
        base, other = self.pair()
        def reject_second(events):
            next(e for e in events if e['event'] == 'step' and e['step'] == 2)['feedback']['actors']['u0']['submission'] = 'rejected'
        mutate(other, reject_second)
        result = audit.compare(base, other)
        self.assertEqual(result['summary']['net_wins'], 1)
        self.assertEqual(result['summary']['execution_failure_commands'], 1)
        self.assertEqual(len(result['rows']), 1)
        self.assertFalse(result['rows'][0]['execution_success'])
        self.assertEqual(result['rows'][0]['actual_window_steps'], 2)

    def test_no_opportunity_preserves_denominator_without_label(self):
        result = audit.compare(*self.pair(opportunity=False))
        self.assertEqual(result['n_pairs'], 1)
        self.assertEqual(result['rows'], [])
        self.assertEqual(result['summary']['no_opportunity_games'], 1)
        self.assertIsNone(result['summary']['paired_bootstrap_95'])

    def test_model_rejection_and_plain_identity(self):
        base = fixture(self.root / 'base', 'base')
        model = fixture(self.root / 'model', 'model', select=False)
        plain = fixture(self.root / 'plain', 'plain')
        self.assertEqual(audit.compare(base, model)['rows'], [])
        self.assertTrue(audit.compare(plain, base, identity=True)['identity'])

    def test_duplicate_observation_is_not_silently_overwritten(self):
        base, other = self.pair()
        mutate(other, lambda events: events.append(copy.deepcopy(next(e for e in events if e['event'] == 'skill_observation'))))
        with self.assertRaisesRegex(audit.AuditError, 'duplicate step'):
            audit.compare(base, other)

    def test_prefix_mismatch_stops_comparison(self):
        base, other = self.pair()
        def mismatch(events):
            next(e for e in events if e['event'] == 'skill_observation')['payload']['unexpected'] = 1
        mutate(other, mismatch)
        with self.assertRaisesRegex(audit.AuditError, 'observed prefix mismatch'):
            audit.compare(base, other)

    def test_window_cannot_modify_uncontrolled_unit(self):
        base, other = self.pair()
        def leak(events):
            event = next(e for e in events if e['event'] == 'step' and e['step'] == 2)
            event['actions'][1] = 6
            event['feedback']['actors']['u1']['requested_action_id'] = '6'
            decision = next(e for e in events if e['event'] == 'skill_step' and e['step'] == 1)
            decision['round2_router']['window']['selected_actions'][1] = 6
        mutate(other, leak)
        with self.assertRaisesRegex(audit.AuditError, 'uncontrolled unit'):
            audit.compare(base, other)

    def test_episode_truncation_cannot_be_hidden_by_zip(self):
        base, other = self.pair()
        (other / 'episodes.json').write_text('[]')
        with self.assertRaisesRegex(audit.AuditError, 'manifest/episode count'):
            audit.compare(base, other)

    def test_summary_is_recomputed(self):
        base, other = self.pair()
        summary = audit.read(other / 'summary.json')
        summary['win_rate'] = 0.
        (other / 'summary.json').write_text(json.dumps(summary))
        with self.assertRaisesRegex(audit.AuditError, 'summary win rate'):
            audit.compare(base, other)


if __name__ == '__main__':
    unittest.main()
