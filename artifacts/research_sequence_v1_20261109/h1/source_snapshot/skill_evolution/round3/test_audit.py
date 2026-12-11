"""Offline adversarial logs for multi-window package auditing."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

_spec = importlib.util.spec_from_file_location('_round3_audit_test_subject', Path(__file__).with_name('audit.py'))
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)
CID = 'cooldown_kite'
OTHER = 'precision_volley'


def write_json(path, value):
    path.write_text(json.dumps(value))


def save_events(path, events):
    (path / 'events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))


def mutate(path, transform):
    events = [json.loads(line) for line in (path / 'events.jsonl').read_text().splitlines()]
    transform(events)
    save_events(path, events)


def fixture(path, arm, *, schedule=None, noop=False):
    path.mkdir()
    (path / 'replays').mkdir()
    (path / 'replays/episode-0001.SC2Replay').write_bytes(b'synthetic replay')
    schedule = [[2, 3, 4, 5], [8, 9], [12, 13, 14, 15]] if schedule is None else schedule
    n_steps = max(max(window) for window in schedule) + 1
    active = arm == CID and not noop
    win = active
    env = {'step_mul': 8, 'capability_config': {'n_units': 2}}
    scenario = {'test_scene': 1}
    digest = audit._core.digest
    manifest = {'version': 1, 'seed': 100, 'env_args': env,
                'episodes': [{'index': 0, 'sc2_seed': 100, 'episode_config': scenario,
                              'sha256': digest(scenario)}]}
    manifest['sha256'] = digest(manifest)
    record = {'episode': 1, 'scenario_sha256': digest(scenario), 'initial_state_sha256': 'initial',
              'outcome': 'win' if win else 'loss', 'steps': n_steps, 'reward': float(win),
              'replay': str(path / 'replays/episode-0001.SC2Replay')}
    metadata = {'manifest_sha256': manifest['sha256'], 'source_hashes': {'a.py': 'hash'},
                'versions': {'SC2': '4.10'}, 'env_args': env, 'skill_parameters': {'max_steps': 4},
                'round3_experiment': {'arm': arm, 'candidate_id': CID if arm == CID else None,
                                     'split': 'screen', 'protocol_sha256': 'protocol',
                                     'source_hashes': {'round3.py': 'hash'}}}
    summary = {'status': 'complete', 'error': None, 'completed_episodes': 1, 'expected_episodes': 1,
               'manifest_sha256': manifest['sha256'], 'outcomes': {'win': int(win), 'loss': int(not win),
                                                                 'draw': 0, 'timeout': 0},
               'win_rate': float(win)}
    events = [{'event': 'episode_started', 'episode': 1, 'scenario_sha256': digest(scenario),
               'initial_state_sha256': 'initial', 'game_loop': 0, 'game_version': '4.10'}]
    for step in range(n_steps):
        payload = {'state': {'game_loop': step * 8},
                   'questions': {f'u{i}': {'criteria': {'2': {}, '6': {}}} for i in range(2)}}
        proposals = {}
        if step == 0:
            proposals[OTHER] = {'actions': [2, 6], 'controlled_units': ['u1'],
                                'features': {'x': 0.}, 'facts': {'different_event': True}}
        if not noop and step in [window[0] for window in schedule]:
            proposals[CID] = {'actions': [6, 2], 'controlled_units': ['u0'],
                              'features': {'x': .5}, 'facts': {'ready': True}}
        window = None
        if active:
            for aid, slots in enumerate(schedule, 1):
                if step in slots:
                    window = {'candidate_id': CID, 'activation_id': aid, 'slot': slots.index(step) + 1,
                              'max_slots': 4, 'controlled_units': ['u0'], 'baseline_actions': [2, 2],
                              'selected_actions': [6, 2], 'changed_units': ['u0']}
        end = None
        if active:
            for aid, slots in enumerate(schedule, 1):
                # Both legal end-marker forms; the last activation is censored
                # by episode termination and needs no artificial close event.
                if aid < len(schedule) and step == slots[-1] + (aid == 1):
                    end = {'activation_id': aid, 'reason': 'shot_proxy' if aid == 1 else 'ineligible'}
        actions = window['selected_actions'] if window else [2, 2]
        decision = {'event': 'skill_step', 'episode': 1, 'step': step, 'game_loop': step * 8}
        if arm != 'plain':
            decision['round3_router'] = {'proposals': proposals, 'memory_sha256': 'memory',
                                        'selected_now': CID if window else 'BASE', 'window': window,
                                        'window_end': end,
                                        'activation_count': sum(step >= slots[0] for slots in schedule) if active else 0}
        # A native manager boundary inside a longer external window is allowed.
        if step == 3:
            decision['termination_reason'] = 'max_steps'
        events.extend([{'event': 'skill_observation', 'episode': 1, 'step': step, 'payload': payload},
                       decision,
                       {'event': 'step', 'episode': 1, 'step': step + 1, 'game_loop': step * 8,
                        'actions': actions, 'reward': float(win and step == n_steps - 1),
                        'terminated': step == n_steps - 1,
                        'feedback': {'response_mapping': 'exact', 'from_game_loop': step * 8,
                                     'to_game_loop': (step + 1) * 8,
                                     'actors': {f'u{i}': {'requested_action_id': str(a),
                                                         'submission': 'accepted'}
                                                for i, a in enumerate(actions)}}}])
    events.append({'event': 'episode_completed', **record})
    for name, value in [('run', metadata), ('manifest', manifest), ('episodes', [record]), ('summary', summary)]:
        write_json(path / f'{name}.json', value)
    save_events(path, events)
    return path


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def pair(self, **kwargs):
        return fixture(self.root / 'base', 'base', **kwargs), fixture(self.root / 'candidate', CID, **kwargs)

    def test_three_activations_produce_one_package_label(self):
        result = audit.compare(*self.pair())
        self.assertEqual(result['n_pairs'], 1)
        self.assertEqual(len(result['rows']), 1)
        self.assertEqual(result['rows'][0]['step'], 2)  # Another candidate was eligible at step 0.
        self.assertEqual(result['rows'][0]['activation_count'], 3)
        self.assertEqual(result['rows'][0]['window_slots'], 10)
        self.assertEqual(result['rows'][0]['delta_win'], 1)
        self.assertEqual(result['summary']['total_activations'], 3)
        self.assertEqual(result['summary']['exact_mcnemar_one_sided_gain_p'], .5)

    def test_late_activation_rejection_is_retained(self):
        base, other = self.pair()
        def reject(events):
            event = next(e for e in events if e['event'] == 'step' and e['step'] == 15)
            event['feedback']['actors']['u0']['submission'] = 'rejected'
        mutate(other, reject)
        result = audit.compare(base, other)
        self.assertEqual(len(result['rows']), 1)
        self.assertEqual(result['rows'][0]['delta_win'], 1)
        self.assertFalse(result['rows'][0]['execution_success'])
        self.assertEqual(result['rows'][0]['execution_failures'][0]['activation_id'], 3)

    def test_noop_identity_does_not_require_other_candidates_ineligible(self):
        result = audit.compare(*self.pair(noop=True))
        self.assertEqual(result['rows'], [])
        self.assertEqual(result['summary']['no_opportunity_games'], 1)
        self.assertIsNone(result['summary']['paired_bootstrap_95'])
        self.assertEqual(result['summary']['exact_mcnemar_one_sided_gain_p'], 1.)

    def test_plain_base_identity(self):
        plain = fixture(self.root / 'plain', 'plain')
        base = fixture(self.root / 'base', 'base')
        self.assertTrue(audit.compare(plain, base, identity=True)['identity'])

    def test_gap_requires_two_base_steps(self):
        with self.assertRaisesRegex(audit.AuditError, 'insufficient BASE gap'):
            audit.compare(*self.pair(schedule=[[2], [4]]))

    def test_first_eligible_proposal_cannot_be_skipped(self):
        base, other = self.pair()
        def earlier(events):
            start = next(e for e in events if e['event'] == 'skill_step' and e['step'] == 0)
            later = next(e for e in events if e['event'] == 'skill_step' and e['step'] == 2)
            start['round3_router']['proposals'][CID] = copy.deepcopy(later['round3_router']['proposals'][CID])
        mutate(other, earlier)
        with self.assertRaisesRegex(audit.AuditError, 'first eligible'):
            audit.compare(base, other)

    def test_window_cannot_recruit_another_unit(self):
        base, other = self.pair()
        def change_membership(events):
            event = next(e for e in events if e['event'] == 'skill_step' and e['step'] == 4)
            event['round3_router']['window']['controlled_units'].append('u1')
        mutate(other, change_membership)
        with self.assertRaisesRegex(audit.AuditError, 'actor drift'):
            audit.compare(base, other)

    def test_fifth_slot_is_forbidden(self):
        base, other = self.pair()
        def fifth(events):
            event = next(e for e in events if e['event'] == 'skill_step' and e['step'] == 5)
            event['round3_router']['window']['slot'] = 5
        mutate(other, fifth)
        with self.assertRaisesRegex(audit.AuditError, 'slot exceeds bound'):
            audit.compare(base, other)

    def test_fourth_activation_is_forbidden(self):
        base, other = self.pair()
        def fourth(events):
            event = next(e for e in events if e['event'] == 'skill_step' and e['step'] == 12)
            event['round3_router']['window']['activation_id'] = 4
        mutate(other, fourth)
        with self.assertRaisesRegex(audit.AuditError, 'activation count exceeds bound'):
            audit.compare(base, other)

    def test_prefix_memory_mismatch_is_fatal(self):
        base, other = self.pair()
        def change_memory(events):
            next(e for e in events if e['event'] == 'skill_step' and e['step'] == 1)['round3_router']['memory_sha256'] = 'different'
        mutate(other, change_memory)
        with self.assertRaisesRegex(audit.AuditError, 'prefix manager memory'):
            audit.compare(base, other)

    def test_changed_unit_telemetry_must_match_actions(self):
        base, other = self.pair()
        def falsify(events):
            next(e for e in events if e['event'] == 'skill_step' and e['step'] == 4)['round3_router']['window']['changed_units'] = []
        mutate(other, falsify)
        with self.assertRaisesRegex(audit.AuditError, 'changed_units mismatch'):
            audit.compare(base, other)


if __name__ == '__main__':
    unittest.main()
