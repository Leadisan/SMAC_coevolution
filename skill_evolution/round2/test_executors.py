"""Offline checks against actual first-round observations; no SC2 launch."""
import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from skill_evolution.round2 import executors

pilot = executors.pilot
MANAGER_MODULE = sys.modules[pilot.BASE_MANAGER.__module__]
ORIGINAL_ALLOCATOR = MANAGER_MODULE.allocate_adaptive_focus_fire
FIXTURE = ROOT / 'artifacts/skill_evolution/pilot_v2_20261108/development/base/events.jsonl'
PRESET = {key: True for key in executors.REQUIRED_FLAGS}


@unittest.skipUnless(FIXTURE.exists(), 'first-round real trajectory fixture is absent')
class LocalExecutorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = []
        manager = pilot.BASE_MANAGER(max_steps=4, combat_params=PRESET)
        with FIXTURE.open() as stream:
            for line in stream:
                event = json.loads(line)
                if event['event'] == 'episode_started':
                    manager.reset()
                if event['event'] != 'skill_observation':
                    continue
                payload = event['payload']
                if not manager.active:
                    manager.select('adaptive_focus_fire', posture='balanced')
                before = copy.deepcopy(manager)
                captured = {}

                def capture(state, n_agents, **kwargs):
                    result = ORIGINAL_ALLOCATOR(state, n_agents, **kwargs)
                    captured.update(state=copy.deepcopy(state), result=copy.deepcopy(result),
                                    kwargs=copy.deepcopy(kwargs))
                    return result

                with patch.object(MANAGER_MODULE, 'allocate_adaptive_focus_fire', capture):
                    manager.step(payload, 5)
                if captured['result']['retreat_units']:
                    captured.update(before=before, payload=payload)
                    changed, details = cls.apply_case(captured)
                    if details['changed_units']:
                        cls.cases.append(captured)
                if len(cls.cases) >= 24:
                    break
        if len(cls.cases) < 8:
            raise AssertionError(f'expected several actual retreat opportunities, got {len(cls.cases)}')

    @staticmethod
    def apply_case(case, controlled=None):
        kwargs = case['kwargs']
        return executors.local_result(
            case['state'], case['result'], unit_states=kwargs['unit_states'],
            parameters=kwargs['parameters'], previous_assignments=kwargs['previous_attack_assignments'],
            controlled_units=case['result']['retreat_units'] if controlled is None else controlled)

    def test_real_proposals_are_local_legal_and_do_not_mutate_inputs(self):
        changed_count = 0
        for case in self.cases:
            snapshot = copy.deepcopy((case['state'], case['result'], case['kwargs']))
            controlled = case['result']['retreat_units'][:1]
            result, details = self.apply_case(case, controlled)
            self.assertEqual((case['state'], case['result'], case['kwargs']), snapshot)
            self.assertLessEqual(set(details['changed_units']), set(controlled))
            changed_count += len(details['changed_units'])
            for i, (old, new) in enumerate(zip(case['result']['actions'], result['actions'])):
                actor = f'u{i}'
                if actor not in details['changed_units']:
                    self.assertEqual(new, old)
                    self.assertEqual(result['attack_assignments'].get(actor),
                                     case['result']['attack_assignments'].get(actor))
                else:
                    self.assertIn(str(new), case['payload']['questions'][actor]['criteria'])
                    self.assertEqual(result['roles'][actor], 'attack')
                    self.assertNotIn(actor, result['retreat_units'])
                    self.assertNotIn(actor, result['retreat_actions'])
                    self.assertNotIn(actor, result['retreat_reasons'])
                    self.assertEqual(new, 6 + int(result['attack_assignments'][actor][1:]))
            self.assertEqual(details['baseline_actions'], case['result']['actions'])
            self.assertEqual(details['selected_actions'], result['actions'])
        self.assertGreater(changed_count, 0)

    def test_actual_assignments_define_damage_and_residual_target_choice(self):
        for case in self.cases:
            result, details = self.apply_case(case)
            state, params = case['state'], case['kwargs']['parameters']
            expected = {enemy: 0.0 for enemy in state['visible_enemies']}
            for actor, enemy in result['attack_assignments'].items():
                relation = state['relations'][actor][enemy]
                if executors.FOCUS._countable(state, actor, enemy, relation, params):
                    damage = executors.FOCUS.expected_damage(state, actor, enemy, params)
                    if damage is not None:
                        expected[enemy] += damage
            self.assertEqual(result['predicted_damage'], {e: round(d, 2) for e, d in expected.items()})
            for enemy, damage in expected.items():
                self.assertAlmostEqual(result['predicted_damage'][enemy],
                                       result['immediate_damage'][enemy] + result['window_only_damage'][enemy],
                                       places=2)
                hp = state['visible_enemies'][enemy]['health'] + state['visible_enemies'][enemy]['shield']
                self.assertEqual(result['estimated_overkill'][enemy], round(max(0, damage - hp), 2))
            # First changed actor must use the first legal unfilled target,
            # falling back to the first legal target only if every budget is full.
            actor = details['changed_units'][0]
            legal = [enemy for enemy in details['target_priority']
                     if state['relations'][actor].get(enemy, {}).get('smac_attack_available')]
            unfilled = [enemy for enemy in legal if details['reserved_damage'][enemy]
                        < executors.FOCUS.effective_health(state['visible_enemies'][enemy])]
            self.assertEqual(result['attack_assignments'][actor], (unfilled or legal)[0])

    def test_manager_commits_selected_roles_and_never_unexecuted_retreat(self):
        for case in self.cases[:12]:
            alternative = copy.deepcopy(case['before'])
            controlled = case['result']['retreat_units'][:1]
            trace = {}

            def candidate(state, n_agents, **kwargs):
                result = ORIGINAL_ALLOCATOR(state, n_agents, **kwargs)
                modified, details = executors.local_result(
                    state, result, unit_states=kwargs['unit_states'], parameters=kwargs['parameters'],
                    previous_assignments=kwargs['previous_attack_assignments'], controlled_units=controlled)
                trace.update(result=copy.deepcopy(modified), details=details)
                return modified

            with patch.object(MANAGER_MODULE, 'allocate_adaptive_focus_fire', candidate):
                actions, telemetry = alternative.step(case['payload'], 5)
            self.assertEqual(actions, trace['result']['actions'])
            self.assertEqual(alternative.target_assignments, trace['result']['attack_assignments'])
            for actor in trace['details']['changed_units']:
                self.assertEqual(alternative.unit_states[actor]['role'], 'attack')
                self.assertEqual(alternative.unit_states[actor]['retreat_steps'], 0)
                self.assertEqual(alternative.unit_states[actor]['recover_steps'], 0)
                self.assertEqual(alternative._last_move.get(actor), case['before']._last_move.get(actor))
                self.assertNotIn(actor, telemetry['retreat_units'])
            self.assertEqual(alternative.stats['adaptive_retreat_unit_steps'],
                             case['before'].stats['adaptive_retreat_unit_steps'] +
                             len(trace['result']['retreat_units']))
            self.assertIs(MANAGER_MODULE.allocate_adaptive_focus_fire, ORIGINAL_ALLOCATOR)

    def test_no_eligible_actor_is_exact_noop_and_incompatible_modes_fail(self):
        case = self.cases[0]
        result, details = self.apply_case(case, controlled=[])
        self.assertEqual(result, case['result'])
        self.assertEqual(details['changed_units'], [])
        for flag in (*executors.UNSUPPORTED_FLAGS, 'window_fire'):
            altered = copy.deepcopy(case)
            altered['kwargs']['parameters'][flag] = flag != 'window_fire'
            with self.assertRaises(ValueError, msg=flag):
                self.apply_case(altered)
        altered = copy.deepcopy(case)
        altered['result']['engagement_state_updates'] = {'u0': {'shot_proxy': True}}
        with self.assertRaises(ValueError):
            self.apply_case(altered)


if __name__ == '__main__':
    unittest.main()
