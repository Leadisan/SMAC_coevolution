"""Recorded-observation proposal and manager-commit checks; no SC2 runs."""
import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from skill_evolution.round3 import executors as ex

pilot = ex.pilot
MODULE = sys.modules[pilot.BASE_MANAGER.__module__]
ORIGINAL = MODULE.allocate_adaptive_focus_fire
PRESET = {'max_steps': 4, 'combat_params': {
    'window_fire': True, 'range_preserving_move': True, 'target_scoring': True}}
FIXTURE = ROOT / 'artifacts/skill_evolution/pilot_v2_20261108/development/base/events.jsonl'


@unittest.skipUnless(FIXTURE.exists(), 'first-round observations are absent')
class ExecutorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {cid: [] for cid in ex.CANDIDATES}
        manager = pilot.BASE_MANAGER(**PRESET)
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

                def capture(state, n, **kwargs):
                    result = ORIGINAL(state, n, **kwargs)
                    captured.update(state=copy.deepcopy(state), baseline=copy.deepcopy(result),
                                    kwargs=copy.deepcopy(kwargs))
                    return result

                with patch.object(MODULE, 'allocate_adaptive_focus_fire', capture):
                    manager.step(payload, 5)
                captured.update(payload=payload, before=before)
                for cid in ex.CANDIDATES:
                    if len(cls.cases[cid]) < 8 and cls.propose(cid, captured)['eligible']:
                        cls.cases[cid].append(captured)
                if all(len(cases) >= 8 for cases in cls.cases.values()):
                    break
        for cid, cases in cls.cases.items():
            if len(cases) < 2:
                raise AssertionError(f'insufficient real proposal fixtures for {cid}: {len(cases)}')

    @staticmethod
    def propose(cid, case, plan=None):
        return ex.propose(cid, case['state'], case['baseline'], case['kwargs'], plan=plan)

    def assert_budget_consistent(self, state, result, params):
        predicted = {target: 0.0 for target in state['visible_enemies']}
        for actor, target in result['attack_assignments'].items():
            self.assertEqual(result['actions'][int(actor[1:])], 6 + int(target[1:]))
            self.assertIn(result['roles'][actor], ('attack', 'all_in_attack'))
            relation = state['relations'][actor][target]
            if ex.FOCUS._countable(state, actor, target, relation, params):
                damage = ex.FOCUS.expected_damage(state, actor, target, params)
                if damage is not None:
                    predicted[target] += damage
        self.assertEqual(result['predicted_damage'], {e: round(d, 2) for e, d in predicted.items()})
        for target, damage in predicted.items():
            self.assertAlmostEqual(result['predicted_damage'][target],
                                   result['immediate_damage'][target] + result['window_only_damage'][target],
                                   places=2)
            self.assertEqual(result['estimated_overkill'][target],
                             round(max(0, damage - ex.FOCUS.effective_health(state['visible_enemies'][target])), 2))

    def test_real_proposals_are_immutable_local_legal_and_budget_consistent(self):
        for cid, cases in self.cases.items():
            for case in cases:
                original = copy.deepcopy((case['state'], case['baseline'], case['kwargs']))
                proposal = self.propose(cid, case)
                self.assertEqual((case['state'], case['baseline'], case['kwargs']), original)
                self.assertTrue(proposal['eligible'])
                self.assertFalse(proposal['done'])
                result, plan = proposal['result'], proposal['plan']
                json.dumps(plan, allow_nan=False)
                changed = [f'u{i}' for i, (a, b) in enumerate(zip(case['baseline']['actions'], result['actions']))
                           if a != b]
                self.assertEqual(proposal['changed_units'], changed)
                self.assertLessEqual(set(changed), set(plan['controlled_units']))
                for i, action in enumerate(result['actions']):
                    actor = f'u{i}'
                    question = case['payload']['questions'].get(actor)
                    if question:
                        self.assertIn(str(action), question['criteria'])
                    else:
                        self.assertEqual(action, 0)
                    if actor not in plan['controlled_units']:
                        self.assertEqual(action, case['baseline']['actions'][i])
                        self.assertEqual(result['roles'].get(actor), case['baseline']['roles'].get(actor))
                        self.assertEqual(result['attack_assignments'].get(actor),
                                         case['baseline']['attack_assignments'].get(actor))
                params = {**case['kwargs']['parameters'], 'accurate_damage': cid == 'precision_volley'}
                self.assert_budget_consistent(case['state'], result, params)

    def test_kite_requires_real_safety_improvement_and_respects_existing_retreat_cap(self):
        for case in self.cases['cooldown_kite']:
            proposal = self.propose('cooldown_kite', case)
            for actor in proposal['changed_units']:
                info = proposal['facts']['moves'][actor]
                self.assertGreater(info['cooldown_loops'], case['state']['step_mul'])
                self.assertLess(info['threat_after'], info['threat_before'])
                self.assertIn(actor, case['baseline']['attack_assignments'])
                self.assertEqual(proposal['result']['roles'][actor], 'retreat')
                self.assertNotIn(actor, proposal['result']['attack_assignments'])
                self.assertIn(proposal['result']['actions'][int(actor[1:])], (2, 3, 4, 5))
            capped = copy.deepcopy(case)
            for actor in capped['baseline']['attack_assignments']:
                capped['kwargs']['unit_states'].setdefault(actor, {})['retreat_steps'] = 2
            rejected = self.propose('cooldown_kite', capped)
            self.assertFalse(rejected['eligible'])
            self.assertTrue(rejected['done'])
            self.assertEqual(rejected['result'], capped['baseline'])
            # Actor scope cannot grow if other currently eligible units appear.
            plan = copy.deepcopy(proposal['plan'])
            plan['controlled_units'] = plan['controlled_units'][:1]
            saved = copy.deepcopy(plan)
            active = self.propose('cooldown_kite', case, plan)
            self.assertEqual(plan, saved)
            self.assertEqual(active['plan']['controlled_units'], saved['controlled_units'])
            self.assertLessEqual(set(active['changed_units']), set(saved['controlled_units']))

    def test_shot_commit_fixed_target_continues_without_disagreement_until_observed_restart(self):
        for case in self.cases['shot_commit'][:4]:
            first = self.propose('shot_commit', case)
            plan = first['plan']
            actor = plan['controlled_units'][0]
            target = plan['targets'][actor]
            self.assertEqual(len(plan['controlled_units']), 1)
            self.assertGreaterEqual(first['facts']['initial_health_fraction'], .30)
            future = copy.deepcopy(case)
            future['state']['game_loop'] += future['state']['step_mul']
            future['state']['allies'][actor]['weapon_cooldown_loops'] = max(
                0.0, plan['last_cooldown'] - future['state']['step_mul'])
            # A future base controller may agree with the committed action;
            # this must not terminate the promised observation-based window.
            future['baseline'] = copy.deepcopy(first['result'])
            snapshot = copy.deepcopy(plan)
            ongoing = self.propose('shot_commit', future, plan)
            self.assertEqual(plan, snapshot)
            self.assertEqual(ongoing['changed_units'], [])
            self.assertFalse(ongoing['done'])
            self.assertTrue(ongoing['eligible'])
            self.assertEqual(ongoing['plan']['targets'], {actor: target})
            self.assertEqual(ongoing['plan']['controlled_units'], [actor])

            # It also retains the fixed target if BASE assigns another legal
            # target later; the actor remains attack, not a new retreat event.
            other = [e for e, relation in future['state']['relations'][actor].items()
                     if relation.get('smac_attack_available') and e != target]
            if other:
                diverted = copy.deepcopy(future)
                diverted['baseline']['actions'][int(actor[1:])] = 6 + int(other[0][1:])
                diverted['baseline']['attack_assignments'][actor] = other[0]
                locked = self.propose('shot_commit', diverted, plan)
                self.assertEqual(locked['result']['attack_assignments'][actor], target)
                self.assertEqual(locked['result']['roles'][actor], 'attack')

            shot = copy.deepcopy(future)
            shot['state']['allies'][actor]['weapon_cooldown_loops'] += 1.0
            ended = self.propose('shot_commit', shot, plan)
            self.assertTrue(ended['done'])
            self.assertEqual(ended['facts']['reason'], 'observed_cooldown_restart')
            self.assertTrue(ended['facts']['shot_proxy'])
            self.assertEqual(ended['result'], shot['baseline'])
            no_previous_order = {**plan, 'last_submitted_attack': False}
            not_shot = self.propose('shot_commit', shot, no_previous_order)
            self.assertFalse(not_shot['done'])
            self.assertFalse(not_shot['facts']['shot_proxy'])

            invalid = copy.deepcopy(future)
            invalid['state']['relations'][actor][target]['smac_attack_available'] = False
            stopped = self.propose('shot_commit', invalid, plan)
            self.assertTrue(stopped['done'])
            self.assertEqual(stopped['result'], invalid['baseline'])

    def test_precision_preserves_roles_and_exits_when_new_attackers_appear(self):
        for case in self.cases['precision_volley']:
            proposal = self.propose('precision_volley', case)
            self.assertEqual(proposal['result']['roles'], case['baseline']['roles'])
            self.assertEqual(set(proposal['plan']['controlled_units']), set(case['baseline']['attack_assignments']))
            self.assertTrue(proposal['result']['accurate_damage_enabled'])
            self.assertTrue(proposal['result']['damage_model']['enabled'])
            # Removing an existing attacker from a previously fixed scope
            # models a new attack participant appearing after initiation.
            plan = copy.deepcopy(proposal['plan'])
            if len(plan['controlled_units']) < 2:
                continue
            outsider = plan['controlled_units'].pop()
            ended = self.propose('precision_volley', case, plan)
            self.assertTrue(ended['done'])
            self.assertEqual(ended['facts']['reason'], 'new_attacker_outside_initial_scope')
            self.assertEqual(ended['facts']['new_attackers'], [outsider])
            self.assertEqual(ended['result'], case['baseline'])

    def test_complete_results_commit_real_roles_moves_and_fire_memory(self):
        for cid, cases in self.cases.items():
            for case in cases[:3]:
                manager = copy.deepcopy(case['before'])
                captured = {}

                def wrapped(state, n, **kwargs):
                    baseline = ORIGINAL(state, n, **kwargs)
                    proposal = ex.propose(cid, state, baseline, kwargs)
                    captured.update(proposal)
                    return proposal['result']

                with patch.object(MODULE, 'allocate_adaptive_focus_fire', wrapped):
                    actions, telemetry = manager.step(case['payload'], 5)
                self.assertTrue(captured['eligible'])
                self.assertEqual(actions, captured['result']['actions'])
                self.assertEqual(manager.target_assignments, captured['result']['attack_assignments'])
                for actor in captured['changed_units']:
                    self.assertEqual(manager.unit_states[actor]['role'], captured['result']['roles'][actor])
                    if cid == 'cooldown_kite':
                        self.assertEqual(manager._last_move[actor], actions[int(actor[1:])])
                        self.assertGreaterEqual(manager.unit_states[actor]['retreat_steps'], 1)
                    elif cid == 'shot_commit':
                        self.assertEqual(manager.unit_states[actor]['retreat_steps'], 0)
                        self.assertEqual(manager.unit_states[actor]['recover_steps'], 0)
                        self.assertEqual(manager._last_move.get(actor), case['before']._last_move.get(actor))
                self.assertEqual(manager.stats['predicted_damage'],
                                 case['before'].stats['predicted_damage'] +
                                 sum(captured['result']['predicted_damage'].values()))
                if cid == 'precision_volley':
                    self.assertTrue(telemetry['accurate_damage_enabled'])
                self.assertIs(MODULE.allocate_adaptive_focus_fire, ORIGINAL)


if __name__ == '__main__':
    unittest.main()
