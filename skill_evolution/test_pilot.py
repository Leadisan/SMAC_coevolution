import copy
import json
from pathlib import Path
import unittest

import pilot


class PilotTests(unittest.TestCase):
    def test_plain_shadow_identity_allows_added_opportunity_logs(self):
        root = pilot.ROOT / 'artifacts/skill_evolution/pilot_v1_20261108/smoke'
        if not (root/'plain/summary.json').exists():
            self.skipTest('real smoke fixture not present')
        result = pilot.compare(root/'plain', root/'base', identity=True)
        self.assertEqual(result['summary']['net_wins'], 0)
        self.assertTrue(result['identity'])

    def test_shadow_identity_and_single_opportunity(self):
        path = pilot.ROOT / 'artifacts/smac_skills/smoke_20261108T100903_seed7001/adaptive_skill/events.jsonl'
        observations = [e['payload'] for e in map(json.loads, path.read_text().splitlines())
                        if e['event'] == 'skill_observation']
        kwargs = {'max_steps': 4, 'combat_params': {'window_fire': True,
                  'range_preserving_move': True, 'target_scoring': True}}
        original = pilot.BASE_MANAGER(**kwargs)
        shadow = pilot.RouterManager(mode='base', **kwargs)
        candidate = pilot.RouterManager(mode='candidate', **kwargs)
        opportunities = selected = 0
        for payload in observations:
            untouched = copy.deepcopy(payload)
            results = []
            for manager in (original, shadow, candidate):
                if not manager.active:
                    manager.select('adaptive_focus_fire', posture='balanced')
                actions, telemetry = manager.step(payload, 5)
                manager.commit_final_actions(actions)
                results.append((actions, telemetry))
            self.assertEqual(results[0][0], results[1][0])
            self.assertEqual(payload, untouched)
            router = results[1][1]['skill_router']
            opportunities += bool(router['opportunity'])
            selected += bool(results[2][1]['skill_router']['opportunity'])
            if router['opportunity']:
                self.assertEqual(set(router['opportunity']['features']), set(pilot.FEATURES))
        self.assertEqual(opportunities, 1)
        self.assertEqual(selected, 1)
        shadow.reset()
        self.assertFalse(shadow.used)

    def test_tree_and_export_at_boundaries(self):
        rows = []
        for i in range(16):
            x = dict.fromkeys(pilot.FEATURES, 0.)
            x['mean_ally_hp'] = i / 16
            rows.append({'group_id': str(i), 'features': x, 'delta_win': -1 if i < 8 else 1,
                         'delta_reward': 0.})
        tree = pilot.fit_tree(rows)
        self.assertIn('feature', tree)
        scope = {}
        exec('def score(x):\n' + pilot.export_tree(tree), scope)
        for value in (tree['threshold'] - 1e-8, tree['threshold'], tree['threshold'] + 1e-8):
            x = dict(rows[0]['features'], mean_ally_hp=value)
            self.assertEqual(scope['score'](x), pilot.predict(tree, x))
        self.assertEqual(pilot.predict(tree, rows[0]['features']), -1)
        self.assertEqual(pilot.predict(tree, rows[-1]['features']), 1)


if __name__ == '__main__':
    unittest.main()
