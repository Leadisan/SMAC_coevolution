"""Development-only assignment replay checks. No environment or model calls."""
import json
import unittest

from .viability import measure, validate_new, validate_edit


def rule(k, *terms, **options):
    q = dict(skill=k, when=[dict(x=x, op=op, v=v) for x, op, v in terms], until=[],
             latch=False, once=False, limit=5, duration=12, anchor='rear',
             target='shared', rank='hp', high=False)
    return dict(q, **options)


LIB = {k: {'task': {}} for k in '123'}


def sample(n, t=3):
    frames = []
    for i in range(t):
        z = dict(types=[0, 0, 1, 1, 2], xy=[[j*2., 8.] for j in range(5)],
                 vit=[.49001, 1., 1., 1., 1.], nearest=[.3]*5, enemy_hp=[.5, 0, 0, 0, 0],
                 alive=[True]*5, splash=1)
        frames.append(dict(step=i, commands=[6, 1, 1, 1, 1], legal=[1]*5, enemy=[.5]+[-1]*4,
                           hp=[.49, 1., 1., 1., 1.], roles=['base']*5, route_inputs=z))
    frames.append(dict(step=t, commands=[]))
    return dict(episodes=[dict(planner_telemetry=dict(trace=frames)) for _ in range(n)],
                steps={'dev_eval': n*t, 'test_eval': 0})


class ReplayTest(unittest.TestCase):
    def test_interference_and_exchange(self):
        rows=sample(8)
        old=rule('2',('type','=',0))
        all_old=rule('3',('type','=',0))
        independent=rule('3',('type','=',1),('peers2','>=',1))
        def view(first):
            return validate_new(rows,[first,old],LIB,'3')['exposure']['2s2z1g_wide']
        blocked=view(all_old)
        self.assertEqual((blocked['displace2'],blocked['both2'],blocked['close2']),(8,0,0))
        separate=view(independent)
        self.assertEqual((separate['displace2'],separate['prior2'],separate['close2']),(0,8,8))
        self.assertEqual(separate['new'],8)
        with self.assertRaisesRegex(ValueError,'impossible'):
            validate_new(rows,[rule('3',('shared_peers','>=',5))],LIB,'3')

    def test_bad_counts_and_contradictory_predicates(self):
        for test in (('shooters', '>=', 14), ('joint', '>=', 24), ('type', '>', 2),
                     ('ready', '=', .4), ('hp', '>', 1)):
            with self.assertRaisesRegex(ValueError, 'impossible when'):
                validate_new(sample(8), [rule('2'), rule('2', test)], LIB, '2')
        with self.assertRaisesRegex(ValueError, 'impossible when'):
            validate_new(sample(8), [rule('2', ('hp', '>', .7), ('hp', '<=', .7))], LIB, '2')
        with self.assertRaisesRegex(ValueError, 'impossible until'):
            validate_new(sample(8), [rule('2', until=[dict(x='alive', op='>', v=5)])], LIB, '2')

    def test_coverage_after_priority_and_limit(self):
        r = sample(8)
        first, second = rule('1'), rule('2')
        with self.assertRaisesRegex(ValueError, 'eligible before priority in 8 games'):
            validate_new(r, [first, second], LIB, '2')
        with self.assertRaisesRegex(ValueError, '7/7'):
            validate_new(sample(7), [second], LIB, '2')
        result = validate_new(r, [dict(first, limit=2), second], LIB, '2')
        self.assertEqual(result['skills']['2']['games'], 8)
        self.assertEqual(result['skills']['2']['agent_steps'], 8*3*3)
        self.assertEqual(result['skills']['1']['parallel_games'], 8)
        json.dumps(result, allow_nan=False)

    def test_previous_is_new_assignment_last_is_logged_command(self):
        rows = sample(8)
        before = json.dumps(rows)
        q = [rule('1', ('t', '=', 0), limit=1),
             rule('2', ('previous', '=', 1), ('last_attack', '=', 1), ('attack_age', '=', 1))]
        result = validate_new(rows, q, LIB, '2')
        self.assertEqual(result['skills']['2']['agent_steps'], 8)
        self.assertEqual(result['skills']['1']['handoff_games'], 8)
        self.assertEqual(result['skills']['2']['handoff_games'], 8)
        self.assertEqual(result['skills']['1']['parallel_games'], 0)
        self.assertEqual(before, json.dumps(rows))

    def test_edit_ignores_new_only_changes_and_text(self):
        ref = [rule('2', ('type', '=', 1)), rule('1', ('type', '=', 0))]
        p = [dict(ref[0], limit=1), dict(ref[1], anchor='back')]
        self.assertEqual(measure(sample(4), p, LIB, ref)['changed_games'], 4)
        with self.assertRaisesRegex(ValueError, '0/4'):
            validate_edit(sample(4), p, LIB, ref, '1')
        p[1]['limit'] = 1
        with self.assertRaisesRegex(ValueError, '3/3'):
            validate_edit(sample(3), p, LIB, ref, '1')
        result = validate_edit(sample(4), p, LIB, ref, '12')
        self.assertEqual(result['changed_games'], 4)
        self.assertEqual(result['skills']['1']['changed_games'], 4)
        self.assertEqual(result['skills']['2']['changed_games'], 4)
        self.assertEqual(validate_edit(sample(4), [], LIB, ref, '1')['changed_games'], 4)
        with self.assertRaisesRegex(ValueError, '4/4'):
            validate_edit(sample(4), p, LIB, ref, '1', newkey='2')
        self.assertEqual(validate_edit(sample(8), p, LIB, ref, '1', newkey='2')['changed_games'], 8)

    def test_exact_values_and_development_only(self):
        rows = sample(8)
        q = [rule('2', ('hp', '>', .49), ('splash', '=', 1))]
        result = validate_new(rows, q, LIB, '2')
        self.assertTrue(result['exact_inputs'])
        self.assertEqual(result['skills']['2']['agent_steps'], 8*3*5)
        rows['steps']['test_eval'] = 1
        with self.assertRaisesRegex(ValueError, 'development'):
            measure(rows, q, LIB)
        rows['steps']['test_eval'] = 0
        del rows['episodes'][0]['planner_telemetry']['trace'][0]['route_inputs']
        with self.assertRaisesRegex(ValueError, 'splash'):
            measure(rows, q, LIB)


if __name__ == '__main__':
    unittest.main()
