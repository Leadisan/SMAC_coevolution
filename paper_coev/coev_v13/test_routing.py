"""Counterfactual deployment execution checks on synthetic public histories."""
import json
import unittest

import numpy as np

from .contracts import Route, features
from .routing import MODES, FEATURES, choose, validate
from .test_legacy import frame


def rule(k, **edit):
    return dict(dict(skill=k, when=[], until=[], rank='hp', high=False, limit=5,
                     duration=10, once=False, latch=False, anchor='rear', target='shared'), **edit)


def route(tree, plan=None):
    library = {k: {'task': {}} for k in '123'}
    if tree is not None:
        library['2']['router'] = tree
    return Route([rule('2'), rule('3')] if plan is None else plan, library, frame(0, 0))


class RouterTests(unittest.TestCase):
    def test_schema_and_threshold(self):
        for mode in MODES:
            self.assertEqual(choose({'mode':mode}, {}), mode)
        split = dict(feature='hp', cut=.5, left={'mode':'direct'}, right={'mode':'skip'})
        self.assertEqual(choose(split, dict(hp=.5)), 'direct')
        self.assertEqual(choose(split, dict(hp=.5001)), 'skip')
        for bad in [dict(mode='unknown'), dict(split, cut=float('nan')), dict(split, feature='won'),
                    dict(split, right=dict(mode='hidden')), dict(split, mode='single'), {}]:
            with self.assertRaises(ValueError):
                validate(bad)
        with self.assertRaises(ValueError):
            Route([rule('1')], {'1':dict(task={}, router={'mode':'skip'})}, frame(0, 0))

    def test_first_actionable_opportunity_and_unselected_fallback(self):
        program = [rule('1', duration=1), rule('2'), rule('3')]
        tree = dict(feature='seen', cut=0, left=dict(mode='skip'), right=dict(mode='direct'))
        r = route(tree, program)
        s = frame(0, 0)
        self.assertEqual(list(r.assign(s)), ['1'])
        self.assertNotIn('routing', s['meta'])
        s = frame(1, 0)
        self.assertEqual(list(r.assign(s)), ['3'])
        event = s['meta']['routing']['2']
        self.assertEqual(event['at'], 1)
        self.assertEqual(event['mode'], 'skip')
        self.assertEqual(tuple(event['features']), FEATURES)
        self.assertTrue(all(type(v) is float for v in event['features'].values()))
        self.assertEqual(event['features']['eligible'], 5.)
        json.dumps(event, allow_nan=False)
        s = frame(2, 0)
        self.assertTrue(s['enemy_visible'])
        self.assertEqual(list(r.assign(s)), ['3'])
        self.assertNotIn('routing', s['meta'])
        self.assertEqual(r.used[1].sum(), 0)
        # A fresh episode recomputes the mode, even for the same program.
        fresh = route(tree, program)
        fresh.assign(frame(0, 0))
        self.assertEqual(list(fresh.assign(frame(2, 0))), ['2'])

    def test_direct_identity_and_cross_rule_delay(self):
        plain, direct = route(None), route({'mode':'direct'})
        for t in range(5):
            a, b = frame(t, 0), frame(t, 0)
            g, h = plain.assign(a), direct.assign(b)
            np.testing.assert_array_equal(g['2'], h['2'])
            np.testing.assert_array_equal(features(a,g,plain.tasks), features(b,h,direct.tasks))
            self.assertNotIn('routing', a['meta'])
        for mode in ('delay', 'delay_single'):
            program = [rule('2', duration=1), rule('2', duration=1), rule('3')]
            rt = route({'mode':mode}, program)
            for t in range(3):
                self.assertEqual(list(rt.assign(frame(t, 0))), ['3'])
            self.assertEqual(rt.used[:2].sum(), 0)
            self.assertFalse(rt.latched[:2].any())
            self.assertEqual(rt.assign(frame(3, 0))['2'].sum(), 5 if mode=='delay' else 1)

    def test_single_higher_priority_and_stable_ties(self):
        prog = [rule('1', limit=1, rank='danger'), rule('2', limit=1),
                rule('2'), rule('3')]
        rt = route({'mode':'single'}, prog)
        s = frame(0, 0)
        s['nearest_en_dist'][:] = [.1, .3, .3, .3, .7]
        s['vit'][:] = [.9, .8, .6, .6, .1]
        groups = rt.assign(s)
        self.assertEqual(np.flatnonzero(groups['1']).tolist(), [0])
        self.assertEqual(np.flatnonzero(groups['2']).tolist(), [2])
        self.assertEqual(np.flatnonzero(groups['3']).tolist(), [1, 3, 4])
        self.assertEqual(s['meta']['routing']['2']['features']['eligible'], 4.)
        self.assertAlmostEqual(s['meta']['routing']['2']['features']['danger'], .3)

    def test_focus_is_local_and_persistent(self):
        for source, after in [('shared','weak'), ('weak','consensus')]:
            prog = [rule('2', target=source, limit=1), rule('3')]
            rt = route(dict(mode='focus'), prog)
            for t in range(5):
                s = frame(t, 0)
                rt.assign(s)
                self.assertEqual([q['target'] for _,q in s['controls']], [after, 'shared'])
                self.assertEqual(prog[0]['target'], source)
                self.assertEqual('routing' in s['meta'], t == 0)

    def test_vitality_inputs_use_only_live_or_visible(self):
        tests = [dict(x='team_vit', op='=', v=2.), dict(x='enemy_vit', op='=', v=.5),
                 dict(x='visible_share', op='<=', v=.2)]
        tree = dict(feature='visible_share', cut=.2, left=dict(mode='direct'), right=dict(mode='skip'))
        rt = route(tree, [rule('2', when=tests)])
        s = frame(2, 0)
        s['alive'][0] = False
        s['vit'][:] = [1., .5, .5, .5, .5]
        s['visible'][:] = [True, False, False, False, False]
        s['enemy_hp'][:] = [.5, 1., 1., 1., 1.]
        self.assertEqual(rt.assign(s)['2'].sum(), 4)
        f = s['meta']['routing']['2']['features']
        self.assertEqual((f['team_vit'], f['enemy_vit'], f['visible_share']), (2., .5, .2))
        rt = route(tree)
        s = frame(0, 0)
        s['enemy_hp'][:] = 1.
        rt.assign(s)
        f = s['meta']['routing']['2']['features']
        self.assertEqual((f['enemy_vit'], f['visible_share']), (0., 0.))


if __name__ == '__main__':
    unittest.main()
