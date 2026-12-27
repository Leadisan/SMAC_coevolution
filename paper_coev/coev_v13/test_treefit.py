"""Synthetic, paired interventions. No simulator, policy or run folder is needed."""
import json
import unittest

from .routing import FEATURES, choose, validate
from .treefit import MODES, fit


def matrix(n=256, k='2', goal=lambda i: 'skip' if i >= 128 else 'direct'):
    def episode(i, mode):
        winner = goal(i)
        features = dict.fromkeys(FEATURES, 0.)
        features.update(t=1., eligible=2., shooters=2.*(i>=128), joint=float(i>=192))
        routing = {} if winner is None else {k:dict(at=1, mode=mode, features=features)}
        role = k if routing and mode in ('direct','single','focus') else 'base'
        trace = [
            dict(step=0, meta={}, prefix='a'*16, obs='1'*16, commands=[1], roles=['base']),
            dict(step=1, meta=dict(routing=routing), prefix='b'*16, obs='2'*16,
                 commands=[6 if role==k else 1], roles=[role]),
            dict(step=2, meta={}, prefix='c'*16, obs='3'*16, commands=[], roles=[])]
        return dict(case_id=f'case_{i:03}', initial_state_hash=f'{i:064x}', seed=i, strict_restart=True,
                    won=int(mode == winner if routing else i % 2), planner_telemetry=dict(trace=trace))
    return {m:dict(episodes=[episode(i,m) for i in range(n)], steps=dict(test_eval=0,dev_eval=n*2))
            for m in MODES}


def trace(records, mode='skip', i=0):
    return records[mode]['episodes'][i]['planner_telemetry']['trace']


class TreeTest(unittest.TestCase):
    def test_intervention_gain_and_replay(self):
        rows = matrix()
        result = fit(rows, '2')
        q = result['evidence']
        self.assertTrue(validate(result['tree']))
        self.assertEqual(result['best'],dict(mode='direct'))
        self.assertEqual((q['eligible'],q['inactive'],q['depth_cap']),(256,0,1))
        self.assertEqual((q['saved'],q['lost']),(128,0))
        self.assertEqual(q['eligible_oof_wins_by_depth'],[128,256,256])
        self.assertEqual((q['matched_tree_wins'],q['matched_best_wins']),(256,128))
        self.assertEqual(result['tree']['feature'],'shooters')
        self.assertEqual(choose(result['tree'],dict(shooters=result['tree']['cut'])), 'direct')
        self.assertEqual(choose(result['tree'],dict(shooters=2.)), 'skip')
        for r in rows.values():
            r['episodes'].reverse()
        replay = fit(dict(reversed(list(rows.items()))),'2')
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), replay)

    def test_two_levels_and_non_direct_modes(self):
        rows = matrix(k='3', goal=lambda i:'single' if i<128 else 'delay' if i<192 else 'delay_single')
        result = fit(rows, '3')
        q = result['evidence']
        self.assertEqual(q['eligible_oof_wins_by_depth'], [128,192,256])
        self.assertEqual(q['depth_cap'],2)
        self.assertEqual([leaf['n'] for leaf in q['leaves']],[128,64,64])
        self.assertEqual((q['matched_tree_wins'],result['best']['mode']), (256,'single'))

    def test_depth_guard_rare_and_nonrepeatable(self):
        # In-sample special case found in one fold only.
        for fn in [lambda i:i%4==0, lambda i:i<15, lambda i:i<1]:
            rows = matrix(goal=lambda i:'skip' if fn(i) else 'focus')
            for mode in MODES:
                for i,e in enumerate(rows[mode]['episodes']):
                    features = e['planner_telemetry']['trace'][1]['meta']['routing']['2']['features']
                    features.update(shooters=float(fn(i)), joint=0.)
            result = fit(rows,'2')
            self.assertEqual(result['tree'],dict(mode='focus'))
            self.assertEqual(result['tree'],result['best'])
            self.assertEqual(result['evidence']['depth_cap'],0)

    def test_ineligible_and_singleton(self):
        empty = fit(matrix(n=32,goal=lambda i:None),'2')
        self.assertEqual(empty['tree'],dict(mode='direct'))
        q = empty['evidence']
        self.assertEqual((q['eligible'],q['inactive'],q['matched_tree_wins']),(0,32,16))
        self.assertEqual(fit(matrix(n=1,goal=lambda i:'delay'),'2')['tree'],dict(mode='delay'))

    def test_preassignment_drift_is_not_used_for_fit(self):
        rows = matrix()
        trace(rows,i=0)[0]['obs']='5'*16
        trace(rows,i=1)[1]['prefix']='e'*16
        trace(rows,i=2)[1]['meta']['routing']['2']['features']['radius']=5.
        trace(rows,i=3)[1]['meta']['routing'].clear()
        trace(rows,i=4)[0]['commands']=[4]
        q = fit(rows,'2')['evidence']
        self.assertEqual(q['excluded'],dict(obs_mismatch=1,prefix_mismatch=2,feature_mismatch=1,entry_mismatch=1))
        self.assertEqual((q['eligible'],q['matched_tree_wins'],q['fixed_wins']['direct']), (251,251,128))
        trace(rows,i=5)[1]['obs']='6'*16
        with self.assertRaisesRegex(ValueError,'unmatched'):
            fit(rows,'2')

    def test_unpaired_starts_and_bad_protocol(self):
        for field,value in [('seed',-3),('strict_restart',False),('initial_state_hash','e'*64),('case_id','wrong')]:
            rows = matrix(n=4)
            rows['focus']['episodes'][1][field]=value
            with self.assertRaises(ValueError):
                fit(rows,'2')
        rows = matrix(n=4)
        rows['focus']['steps']={'test_eval':12}
        with self.assertRaises(ValueError):
            fit(rows,'2')
        del rows['focus']
        with self.assertRaises(ValueError):
            fit(rows,'2')

    def test_wrong_mode_invalid_features_and_double_entry(self):
        for field,value in [('mode','direct'), ('at',2), ('features',{'confidential':1})]:
            rows = matrix(n=4)
            trace(rows)[1]['meta']['routing']['2'][field]=value
            with self.assertRaises(ValueError):
                fit(rows,'2')
        rows = matrix(n=4)
        trace(rows)[1]['meta']['routing']['2']['features']['t']=float('nan')
        with self.assertRaises(ValueError):
            fit(rows,'2')
        rows = matrix(n=4)
        trace(rows)[0]['meta']=trace(rows)[1]['meta']
        with self.assertRaisesRegex(ValueError,'duplicate'):
            fit(rows,'2')
        rows = matrix(n=4)
        trace(rows)[1]['roles']=['2']
        with self.assertRaisesRegex(ValueError,'skipped'):
            fit(rows,'2')


if __name__ == '__main__':
    unittest.main()
