"""Synthetic tests. No simulator, trained policy, model request or run directory required."""
import hashlib
import json
import unittest

from .evidence import METRICS, diagnosis, pairs, tel


def episode(i=1, won=False, key=None, at=3, release=6, end=18, moved=True,
            cell='wide_melee', roster='2s3z', opportunity=True):
    frames = []
    h = hashlib.sha256()
    for t in range(end+1):
        active = key is not None and at <= t < release and t < end
        roles = [key if active else 'base', 'base']
        commands = [6 if moved and active else 1, 1]
        frames.append(dict(step=t, types=[0, 1], alive=2, hp=[1., 1.], radius=3.,
                           joint=1, ready=1, exposed=1, enemy=[1., -1.],
                           commands=commands if t < end else [],
                           roles=roles if t < end else [],
                           prefix=h.hexdigest()[:16], obs=f'{t:016x}',
                           meta={'opportunities': ['2'] if opportunity and t == at else []}))
        if t < end:
            h.update(bytes(commands))
    steps = sum(key in f['roles'] for f in frames)
    return dict(case_id=f'case{i}', seed=i, won=int(won), strict_restart=True,
                initial_state_hash=f'{i:064x}', ep_len=end,
                planner_telemetry=dict(opening_cell=cell, roster=roster,
                    first_loss=None, contact=3, trace=frames, actions_sha256=h.hexdigest(),
                    parallel_steps=0, entries={key: at} if steps else {},
                    attacks={key: steps if moved else 0} if steps else {},
                    skill_step_counts={key: steps} if steps else {}))


def panel(*episodes):
    return dict(episodes=list(episodes))


def check(u, v, metric='survival'):
    return pairs(panel(u), panel(v), skill='2', metric=metric)['active_unit']


class TestPairedEvidence(unittest.TestCase):
    def test_groups_and_examples(self):
        other = dict(cell='tight_ranged', roster='4s1z')
        a = panel(episode(1, True, '2'), episode(2, False, '2', **other))
        b = panel(episode(1), episode(2, True, **other))
        for brief in [False, True]:
            p = pairs(a, b, brief=brief)
            g = p['groups']
            self.assertEqual([g['all'][k] for k in ['n','wins','saved','lost','net']], [2,1,1,1,0])
            self.assertEqual(g['wide']['saved'], 1)
            self.assertEqual(g['2s3z']['net'], 1)
            self.assertEqual(g['tight_ranged']['net'], -1)
            if brief:
                self.assertEqual(set(p), {'groups'})
            else:
                self.assertEqual(p['examples']['save']['case'], 'case1')
                self.assertEqual(p['examples']['loss']['case'], 'case2')
                self.assertEqual(p['rosters']['4s1z'], [1,0,0,1,-1])
            json.dumps(p, allow_nan=False, sort_keys=True)

    def test_first_entry_clock_and_fixed_actor(self):
        u, v = episode(key='2'), episode()
        # Entry t=3 -> t=7,11. Exit t=6 -> t=10, independent of fixed snapshots.
        tel(u)['trace'][7]['hp'] = [.5, .9]
        tel(u)['trace'][10]['hp'] = [.8, .7]
        tel(u)['trace'][11]['hp'] = [.9, .4]
        tel(v)['trace'][11]['hp'] = [.5, .7]
        tel(v)['trace'][3]['roles'][0] = '1'
        c = check(u, v)
        self.assertEqual(c['at4']['mean'], -.5)
        self.assertEqual(c['at8']['mean'], .4)
        self.assertEqual(c['at8']['d_other_hp'], -.3)
        self.assertEqual(c['exit4']['mean'], -.2)
        self.assertEqual(c['displaced_1'], 1)
        self.assertEqual(c['changed_entry_command'], 1)
        self.assertEqual(check(u, v, 'protection')['at8']['mean'], -.3)

    def test_tasks(self):
        u, v = episode(key='2'), episode()
        tel(u)['trace'][11].update(radius=1.5, joint=2, ready=2, exposed=0, enemy=[.5, -1.])
        for metric in METRICS:
            q = check(u, v, metric)['at8']
            self.assertEqual(q['n'], 1)
            self.assertEqual(q['better'], int(metric not in ('survival','protection')))
        # Repeated attack commands, no change in observed opposing vitality.
        tel(u)['trace'][11]['enemy'] = [1., -1.]
        self.assertEqual(check(u, v, 'trade')['at8']['mean'], 0.)
        # A hidden enemy anywhere inside this interval invalidates its comparison.
        tel(u)['trace'][8]['enemy'] = [-1., -1.]
        q = check(u, v, 'trade')['at8']
        self.assertEqual(q['observed'], 1)
        self.assertEqual(q['unmeasurable'], 1)
        self.assertIsNone(q['mean'])

    def test_deaths_do_not_artificially_improve_formation(self):
        u, v = episode(key='2'), episode()
        tel(u)['trace'][11].update(exposed=0, radius=0., alive=1, hp=[0.,1.])
        for metric in ['spacing', 'cohesion']:
            q = check(u, v, metric)['at8']
            self.assertEqual((q['better'], q['guarded'], q['tie']), (0,1,1))
        self.assertEqual(check(u, v)['at8']['worse'], 1)

    def test_eligibility_and_no_trigger(self):
        a = panel(episode(1, key='2', moved=False), episode(2, opportunity=False), episode(3))
        b = panel(*(episode(i) for i in [1,2,3]))
        c = pairs(a,b,skill='2',brief=True)['active_unit']
        self.assertEqual((c['active'], c['blocked'], c['no_trigger']), (1,1,1))
        self.assertEqual(c['changed'], 0)
        self.assertEqual(c['opportunity'], 2)
        self.assertEqual(c['at4']['tie'], 1)
        self.assertEqual(c['at8']['tie'], 1)

    def test_mismatch_keeps_game_but_not_local_score(self):
        for item, reason in [('prefix','prefix_mismatch'), ('commands','prefix_mismatch'),
                             ('obs','obs_mismatch')]:
            u, v = episode(won=True, key='2'), episode()
            tel(v)['trace'][1][item] = [1,2] if item == 'commands' else 'd'*16
            r = pairs(panel(u), panel(v), skill='2')
            self.assertEqual(r['groups']['all']['saved'], 1)
            self.assertEqual(r['active_unit']['ambiguous'], 1)
            self.assertEqual(r['active_unit'][reason], 1)
            self.assertEqual(r['active_unit']['at8']['observed'], 0)
            self.assertEqual(r['examples']['save']['check'], reason)
        u, v = episode(key='2'), episode()
        tel(v)['trace'][3]['obs'] = 'e'*16
        self.assertEqual(check(u, v)['obs_mismatch'], 1)
        tel(v)['trace'][3]['obs'] = tel(u)['trace'][3]['obs']
        tel(v)['trace'][4]['obs'] = 'a'*16
        self.assertEqual(check(u, v)['aligned'], 1)

    def test_early_end(self):
        r = check(episode(key='2', release=20, end=7), episode())
        self.assertEqual(r['at4']['n'], 1)
        self.assertEqual(r['at8']['early'], 1)
        self.assertEqual(r['terminal_before_handoff'], 1)
        self.assertEqual(r['exit4']['n'], 0)
        self.assertEqual(check(episode(key='2'), episode(end=3))['early_before_entry'], 1)

    def test_rotation_does_not_redefine_subject(self):
        u, v = episode(key='2', release=8), episode()
        tel(u)['trace'][4]['roles'] = ['base', '2']
        tel(u)['trace'][11]['hp'] = [.6, 1.]
        tel(v)['trace'][11]['hp'] = [1., .2]
        q = check(u, v)
        self.assertEqual(q['entry_group_rotated_by8'], 1)
        self.assertEqual(q['at8']['mean'], -.4)
        self.assertEqual(q['at8']['d_other_hp'], .8)
        tel(u)['trace'][3]['roles'] = ['2', '2']
        self.assertEqual(check(u, v, 'protection')['at8']['unmeasurable'], 1)

    def test_invalid_pairs_and_contracts(self):
        with self.assertRaises(ValueError):
            check(episode(1), episode(2))
        with self.assertRaises(ValueError):
            check(episode(1), episode(1,cell='tight_giant'))
        with self.assertRaises(ValueError):
            check(episode(key='2'), episode(key='2'))
        with self.assertRaises(ValueError):
            check(episode(key='2'), episode(), metric='unknown')

    def test_diagnosis(self):
        a = panel(episode(1, key='3', end=10), episode(2, True, key='1'))
        for ep in a['episodes']:
            tel(ep)['first_loss'] = 9
        r = diagnosis(a)
        g = r['groups']['all']
        self.assertEqual((g['n'], g['wins'], g['losses'], g['used_1'], g['used_3']), (2,1,1,1,1))
        self.assertEqual((g['lost_ally_by16'], g['defeats_with_early_casualty']), (2,1))
        self.assertEqual(g['observed16'], 1)
        self.assertEqual(r['first_loss_examples']['wide']['case'], 'case1')
        self.assertEqual(r['first_win_examples']['wide']['case'], 'case2')
        self.assertEqual(r['first_win_examples']['wide']['at']['t'], 3)
        json.dumps(r, allow_nan=False, sort_keys=True)


if __name__ == '__main__':
    unittest.main()
