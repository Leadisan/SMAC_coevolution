"""Small synthetic panels. Do not read a study directory or execute an environment."""
import csv
import io
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from .report import (PRIMARY, COMMON, EXTRA, FACTOR, ROUTING, SKILLS, HEADER, check_index, check_plans, assignment_changes,
                     contrasts, evaluate_panel, mechanism, process_rows, report, verdict)


def trial(a, i):
    won = int(a in ('D', 'A', 'r2'))
    roster = ('2s3z', '3s2z')[i % 2]
    spawn = ('surrounded', 'reflect')[(i // 2) % 2]
    counts = {
        'D': {'1': 5, '2': 1, '3': 2}, 'old_only': {'1': 4, '2': 3}, 'r2': {'1': 5},
    }.get(a, {'base': 3})
    return dict(case_id='case_' + str(i), seed=i, initial_state_hash=str(i)*64, ep_len=12,
                spec_meta={'spawn_kind': spawn}, won=won, planner_telemetry=dict(
                    opening_cell='wide_giant', roster=roster, actions_sha256=a*12,
                    skill_step_counts=counts, parallel_steps=int(a == 'D'),
                    trace=[dict(roles=list(counts), commands=[won], prefix='reset', obs='same')]))


def records(tag):
    arm = tag.split('/')[1]
    episodes = [trial(arm, i) for i in range(8)]
    outcomes = [x['won'] for x in episodes]
    return dict(episodes=episodes, outcomes=outcomes, wins=sum(outcomes))


def panel_fixture(main):
    seeds = list(range(5100, 5900, 100))
    arms = (*COMMON, *EXTRA) if main else COMMON
    index = {str(s): {a: f'{s}/{a}' for a in arms} for s in seeds}
    return seeds, index


def history():
    return [dict(different_spec=(i > 1), retained_previous_agent_steps=7 if i > 1 else 0,
                 old_plan_changed=(i == 3), changed_fields=['sample']) for i in (1, 2, 3)]


class ReportTests(unittest.TestCase):
    def test_clustered_sign_test_and_holm_family(self):
        y = {k: np.zeros((8, 8), dtype=int) for k in (*COMMON, *EXTRA)}
        y['D'][:] = 1
        result = contrasts(y, main=True)
        self.assertEqual({k for k, v in result.items() if 'holm_p' in v}, set(PRIMARY))
        for key in PRIMARY:
            x = result[key]
            self.assertEqual((x['saved'], x['lost'], x['net']), (64, 0, 64))
            self.assertEqual(x['ci95_pp'], [100, 100])
            # Eight distinct opening clusters, even though the matrix has 64 rows of evidence.
            self.assertEqual(x['conditional_sign_flip_p'], 2 / 256)
            self.assertEqual(x['holm_p'], 4 * 2 / 256)
            self.assertEqual(x['seed_sign_p'], 2 / 256)
        self.assertTrue(verdict(result, {'s1': [2], 's2': [3]})['supported'])
        self.assertFalse(verdict(result, {'s1': [2, 3], 's2': []})['supported'])
        for k, boundary in [('ci95_pp', [0, 5]), ('positive', 5), ('holm_p', .05)]:
            altered = deepcopy(result)
            altered['D-C'][k] = boundary
            self.assertFalse(verdict(altered, {'s1': [2], 's2': [3]})['co_primary'])

    def test_interactions_have_order_and_sign(self):
        y = {k: np.zeros((8, 4), dtype=int) for k in (*COMMON, *EXTRA)}
        y['A'][:] = y['D'][:] = y['r2'][:] = 1
        result = contrasts(y, main=True)
        self.assertEqual(result['B-A']['lost'], 32)
        self.assertEqual(result['D-A']['net'], 0)
        self.assertEqual(result['D-A']['holm_p'], 1)
        self.assertEqual(result['old_only-r2']['net'], -32)
        for key in (FACTOR, ROUTING):
            self.assertEqual(result[key]['mean_pp'], 200.)
            self.assertEqual(result[key]['seed_net'], [8]*8)
            self.assertNotIn('saved', result[key])
        y['C'] = np.zeros((8, 1))
        with self.assertRaisesRegex(ValueError, 'aligned'):
            contrasts(y, True)

    def test_chain_needs_both_activations_and_training_change(self):
        u = dict.fromkeys(SKILLS, 9)
        u.update(coactive={'2': 0, '3': 5}, old_only_vs_r2={'changed': 0})
        rows = history()
        chain, redeploy = process_rows(rows, u)
        self.assertEqual(chain, [2, 3])
        self.assertEqual(rows[1]['both_same_game'], 0)
        self.assertFalse(redeploy['behavior_changed'])
        for k, expected in [('1', [3]), ('2', []), ('3', [2])]:
            self.assertEqual(process_rows(history(), {**u, k: 0})[0], expected)
        rows[1]['different_spec'] = False
        rows[2]['retained_previous_agent_steps'] = 0
        self.assertEqual(process_rows(rows, u)[0], [])
        u['old_only_vs_r2']['changed'] = 5
        self.assertTrue(process_rows(rows, u)[1]['behavior_changed'])
        rows[2]['old_plan_changed'] = False
        self.assertFalse(process_rows(rows, u)[1]['behavior_changed'])

    def test_role_changes_require_matching_observations_and_prior_actions(self):
        base = ('p', 'same', ('1',), (2,))
        different = ('p', 'same', ('2',), (3,))
        stale = ('p', 'different', ('2',), (3,))
        assigned = ('p', 'same', ('2',), (2,))
        action = ('p', 'same', ('1',), (3,))
        out = assignment_changes([[base, base]]*4,
                                 [[different], [stale, assigned], [action, assigned], [assigned]])
        self.assertEqual(out, dict(matched_role_change=2, matched_action_change=2, matched_both=1))

    def test_only_executable_changes_count(self):
        task = dict(name='Forecast', metric='protection', sample={'layout': 'any'},
                    rules=[{'anchor': 'center'}], reward={'approach': 1})
        files = {'precommit.json': [task]*3}
        before = []
        for i in SKILLS:
            new = dict(task, name='Updated', metric='trade')
            if i == '3':
                new['sample'] = {'layout': 'wide'}
            plan = [dict(skill=i)] + (before if i != '3' else list(reversed(before)))
            files[f'D_r{i}_job.json'] = dict(training=dict(tag=i, lib={i: dict(task=new)}))
            files[f'D_plan{i}.json'] = dict(history=dict(skill=i, plan=plan, previous=before))
            before = plan
        def loader(tag):
            return dict(stats=dict(retained_1=10, retained_2=23, after_2=7, parallel_2=3))
        rows = mechanism(Path('virtual'), lambda p: files[p.name], loader)
        self.assertEqual([v['changed_fields'] for v in rows], [[], [], ['sample']])
        self.assertEqual([v['old_plan_changed'] for v in rows], [False, False, True])
        self.assertEqual([v['retained_previous_agent_steps'] for v in rows], [0, 10, 23])
        self.assertEqual(rows[2]['parallel_with_previous_frames'], 3)

    def test_export_two_panels_and_report(self):
        f = io.StringIO()
        writer = csv.writer(f)
        writer.writerow(HEADER)
        panels = {}
        for main, name in [(True, 'blind_512'), (False, 'matched_256')]:
            seeds, index = panel_fixture(main)
            panels[name] = evaluate_panel(name, main, seeds, index, records, writer)
        rows = list(csv.DictReader(io.StringIO(f.getvalue())))
        self.assertEqual(len(rows), 64 * (len(COMMON)*2 + len(EXTRA)))
        self.assertEqual([rows[0][k] for k in ('panel', 'arm', 'case', 'spawn')],
                         ['blind_512', 'A', 'case_0', 'surrounded'])
        main, secondary = panels.values()
        self.assertNotIn('holm_p', secondary['stats']['D-A'])
        self.assertNotIn('D-drop1', secondary['stats'])
        self.assertEqual(main['usage']['5100']['old_only_vs_r2']['changed'], 8)
        self.assertEqual(main['strata']['2s3z_reflect']['D']['wins'], 16)
        m, chain, changed = {}, {}, {}
        for s, usage in main['usage'].items():
            m[s] = history()
            chain[s], changed[s] = process_rows(m[s], usage)
        data = dict(main='blind_512', secondary='matched_256', seeds=list(m), panels=panels, chain=chain,
                    mechanisms=m, redeploy=changed, tests={}, llm_calls=0, unreported=0, incomplete_journals=[],
                    costs={'5100': {'D': dict(steps=1000000, dev_games=4992)}},
                    **verdict(main['stats'], chain))
        text = report(data)
        self.assertIn('未全部通过', text)
        self.assertIn(ROUTING, text)
        self.assertIn('2s3z_reflect', text)

    def test_wrong_pair_and_missing_arms_rejected(self):
        seeds, index = panel_fixture(False)
        def faulty(tag):
            r = records(tag)
            if tag == '5200/A':
                r['episodes'][0]['initial_state_hash'] = 'wrong'
            return r
        writer = csv.writer(io.StringIO())
        with self.assertRaisesRegex(ValueError, 'misaligned'):
            evaluate_panel('x', False, seeds, index, faulty, writer)
        del index['5100']['C']
        with self.assertRaisesRegex(ValueError, 'missing arms'):
            evaluate_panel('x', False, seeds, index, records, writer)

    def test_job_alias_allowed_wrong_job_rejected(self):
        job = dict(tag='frozen', panel='panel', seed=1, kind='test')
        lock = dict(jobs=[job], index={'panel': {'1': {'A': job['tag'], 'B': job['tag']}}})
        check_index(lock, ['panel'])
        for k, v in [('seed', 2), ('panel', 'another'), ('kind', 'dev')]:
            with self.assertRaisesRegex(ValueError, 'wrong test job'):
                check_index(dict(lock, jobs=[{**job, k: v}]), ['panel'])

    def test_detect_swapped_same_seed_roles(self):
        plan = [dict(skill='2')]
        lib = {'2': dict(sha='shared')}
        jobs = [dict(tag='a', plan=plan, base={}, lib=lib), dict(tag='b', plan=[], base={}, lib={})]
        arms = dict(A='a', B='b')
        lock = dict(jobs=jobs, index={'panel': {'1': arms}})
        plans = dict(A=dict(plan=plan, lib=lib), B=dict(plan=[], lib=lib))
        args = lock, [1], lambda _: plans, lambda _: Path('virtual'), lambda _: {}
        check_plans(*args)
        arms.update(A='b', B='a')
        with self.assertRaisesRegex(ValueError, 'wrong frozen policy'):
            check_plans(*args)


if __name__ == '__main__':
    unittest.main()
