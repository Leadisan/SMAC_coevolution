"""Small synthetic panels. Do not read a study directory or execute an environment."""
import csv
import io
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np

from .report import (PRIMARY, COMMON, EXTRA, FACTOR, ROUTING, PROBE_DID, SKILLS, HEADER,
                     check_index, check_plans, check_probes, assignment_changes,
                     contrasts, evaluate_panel, mechanism, process_rows, report, verdict)


def trial(a, i):
    won = int(a in ('D', 'A', 'r2', 'probe2_both', 'tree3'))
    roster = ('2s3z', '3s2z')[i % 2]
    spawn = ('surrounded', 'reflect')[(i // 2) % 2]
    counts = {
        'D': {'1': 5, '2': 1, '3': 2}, 'old_only': {'1': 4, '2': 3}, 'r2': {'1': 5},
        'probe2_add': {'2': 1}, 'probe2_both': {'1': 2, '2': 1},
    }.get(a, {'base': 3})
    roles = list(counts) + ['base']*(5-len(counts))
    frame = dict(roles=roles, commands=[won]*len(roles), prefix='reset', obs='same')
    trace = [frame]
    if a == 'tree3' and i > 1:
        trace.extend(dict(frame, meta={'routing': {'3': {'mode': mode}}}) for mode in ('delay', 'unused'))
    return dict(case_id='case_' + str(i), seed=i, initial_state_hash=str(i)*64, ep_len=12,
                spec_meta={'spawn_kind': spawn}, won=won, planner_telemetry=dict(
                    opening_cell='wide_giant', roster=roster, actions_sha256=a*12,
                    skill_step_counts=counts, parallel_steps=int(a == 'D'),
                    trace=trace))


def records(tag):
    arm = tag.split('/')[1]
    episodes = [trial(arm, i) for i in range(8)]
    outcomes = [x['won'] for x in episodes]
    return dict(episodes=episodes, outcomes=outcomes, wins=sum(outcomes))


def panel_fixture(main):
    seeds = list(range(7100, 7900, 100))
    arms = (*COMMON, *EXTRA) if main else COMMON
    index = {str(s): {a: f'{s}/{a}' for a in arms} for s in seeds}
    return seeds, index


def history():
    return [dict(skill=str(i), chosen='a', different_spec=(i == 3), retained_previous_agent_steps=7,
                 old_plan_changed=(i == 3), changed_fields={'a': ['sample'], 'b': ['rules']},
                 plan=[dict(skill=str(i))], practice_plan=[dict(skill='2'),dict(skill='1')],
                 training_same_game=3, training_same_complete=2, training_same_cut=1,
                 stats={'inactive': 0, 'updates': 3}) for i in (2, 3)]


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
        self.assertTrue(verdict(result, {'s1': [3], 's2': [3]})['supported'])
        self.assertFalse(verdict(result, {'s1': [2], 's2': [3]})['supported'])
        self.assertFalse(verdict(result, {'s1': [2, 3], 's2': []})['supported'])
        for k, boundary in [('ci95_pp', [0, 5]), ('positive', 5), ('holm_p', .05)]:
            altered = deepcopy(result)
            altered['D-C'][k] = boundary
            self.assertFalse(verdict(altered, {'s1': [2], 's2': [3]})['co_primary'])

    def test_interactions_have_order_and_sign(self):
        y = {k: np.zeros((8, 4), dtype=int) for k in (*COMMON, *EXTRA)}
        y['A'][:] = y['D'][:] = y['r2'][:] = y['probe2_edit'][:] = y['probe3_both'][:] = 1
        result = contrasts(y, main=True)
        self.assertEqual(result['B-A']['lost'], 32)
        self.assertEqual(result['D-A']['net'], 0)
        self.assertEqual(result['D-A']['holm_p'], 1)
        self.assertEqual(result['old_only-r2']['net'], -32)
        self.assertEqual(result[PROBE_DID[2]]['mean_pp'], -100.)
        for key in (FACTOR, ROUTING, PROBE_DID[3]):
            self.assertEqual(result[key]['mean_pp'], 200.)
            self.assertEqual(result[key]['seed_net'], [8]*8)
            self.assertNotIn('saved', result[key])
        y['C'] = np.zeros((8, 1))
        with self.assertRaisesRegex(ValueError, 'aligned'):
            contrasts(y, True)

    def test_chain_needs_both_activations_and_training_change(self):
        u = dict.fromkeys(SKILLS, 9)
        u.update(coactive={'2': 0, '3': 5}, old_only_vs_r2={'changed': 7, 'matched_both': 1})
        rows = history()
        chain, redeploy = process_rows(rows, u)
        self.assertEqual(chain, [3])
        self.assertEqual(rows[0]['both_same_game'], 0)
        self.assertTrue(redeploy['behavior_changed'])
        for k, expected in [('1', [3]), ('2', []), ('3', [])]:
            self.assertEqual(process_rows(history(), {**u, k: 0})[0], expected)
        for change in [dict(different_spec=False), dict(retained_previous_agent_steps=0),
                       dict(training_same_game=0), dict(old_plan_changed=False),
                       dict(stats={'inactive': 1, 'updates': 2}), dict(stats={'inactive': 0, 'updates': 0})]:
            rows = history()
            rows[-1].update(change)
            self.assertEqual(process_rows(rows, u)[0], [])
        rows = history()
        rows[0]['stats']['inactive'] = 1
        self.assertEqual(process_rows(rows, u)[0], [])
        u['coactive']['3'] = 0
        self.assertEqual(process_rows(history(), u)[0], [])
        u['coactive']['3'] = 5
        u['old_only_vs_r2']['matched_both'] = 0
        self.assertEqual(process_rows(history(), u)[0], [])
        self.assertFalse(process_rows(history(), u)[1]['behavior_changed'])

    def test_role_changes_require_matching_observations_and_prior_actions(self):
        base = ('p', 'same', ('1',), (2,))
        different = ('p', 'same', ('2',), (3,))
        stale = ('p', 'different', ('2',), (3,))
        assigned = ('p', 'same', ('2',), (2,))
        action = ('p', 'same', ('1',), (3,))
        out = assignment_changes([[base, base]]*4,
                                 [[different], [stale, assigned], [action, assigned], [assigned]])
        self.assertEqual(out, dict(matched_role_change=2, matched_action_change=2, matched_both=1))
        self.assertEqual(assignment_changes([[base]], [[different]], ('3',))['matched_both'], 0)

    def test_old_role_and_action_must_change_on_same_frame_and_unit(self):
        a = ('p', 'same', ('1','2'), (2,3))
        role = ('p', 'same', ('base','2'), (2,3))
        later = ('p', 'same', ('1','2'), (4,3))
        peer = ('p', 'same', ('base','2'), (2,4))
        aligned = ('p', 'same', ('base','2'), (4,3))
        unrelated = ('p', 'same', ('1','base'), (2,4))
        out = assignment_changes([[a,a]]*4, [[role,later], [peer], [aligned], [unrelated]], ('1',))
        self.assertEqual(out,dict(matched_role_change=3,matched_action_change=4,matched_both=1))
        drift = ('prior_commands_differ', *aligned[1:])
        self.assertEqual(assignment_changes([[a,a]],[[drift,aligned]])['matched_both'],0)

    def test_only_executable_changes_count(self):
        task = dict(name='Forecast', metric='protection', sample={'layout': 'any'},
                    rules=[{'anchor': 'center'}], reward={'approach': 1})
        files = {'precommit.json': {k: {'a': task, 'b': dict(task, reward={'approach': 3})}
                                    for k in ('2', '3')}}
        before = [dict(skill='1')]
        partners = before
        for i in ('2', '3'):
            new = dict(task, name='Updated', metric='trade')
            if i == '3':
                new['sample'] = {'layout': 'wide'}
            plan = [dict(skill=i)] + (before if i != '3' else list(reversed(before)))
            job = dict(tag=i, lib={i: dict(task=new)}, plan=[dict(skill=i)] + partners)
            files[f'D_r{i}_job.json'] = dict(training=job, chosen='b',
                                             pilots=dict(a=dict(tag='unused'), b=dict(job, tag='pilot')))
            partners = [dict(skill=i)]
            files[f'D_plan{i}.json'] = dict(history=dict(skill=i, plan=plan, previous=before,
                                                         practice_plan=partners))
            before = plan
        def loader(tag):
            self.assertNotEqual(tag, 'unused')
            eps = [dict(entries={'2':1}, win=True), dict(entries={'3':3}, win=False)]
            if tag == '3':
                eps += [dict(entries={'3':0,'2':6},win=False),dict(entries={'2':1,'3':1},win=None)]
            return dict(stats=dict(retained_1=10, retained_2=23, after_2=7, parallel_2=3, inactive=0,updates=1),
                        archive=dict(episodes=eps))
        rows = mechanism(Path('virtual'), lambda p: files[p.name], loader)
        self.assertEqual([v['changed_fields']['a'] for v in rows], [[], ['sample']])
        self.assertEqual([v['different_spec'] for v in rows], [False, True])
        self.assertEqual([v['old_plan_changed'] for v in rows], [False, True])
        self.assertEqual([v['retained_previous_agent_steps'] for v in rows], [20, 46])
        self.assertEqual(rows[1]['parallel_with_previous_frames'], 6)
        self.assertEqual([v['training_same_game'] for v in rows],[0,2])
        self.assertEqual((rows[1]['training_same_complete'], rows[1]['training_same_cut']), (1,1))
        self.assertNotEqual(rows[0]['practice_plan'],rows[0]['plan'])
        self.assertEqual(rows[1]['training_partners'],rows[0]['practice_plan'])
        self.assertEqual(rows[1]['previous'],rows[0]['plan'])
        files['precommit.json']['3']['b'] = dict(task, sample={'layout': 'wide'})
        amended = mechanism(Path('virtual'), lambda p: files[p.name], loader)
        self.assertFalse(amended[-1]['different_spec'])
        broken = deepcopy(files)
        broken['D_r3_job.json']['training']['plan'][1:] = rows[0]['plan']
        with self.assertRaisesRegex(ValueError,'training partners'):
            mechanism(Path('virtual'),lambda p:broken[p.name],loader)
        broken = deepcopy(files)
        broken['D_plan3.json']['history']['previous'] = rows[0]['practice_plan']
        with self.assertRaisesRegex(ValueError,'formal round two'):
            mechanism(Path('virtual'),lambda p:broken[p.name],loader)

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
        usage = main['usage']['7100']
        self.assertEqual(usage['old_only_vs_r2']['changed'], 8)
        self.assertEqual(usage['probes']['2']['matched_both'], 8)
        self.assertEqual(usage['probes']['2']['new_and_old_in_both'], 8)
        self.assertEqual(usage['routing']['3']['first_mode'], {'delay': 6})
        self.assertEqual(usage['routing']['3']['no_mode'], 2)
        self.assertEqual(usage['routing']['3']['changed_vs_constant'], 8)
        self.assertEqual(main['stats']['tree3-direct3']['net'], 64)
        self.assertEqual(main['strata']['2s3z_reflect']['D']['wins'], 16)
        m, chain, changed = {}, {}, {}
        for s, usage in main['usage'].items():
            m[s] = history()
            chain[s], changed[s] = process_rows(m[s], usage)
        data = dict(main='blind_512', secondary='matched_256', seeds=list(m), panels=panels, chain=chain,
                    mechanisms=m, redeploy=changed, tests={}, llm_calls=352, unreported=0, incomplete_journals=[],
                    costs={'7100': {'D': dict(steps=1000000, dev_games=9344)}},
                    **verdict(main['stats'], chain))
        text = report(data)
        self.assertIn('未全部通过', text)
        self.assertIn(ROUTING, text)
        self.assertIn('2s3z_reflect', text)
        self.assertIn('V14', text)
        self.assertIn('9,344', text)
        self.assertIn('14 次有效规划请求', text)
        self.assertIn('352 次', text)
        self.assertIn('D 第二轮正式部署', text)
        self.assertIn('D 的练习部署与正式部署', text)
        self.assertIn('同一单位在同一帧', text)
        self.assertNotIn('固定 r2 队友', text)
        self.assertIn('delay', text)
        self.assertNotIn('unused', text)
        self.assertIn(PROBE_DID[2], text)

    def test_wrong_pair_and_missing_arms_rejected(self):
        seeds, index = panel_fixture(False)
        def faulty(tag):
            r = records(tag)
            if tag == '7200/A':
                r['episodes'][0]['initial_state_hash'] = 'wrong'
            return r
        writer = csv.writer(io.StringIO())
        with self.assertRaisesRegex(ValueError, 'misaligned'):
            evaluate_panel('x', False, seeds, index, faulty, writer)
        del index['7100']['C']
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
        lib = {'1': dict(legacy={}), '2': dict(sha='shared')}
        jobs = [dict(tag='a', plan=plan, base={}, lib=lib),
                dict(tag='b', plan=[], base={}, lib={'1': lib['1']})]
        arms = dict(A='a', B='b')
        lock = dict(jobs=jobs, index={'panel': {'1': arms}})
        plans = dict(A=dict(plan=plan, lib=lib), B=dict(plan=[], lib=lib))
        args = lock, [1], lambda _: plans, lambda _: Path('virtual'), lambda _: {}
        check_plans(*args)
        arms.update(A='b', B='a')
        with self.assertRaisesRegex(ValueError, 'wrong frozen policy'):
            check_plans(*args)

    def test_factorial_and_tree_bindings(self):
        def binding(keys):
            return dict(plan=[dict(skill=k) for k in keys], lib={k: {'sha': k} for k in '123'})
        plans = dict(D=binding('321'), r1=binding('1'), r2=binding('21'), old_only=binding('21'))
        for r in (2, 3):
            new = str(r)
            prior = '1' if r == 2 else '21'
            plans[f'probe{r}_add'] = binding(new+prior)
            plans[f'probe{r}_edit'] = binding('')
            plans[f'probe{r}_both'] = binding(new)
            for mode in ('tree', 'constant', 'direct'):
                item = binding(new+prior)
                item['lib'][new]['router'] = mode
                plans[mode+new] = item
        check_probes(plans)
        broken = deepcopy(plans)
        broken['probe3_both']['plan'][0]['target'] = 'different'
        with self.assertRaisesRegex(ValueError, 'inconsistent insertion'):
            check_probes(broken)
        broken = deepcopy(plans)
        broken['constant2']['lib']['2']['sha'] = 'other'
        with self.assertRaisesRegex(ValueError, 'changed an actor'):
            check_probes(broken)
        broken = deepcopy(plans)
        broken['direct3']['plan'].reverse()
        with self.assertRaisesRegex(ValueError, 'changed rules'):
            check_probes(broken)


if __name__ == '__main__':
    unittest.main()
