"""Bounded public-state option-shell checks. No SC2/GPU construction."""
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from .paths import HERE, ROOT
from .zerg_option_shell import (BEST_Z_EXPERT, COPIED_SOURCE_SHA256, OptionTeam,
    ExecutableScheduler, ZergSkillLibrary, validate_schedule, p0_schedule, schedule_hash,
    _GatedCleanBase, public_entry_features, public_opening_cell, threatened_units)
from rl_v3.g6_fixtures import state
from rl_v3.fm_runtime import legal_mask
from artifacts.tz90_20261129.zerg.z_v1 import ZergPolicy, EnemyTracker

METRICS = {'synthetic_parity_beats': 0, 'recorded_public_parity_beats': 0,
           'parity_command_differences': 0, 'sc2_games': 0, 'gpu_updates': 0}


def public_state(step=0, distance=2.5, visible=True, spread=False, dead=False):
    own = [(107,8,8,90,8), (107,8,10,90,0), (105,7,8,35,0),
           (9,7,10,30,0), (107,9,10,90,5)]
    if spread:
        own[4] = (107,25,25,90,5)
    if dead:
        own[0] = (107,8,8,0,0)
    foes = [(9,8+distance,8,30,0), (107,15,9,90,0)] if visible else []
    return state('zerg', own=own, foes=foes, step=step)


def conditional(**changes):
    p = p0_schedule()
    p.update(mode='conditional', name='P1_TEST', scope='all_live')
    for key, value in changes.items():
        if isinstance(value, dict):
            p[key].update(value)
        else:
            p[key] = value
    return validate_schedule(p)


class FakePolicy:
    """Deterministic portable inference fixture with observable memory updates."""
    num_latents = 0
    metadata = {'config': {'race': 'zerg', 'use_base_history': True}}
    def __init__(self, terminate=False):
        self.calls, self.batches = 0, []
        self.terminate = terminate

    def step(self, batch, hidden=None, critic_hidden=None):
        self.calls += 1
        self.batches.append(deepcopy(batch))
        n = 0. if hidden is None else float(hidden.flat[0])
        logits = np.zeros((1,5,11), np.float64)
        logits[..., 2] = 30.
        return dict(logits=logits, values=np.array([self.calls*.01]),
                    termination_logits=np.array([1. if self.terminate else -1.]),
                    final_hidden=np.full((1,5,1), n+1.),
                    final_critic_hidden=np.full((1,1), n+1.))


class G9ShellTests(unittest.TestCase):
    def test_schedule_strict_schema_canonical_hash_and_preset(self):
        supplied = json.loads((HERE/'schedules/p0_legacy_zerg.json').read_text())
        self.assertEqual(validate_schedule(supplied), p0_schedule())
        self.assertEqual(schedule_hash(supplied), schedule_hash(p0_schedule()))
        for mutate in (
                lambda p:p.update(version=True), lambda p:p.update(execute='import os'),
                lambda p:p['entry'].update(min_bane_dist_le=float('nan')),
                lambda p:p['entry'].update(max_ready_hydras_le=True),
                lambda p:p['entry'].update(allowed_cells=['secret_roster']),
                lambda p:p['termination'].update(max_window_beats=0),
                lambda p:p['post_handover'].update(suppress_ling_kite=1),
                lambda p:p['entry'].update(min_bane_dist_le=2.0)):
            bad = deepcopy(supplied); mutate(bad)
            with self.assertRaises(ValueError): validate_schedule(bad)
        good = conditional(entry=dict(min_bane_dist_le=2.0))
        self.assertNotEqual(schedule_hash(good), schedule_hash(supplied))

    def test_k0_p0_synthetic_multibeat_strict_command_parity(self):
        for spread in (False, True):
            reference = ZergPolicy(BEST_Z_EXPERT.partition(':')[2])
            team = OptionTeam(library='K0')
            for t in range(22):
                s = public_state(t, distance=(9. if t<2 else 2.5 if t<16 else 8.),
                                 visible=t != 12, spread=spread, dead=t>=18)
                expected, _ = reference.act(deepcopy(s))
                actual = team.act({'state': deepcopy(s)})
                self.assertEqual(actual, expected, (spread,t))
                self.assertTrue(np.take_along_axis(legal_mask(s), np.asarray(actual)[:,None],-1).all())
                METRICS['synthetic_parity_beats'] += 1
                self.assertEqual(team.skill_library.base.age, reference.base_pol.age)
                self.assertEqual(team.skill_library.tracker.follow, reference.tracker.follow)
            team.finish({'state':public_state(22,spread=spread)}, True)
            self.assertTrue(all(x['end_step'] is not None for x in team.window_events))

    def test_k0_p0_recorded_public_state_parity(self):
        source = ROOT/'artifacts/tz90_20261129/zerg/z_v1.py'
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), COPIED_SOURCE_SHA256)
        trace = ROOT/'artifacts/tz90_20261129/zerg_rl/runs/demo_4k/w01/00200_0/public_trace.jsonl.gz'
        self.assertTrue(trace.is_file())
        expected = ZergPolicy(BEST_Z_EXPERT.partition(':')[2])
        team = OptionTeam(library='K0')
        with gzip.open(trace,'rt') as stream:
            for line in stream:
                payload = json.loads(line)['payload']
                wanted, _ = expected.act(deepcopy(payload['state']))
                self.assertEqual(team.act(deepcopy(payload)), wanted)
                METRICS['recorded_public_parity_beats'] += 1
        self.assertGreater(METRICS['recorded_public_parity_beats'], 5)

    def test_same_p1_lifecycle_in_both_libraries_and_handover(self):
        p = conditional(termination=dict(max_window_beats=2),
                        post_handover=dict(duration_beats=2, suppress_ling_kite=True,
                                           prioritize_damaged_bane=True, apply_fm_post_handover=False))
        by_library = []
        for library in ('K0','K1'):
            policy = FakePolicy()
            team = OptionTeam(policy, library, p)
            for t in range(7):
                team.act({'state':public_state(t,visible=t!=5)})
            team.finish({'state':public_state(7)},False)
            self.assertEqual([bool(x['option_active']) for x in team.records],
                             [True,True,False,False,True,False,False])
            self.assertEqual([e['reason'] for e in team.window_events], ['timeout','bane_eliminated'])
            self.assertEqual(team.window_events[0]['end_step'],2)
            self.assertFalse(team.records[2]['fm_applied'])
            self.assertFalse(team.records[3]['fm_applied'])
            self.assertEqual(policy.calls,7)
            self.assertIsNotNone(team.window_events[0]['handover_attackable_ratio'])
            self.assertFalse(team.window_events[1]['elimination_confirmed'])
            self.assertTrue(team.window_events[1]['visibility_lost'])
            by_library.append(team)
        self.assertEqual(by_library[0].window_events[0]['entry_public_sha256'],
                         by_library[1].window_events[0]['entry_public_sha256'])
        self.assertEqual(by_library[0].window_events[0]['entry_prefix_sha256'],
                         by_library[1].window_events[0]['entry_prefix_sha256'])
        self.assertFalse(any(x['control_mask'].any() for x in by_library[0].records))
        self.assertTrue(by_library[1].records[0]['control_mask'].all())

    def test_recurrent_warmup_commits_actual_only_no_unused_expert_labels(self):
        policy = FakePolicy()
        p = conditional(entry=dict(min_bane_dist_le=3.),termination=dict(max_window_beats=3))
        team = OptionTeam(policy,'K1',p,greedy=False,sample_seed=8)
        for t,d in enumerate((8.,7.,2.5,2.5,8.,8.)):
            team.act({'state':public_state(t,distance=d)})
        self.assertEqual(policy.calls,6)
        self.assertEqual(float(team.hidden.flat[0]),6.)
        self.assertEqual(float(team.critic_hidden.flat[0]),6.)
        self.assertFalse(team.records[0]['control_mask'].any())
        self.assertTrue(team.records[2]['control_mask'].any())
        self.assertTrue(any(not np.array_equal(r['base_action'],r['actions']) for r in team.records))
        for t in range(1,6):
            np.testing.assert_array_equal(team.records[t]['prev_exec_action'],team.records[t-1]['actions'])
            np.testing.assert_array_equal(team.records[t]['prev_base_action'],team.records[t-1]['actions'])
            self.assertNotIn('base_action',policy.batches[t])
        self.assertTrue(all(np.allclose(r['behavior_probabilities'].sum(-1),1.) for r in team.records))

    def test_gate_skips_bane_without_disabling_ling_kite(self):
        s = state('zerg', own=[(107,8,8,90,8)], foes=[(9,10.5,8),(105,9.5,8)])
        base = _GatedCleanBase(); base.bane_units=set()
        out,_ = base.act(s,EnemyTracker())
        self.assertIn(out[0],(2,3,4,5))
        base2 = _GatedCleanBase(); base2.bane_units=set();base2.suppress_ling_kite=True
        no_kite,_ = base2.act(s,EnemyTracker())
        self.assertGreaterEqual(no_kite[0],6)
        self.assertNotEqual(out[0],no_kite[0])

    def test_all_entry_conditions_and_legacy_threat_scope(self):
        s=public_state(); f=public_entry_features(s,public_opening_cell(s))
        self.assertEqual(f['opening_cell'],'compact|has_baneling')
        self.assertEqual(f['visible_bane_count'],1)
        self.assertIn(0,threatened_units(s));self.assertNotIn(3,threatened_units(s))
        self.assertLess(f['ally_clump_at_entry'],2.5)
        settings=[dict(min_bane_dist_le=1.),dict(min_visible_banes=2),
                  dict(min_ally_clump_le=.1),dict(max_ready_hydras_le=0),
                  dict(enemy_bane_min_hp_gt=31.),dict(allowed_cells=['spread|has_baneling']),
                  dict(compact_dist_le=1.)]
        for entry in settings:
            sched=ExecutableScheduler(conditional(entry=entry))
            self.assertFalse(sched.advance(0,s,True,legal_mask(s))['active'],entry)
        sched=ExecutableScheduler(p0_schedule())
        decision=sched.advance(0,s,True,legal_mask(s))
        self.assertEqual(set(np.flatnonzero(decision['control_scope'])),threatened_units(s))

    def test_window_exit_distance_policy_termination_and_training_guard(self):
        p=conditional(termination=dict(allow_policy_handover=True))
        team=OptionTeam(FakePolicy(True),'K1',p)
        team.act({'state':public_state(0)});team.act({'state':public_state(1)})
        self.assertEqual(team.window_events[0]['reason'],'policy_handover')
        self.assertFalse(team.records[1]['control_mask'].any())
        with self.assertRaisesRegex(ValueError,'on-policy'):
            OptionTeam(FakePolicy(),'K1',p,greedy=False)
        with self.assertRaisesRegex(ValueError,'on-policy'):
            OptionTeam(FakePolicy(),'K1',conditional(post_handover=dict(apply_fm_during_option=True)),greedy=False)
        team=OptionTeam(FakePolicy(),'K1',conditional())
        team.act({'state':public_state(0)});team.act({'state':public_state(1,distance=15.)})
        self.assertEqual(team.window_events[0]['reason'],'bane_exited')
        # Disappearance must not masquerade as geometrically observed retreat.
        team=OptionTeam(FakePolicy(),'K1',conditional(termination=dict(exit_if_no_visible_bane=False)))
        team.act({'state':public_state(0)});team.act({'state':public_state(1,visible=False)})
        self.assertTrue(team.records[1]['option_active'])
        self.assertIsNone(team.window_events[0]['reason'])

    def test_episode_isolation_dead_mask_and_terminal_window(self):
        a=OptionTeam(FakePolicy(),'K1',conditional(),sample_seed=7,greedy=False)
        b=OptionTeam(FakePolicy(),'K1',conditional(),sample_seed=7,greedy=False)
        first={'state':public_state(0)}
        self.assertEqual(a.act(deepcopy(first)),b.act(deepcopy(first)))
        a.act({'state':public_state(1,dead=True)})
        self.assertEqual(a.records[-1]['actions'][0],0)
        self.assertFalse(a.records[-1]['control_mask'][0])
        a.finish({'state':public_state(2,dead=True)},False)
        self.assertEqual(a.window_events[-1]['reason'],'episode_end')
        self.assertEqual(a.window_events[-1]['end_step'],2)
        self.assertIsNone(a.window_events[-1]['handover_attackable_ratio'])
        self.assertEqual(b.skill_library.base.age,1)
        self.assertEqual(float(b.hidden.flat[0]),1.)
        with self.assertRaises(RuntimeError): a.act({'state':public_state(2)})

    def test_real_numpy_policies_full_history_replays_zero_one_and_multiple_windows(self):
        import torch
        from .model import ActorCritic, Config, export_numpy
        from .numpy_inference import NumpyLatentPolicy
        from .data import tensor_batch
        from .ppo_train import primitive_log_probs
        torch.set_num_threads(1)
        torch.manual_seed(901)
        maximum=0.
        with tempfile.TemporaryDirectory(dir=HERE/'runs',prefix='g9_shell_') as folder:
            for K in (0,4):
                model=ActorCritic(Config(race='zerg',hidden_dim=16,num_latents=K,use_base_history=True)).eval()
                path=Path(folder)/f'k{K}.npz';export_numpy(model,path)
                policy=NumpyLatentPolicy.load(path)
                p=conditional(termination=dict(max_window_beats=2))
                teams=[]
                for distances in ((15.,)*7,(15.,15.,2.5,2.5,15.,15.,15.),(2.5,2.5,15.,2.5,2.5,15.,2.5)):
                    team=OptionTeam(policy,'K1',p,sample_seed=17,greedy=False,latent_z=1 if K else -1)
                    for t,d in enumerate(distances):team.act({'state':public_state(t,distance=d)})
                    team.finish({'state':public_state(7,distance=15.)},True)
                    teams.append(team)
                self.assertEqual([len(t.window_events) for t in teams],[0,1,3])
                episodes=[{key:np.stack([r[key] for r in t.records]) for key in t.records[0]
                           if key not in ('g_phase',)} for t in teams]
                batch=tensor_batch(episodes)
                with torch.no_grad():
                    output=model(batch)
                    logp=primitive_log_probs(output,batch)
                for i,episode in enumerate(episodes):
                    sel=episode['control_mask']
                    actions=episode['actions']
                    got=logp[i].gather(-1,torch.as_tensor(actions)[...,None]).squeeze(-1).numpy()
                    wanted=np.log(np.take_along_axis(episode['behavior_probabilities'],actions[...,None],-1).squeeze(-1))
                    if sel.any():maximum=max(maximum,float(np.max(np.abs(got[sel]-wanted[sel]))))
                    maximum=max(maximum,float(np.max(np.abs(output['values'][i].numpy()-episode['old_values']))))
                self.assertLess(maximum,1e-6)
        METRICS['real_policy_replay_max_error']=maximum


if __name__=='__main__':
    unittest.main(verbosity=2)
