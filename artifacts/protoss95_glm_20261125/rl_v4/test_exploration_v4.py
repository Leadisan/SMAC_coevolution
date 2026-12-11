"""CPU-only G-7 exploration, sandbox and held-out diagnostic acceptance tests."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

from .paths import HERE
from .rnd import RND,public_relative_features
from .mi import TrajectoryDiscriminator,trajectory_segments
from .reward_sandbox import RewardSandbox,public_reward_steps
from .diagnostics import (behavior_descriptor,pairwise_action_disagreement,
                          cross_validated_router,mcnemar_exact,opening_groups,
                          public_router_features,build_routing_dataset)
from rl_v3.features import geometry_features


def episode(race='protoss',steps=6):
    rng=np.random.default_rng(73)
    allies=np.zeros((steps,5,9),np.float32)
    enemies=np.zeros((steps,5,12),np.float32)
    for i in range(5):
        allies[:,i,i%3]=1
        enemies[:,i,(i+1)%3]=1
    allies[...,3:5]=rng.uniform(.25,.45,(steps,5,2))
    enemies[...,3:5]=rng.uniform(.35,.55,(steps,5,2))
    allies[...,5:7]=1
    enemies[...,5:7]=1
    allies[...,7]=rng.uniform(0,1,(steps,5))
    allies[...,8]=1
    frame=dict(allies=allies,enemies=enemies,alive=np.ones((steps,5),bool),
               enemy_mask=np.ones((steps,5),bool),valid=np.ones(steps,bool),
               legal=np.ones((steps,5,11),bool),actions=np.ones((steps,5),np.int64),
               control_mask=np.ones((steps,5),bool),latent_z=np.zeros(steps,np.int64),
               combat_started=np.ones(steps,bool))
    frame['global']=np.zeros((steps,9),np.float32)
    frame['global'][...,5:7]=allies[...,3:5].mean(1)
    frame['legal'][...,0]=False
    frame.update(geometry_features(frame,race))
    return frame


class ExplorationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_rnd_translation_permutation_and_dead_hidden_invariance_both_races(self):
        for race,width in (('protoss',34),('zerg',46)):
            with self.subTest(race=race):
                ep=episode(race)
                original=public_relative_features(ep)
                self.assertEqual(original.shape,(6,width))
                moved=deepcopy(ep)
                for key in ('allies','enemies'):moved[key][...,3:5]+=.125
                moved['global'][...,5:7]+=.125
                moved.update(geometry_features(moved,race))
                np.testing.assert_allclose(public_relative_features(moved),original,atol=2e-7,rtol=1e-6)
                a,e=[3,0,4,1,2],[4,1,3,2,0]
                perm=deepcopy(ep)
                perm['alive']=ep['alive'][:,a]
                perm['enemy_mask']=ep['enemy_mask'][:,e]
                perm['self_geometry']=ep['self_geometry'][:,a]
                perm['ally_edges']=ep['ally_edges'][:,a][:,:,a]
                perm['enemy_edges']=ep['enemy_edges'][:,a][:,:,e]
                np.testing.assert_array_equal(public_relative_features(perm),original)
                ep['alive'][:,3]=False
                ep['enemy_mask'][:,2]=False
                expected=public_relative_features(ep)
                ep['self_geometry'][:,3]=np.nan
                ep['ally_edges'][:,3]=np.nan
                ep['ally_edges'][:,:,3]=np.nan
                ep['enemy_edges'][:,3]=np.nan
                ep['enemy_edges'][:,:,2]=np.nan
                np.testing.assert_array_equal(public_relative_features(ep),expected)

    def test_rnd_excludes_coordinates_masks_and_outcomes(self):
        ep=episode()
        expected=public_relative_features(ep)
        ep['self_geometry'][...,:8]=12345
        ep['enemy_edges'][...,5]=54321
        ep['allies'][...]=np.nan
        ep['actions'][...]=999
        ep['win']=True
        ep['hp_loss']=123
        np.testing.assert_array_equal(public_relative_features(ep),expected)

    def test_rnd_prediction_loss_falls_and_target_frozen_checkpoint(self):
        x=public_relative_features(episode())
        model=RND(x.shape[-1],hidden_dim=24,seed=8)
        target=[p.clone() for p in model.target.parameters()]
        optimizer=torch.optim.Adam(model.predictor.parameters(),lr=.01)
        initial=float(model.loss(x))
        for _ in range(40):
            optimizer.zero_grad()
            loss=model.loss(x)
            loss.backward()
            optimizer.step()
        self.assertLess(float(model.loss(x)),initial*.1)
        for before,after in zip(target,model.target.parameters()):
            self.assertTrue(torch.equal(before,after))
            self.assertIsNone(after.grad)
        reward=model.intrinsic(x)
        self.assertTrue(np.all((reward>=0)&(reward<=1)))
        clone=RND(x.shape[-1],hidden_dim=24,seed=9)
        clone.load_state_dict(model.state_dict())
        np.testing.assert_array_equal(clone.intrinsic(x,False),model.intrinsic(x,False))

    def test_mi_segments_gradients_and_no_future_segment_label(self):
        episodes=[episode(),episode('protoss')]
        episodes[0]['latent_z']=np.array([0,0,0,1,1,1])
        episodes[1]['latent_z']=np.array([2,2,2,3,3,3])
        rows,labels,locations=trajectory_segments(episodes)
        self.assertEqual(labels.tolist(),[0,1,2,3])
        self.assertEqual(locations,[(0,0,3),(0,3,6),(1,0,3),(1,3,6)])
        model=TrajectoryDiscriminator(34,4,seed=5)
        loss,bonus,report=model.loss_and_bonus(episodes)
        loss.backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.parameters()),0)
        self.assertEqual(report['mi_segments'],4)
        self.assertEqual(bonus[0].shape,(6,))
        changed=deepcopy(episodes)
        for ep in changed:ep['win']=1;ep['allies'][...,5:7]=0
        rows2,_,_=trajectory_segments(changed)
        np.testing.assert_array_equal(rows,rows2)
        changed[0]['enemy_edges'][3:]*=2
        rows3,_,_=trajectory_segments(changed)
        np.testing.assert_array_equal(rows[0],rows3[0])

    def test_sandbox_rejects_unsafe_ast_and_hidden_fields(self):
        bodies=["import os\ndef reward(ctx): return 0", "def reward(ctx): return open('x')",
                "def reward(ctx): return exec('x')", "def reward(ctx): return ctx['enemy_cooldown']",
                "def reward(ctx): return ctx.__class__", "def reward(ctx): return [x for x in [1]]",
                "def reward(ctx):\n while True: pass\n return 0", "def reward(ctx): return __import__('os')",
                "def reward(ctx): return ctx[ctx['step']]", "def reward(ctx): return 1e309",
                "def reward(ctx): return 2 ** 1000000", "def reward(ctx):\n x=ctx\n return x['hidden']",
                "def reward(ctx): return reward(ctx)", "def reward(ctx):\n ctx['actions']=0\n return 0",
                "def reward(ctx): return lambda: 0", "@evil\ndef reward(ctx): return 0"]
        bodies.extend(["print('SIDE EFFECT')\ndef reward(ctx): return 0",
                       "def reward(ctx): return sum(ctx['enemy_hidden_cd'])",
                       "class Surprise: pass\ndef reward(ctx): return 0"])
        for source in bodies:
            with self.subTest(source=source):
                with self.assertRaises(ValueError):RewardSandbox(source)

    def test_sandbox_l1_cap_finite_and_numeric_limits(self):
        steps=public_reward_steps(episode())
        source="def reward(ctx):\n if ctx['step'] < 1:\n  return 0.2\n return -0.2"
        hook=RewardSandbox(source,cap=.25)
        actual=hook.episode_rewards(steps)
        np.testing.assert_allclose(actual,[.2,-.05,0,0,0,0],atol=1e-15)
        self.assertLessEqual(abs(actual).sum(),.25)
        delayed=RewardSandbox('def reward(ctx): return .1',cap=.25).episode_rewards(steps,active=[False,False,False,True,True,True])
        np.testing.assert_allclose(delayed,[0,0,0,.1,.1,.05],atol=1e-15)
        with self.assertRaises(ValueError):RewardSandbox('def reward(ctx): return 1/0')(steps[0])
        with self.assertRaises(ValueError):RewardSandbox('def reward(ctx): return 1e12*1e12')(steps[0])
        poisoned=dict(steps[0],hidden=1)
        with self.assertRaises(ValueError):hook(poisoned)
        with self.assertRaises(ValueError):RewardSandbox('def reward(ctx): return [1,2]')(steps[0])

    def test_sandbox_source_loading_does_not_import_module(self):
        directory=HERE/'runs'/'unit_tests'
        directory.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            path=Path(temp)/'callback.py'
            path.write_text("def reward(ctx): return clip(sum(ctx['alive']) / 100, 0, .1)\n")
            hook=RewardSandbox.from_spec(str(path)+':reward')
            self.assertEqual(hook(public_reward_steps(episode())[0]),.05)
            self.assertEqual(len(hook.source_sha256),64)
            path.write_text("import pathlib\ndef reward(ctx): return 0\n")
            with self.assertRaises(ValueError):RewardSandbox.from_spec(str(path)+':reward')

    def test_behavior_descriptor_pure_and_null_concentration(self):
        ep=episode()
        descriptor=behavior_descriptor(ep)
        self.assertIsNone(descriptor['attack_concentration'])
        ep['actions'][:,0]=2
        ep['actions'][:,1:3]=6
        descriptor=behavior_descriptor(ep)
        self.assertEqual(descriptor['attack_concentration'],1.)
        self.assertEqual(descriptor['combat_move_rate'],.2)
        ep['allies'][...,5:7]=np.nan
        ep['win']=False
        ep['hp_loss']=float('nan')
        self.assertEqual(descriptor,behavior_descriptor(ep))
        ep['legal'][:,1,6]=False
        self.assertIsNone(behavior_descriptor(ep)['attack_concentration'])

    def test_action_disagreement_common_states_and_legality(self):
        ep=episode()
        actions=np.ones((4,6,5),np.int64)
        actions[1,:,0]=2
        out=pairwise_action_disagreement(actions,ep['alive'],ep['legal'])
        self.assertAlmostEqual(out['pairwise_action_disagreement'][0][1],.2)
        self.assertEqual(out['pairwise_action_disagreement'][0][2],0.)
        actions[1,0,0]=0
        with self.assertRaises(ValueError):pairwise_action_disagreement(actions,ep['alive'],ep['legal'])

    def test_router_strict_group_holdout_and_no_test_label_leak(self):
        x=np.linspace(-2,2,120)[:,None]
        wins=np.column_stack((x[:,0]<0,x[:,0]>=0))
        groups=np.array([str(i//2) for i in range(120)])
        first=cross_validated_router(x,wins,groups,folds=4,seed=7)
        self.assertGreater(first['heldout_router_win_rate'],.9)
        self.assertEqual(first['oracle_union_wins'],120)
        for fold in first['folds']:
            self.assertFalse(set(groups[fold['train_indices']])&set(groups[fold['test_indices']]))
        held=np.array(first['folds'][0]['test_indices'])
        modified=wins.copy()
        modified[held]=~modified[held]
        second=cross_validated_router(x,modified,groups,folds=4,seed=7)
        np.testing.assert_array_equal(np.asarray(first['oof_probabilities'])[held],np.asarray(second['oof_probabilities'])[held])
        self.assertEqual(first['folds'][0]['baseline_candidate'],second['folds'][0]['baseline_candidate'])
        np.testing.assert_array_equal(first['folds'][0]['train_feature_mean'],x[first['folds'][0]['train_indices']].mean(0))
        with self.assertRaises(ValueError):
            cross_validated_router(x,wins,groups,feature_provenance='postgame')

    def test_mcnemar_exact_known_values(self):
        self.assertEqual(mcnemar_exact(0,0),1.)
        self.assertAlmostEqual(mcnemar_exact(5,0),.0625)
        self.assertAlmostEqual(mcnemar_exact(2,2),1.)

    def test_router_transitive_opening_groups_and_shuffle_negative_control(self):
        ids=[dict(scenario_sha256='a',sc2_seed=1),dict(scenario_sha256='a',sc2_seed=2),
             dict(scenario_sha256='b',sc2_seed=2),dict(scenario_sha256='c',sc2_seed=3)]
        groups=opening_groups(ids)
        self.assertEqual(len(set(groups[:3])),1)
        self.assertNotEqual(groups[2],groups[3])
        rng=np.random.default_rng(531)
        x=rng.normal(size=(240,4))
        win=rng.integers(0,2,size=240).astype(bool)
        report=cross_validated_router(x,np.column_stack((win,~win)),np.arange(240),folds=5,seed=2)
        self.assertLess(report['heldout_router_win_rate'],.7)

    def test_router_entry_projection_and_cross_candidate_alignment(self):
        ep=episode()
        capture=public_router_features(ep,2)
        altered=deepcopy(ep)
        altered['actions'][...]=9
        altered['win']=False
        altered['allies'][3:]=99
        altered['self_geometry'][3:]=99
        self.assertEqual(capture,public_router_features(altered,2))
        rows=[]
        for i in range(4):
            rows.append(dict(capture,scenario_sha256='scenario'+str(i),sc2_seed=i,
                             entry_prefix_sha256='b'*64,outcome='win' if i%2 else 'loss'))
        candidates=dict(first=rows,second=deepcopy(rows))
        candidates['second'][0]['outcome']='win'
        data=build_routing_dataset(candidates)
        self.assertEqual(data['features'].shape,(4,34))
        self.assertEqual(data['wins'].shape,(4,2))
        candidates['second'][0]['entry_prefix_sha256']='c'*64
        with self.assertRaises(ValueError):build_routing_dataset(candidates)


if __name__=='__main__':unittest.main()
