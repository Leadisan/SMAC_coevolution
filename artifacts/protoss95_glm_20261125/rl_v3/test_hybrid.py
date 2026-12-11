"""G-6 CPU acceptance: physics interfaces, exact bypasses and learning math."""
from copy import deepcopy
import ctypes as ct
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import numpy as np

from .fm_runtime import CooldownEstimator, ForwardModel, legal_mask, pack, validate_actions, ROOT
from .g6_fixtures import state
from .hybrid_policy import HybridPolicy, top_two_joint
from .learning_extensions import blend_group_baseline, add_terminal_hp
from .rollout import LearningTeam
from .test_features import payload_from, trace_row
from .test_rollout_modes import PhaseG, CounterPolicy


class HybridTests(unittest.TestCase):
    def test_zero_difference_modes_and_muster_gru_continuation(self):
        with patch('rl_v3.rollout.FrozenG',PhaseG),patch('rl_v3.rollout.assert_clean_g'):
            g = LearningTeam(CounterPolicy(),'hybrid',hybrid_cfg={'hybrid_mode':'g_only'})
            nn = LearningTeam(CounterPolicy(),'hybrid',hybrid_cfg={'hybrid_mode':'nn_only'})
            original = LearningTeam(CounterPolicy(),'combat_after_muster',greedy=True)
        for t in range(5):
            payload = payload_from(trace_row(t+1)); base=[9,1,0,0,0]
            self.assertEqual(g.act(payload,base),base)
            self.assertEqual(nn.act(payload,base),original.act(payload,base))
            np.testing.assert_array_equal(nn.hidden,original.hidden)
            np.testing.assert_array_equal(nn.critic_hidden,original.critic_hidden)
            self.assertFalse(nn.records[-1]['control_mask'].any())

    def test_full_joint_seeds_top2_and_illegal_zero_tolerance(self):
        s=state('protoss'); mask=legal_mask(s); base=[1,1,0,0,0]
        logits=np.zeros((5,11)); logits[:,4]=2
        first,second=top_two_joint(logits,mask)
        self.assertEqual((first!=second).sum(),1)
        policy=HybridPolicy(dict(length=8,moves=1,top2=True,beam=2))
        actions=policy.choose(s,base,logits)
        validate_actions(actions,mask)
        self.assertEqual(len(policy.telemetry['seed_scores']),3)
        for invalid in ([0,1,0,0,0],[10,1,0,0,0],[1.,1.,0.,0.,0.],[99,1,0,0,0]):
            with self.assertRaises(ValueError):policy.choose(s,invalid,logits)
        with self.assertRaises(ValueError):policy.choose(s,base,np.full((5,11),np.nan))
        # The C ABI also rejects illegal seeds even when bypassing Python.
        fm=policy.fm;raw=pack(s,'protoss');m=mask.astype(np.int32);seed=np.array([10,1,0,0,0],np.int32)
        bias=np.zeros(1);cd=np.zeros((2,5));follow=np.full(5,-1,np.int32);out=np.zeros(5,np.int32);scores=np.zeros(3)
        status=fm.select(fm.pointer(raw),fm.pointer(m),fm.pointer(seed),1,fm.pointer(bias),fm.pointer(cd),
                         fm.pointer(follow),ct.byref(fm.params),fm.pointer(out),fm.pointer(scores))
        self.assertEqual(status,2)

    def test_old_schema3_config_and_evaluation_cli_forward_hybrid_settings(self):
        import json
        import tempfile
        import sys
        import torch
        from .model import Config,ActorCritic,export_numpy
        from .numpy_inference import NumpyPolicy
        from . import evaluate
        # Positional Config calls retain their old meaning; absent race means Protoss.
        config=Config(8,False,3,4,2)
        self.assertEqual(config.race,'protoss')
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent/'runs') as temp:
            path=Path(temp)/'old_schema3.npz';export_numpy(ActorCritic(config),path)
            with np.load(path) as data:weights={k:data[k] for k in data.files}
            meta=json.loads(weights['metadata'].item());meta['config'].pop('race')
            weights['metadata']=np.asarray(json.dumps(meta));np.savez(path,**weights)
            self.assertEqual(NumpyPolicy.load(path).hidden_dim,8)
        arguments=['evaluate','--weights','model.npz','--output',str(ROOT/'artifacts/g6_unused'),
                   '--mode','hybrid','--hybrid-cfg','hybrid_mode=g_only']
        with patch.object(sys,'argv',arguments),patch.object(evaluate,'evaluate',return_value={}) as run,patch.object(evaluate.signal,'signal'):
            evaluate.main()
        self.assertEqual(run.call_args.args[-2:],('hybrid','hybrid_mode=g_only'))

    def test_three_cpp_libraries_no_mutable_globals_or_cross_arm_leakage(self):
        for race in ('protoss','terran','zerg'):
            s=state(race);base=[1,1,0,0,0]
            a=ForwardModel(race,length=8,passes=1,beam=1)
            b=ForwardModel(race,length=64,passes=0,threshold=1e6)
            expected=a.choose(s,[base])
            b.choose(s,[base])
            self.assertEqual(a.choose(s,[base]),expected)
            fresh=ForwardModel(race,length=8,passes=1,beam=1)
            self.assertEqual(fresh.choose(s,[base]),expected)
            symbols=subprocess.check_output(['nm','-C','--defined-only',a.lib._name],text=True)
            mutable=[line for line in symbols.splitlines() if len(line.split())>2 and line.split()[1] in ('B','D','C')]
            self.assertEqual(mutable,[],symbols)

    def test_cooldown_public_only_two_samples_and_episode_reset(self):
        initial=state('protoss',own=[(74,8,8)],foes=[(74,13,8)])
        current=deepcopy(initial);current['game_loop']=8;current['steps_remaining']=199
        current['allies']['u0']['shield']-=18
        clean,poisoned=CooldownEstimator(),CooldownEstimator()
        clean.update(initial);poisoned.update(initial)
        altered=deepcopy(current);altered['enemies']={'e0':dict(secret='forbidden')}
        altered['visible_enemies']['e0'].update(weapon_cooldown_loops=999,orders=['secret'],target='u4')
        actual,follow=clean.update(current);other,other_follow=poisoned.update(altered)
        np.testing.assert_array_equal(actual,other);np.testing.assert_array_equal(follow,other_follow)
        self.assertEqual(actual.shape,(2,5));self.assertNotEqual(actual[0,0],actual[1,0])
        np.testing.assert_array_equal(clean.update(initial)[0],CooldownEstimator().update(initial)[0])

    def test_protoss_stop_ring_damage_armor_and_colossus_sweep(self):
        fm=ForwardModel('protoss',length=1,passes=0)
        s=state('protoss',own=[(74,8,8)],foes=[(74,15.2,8)])
        raw=pack(s,'protoss');raw[5,3]=0.;raw[5,4]=100.
        out=fm.simulate(raw,[1,0,0,0,0])
        self.assertAlmostEqual(out[5,2],63.)  # 18 heavy damage - 1 armor.
        s=state('protoss',own=[(4,8,8)],foes=[(73,12,8),(73,12,9)])
        raw=pack(s,'protoss');raw[5:7,4]=100.
        out=fm.simulate(raw,[6,0,0,0,0])
        self.assertAlmostEqual(out[5,3],20.);self.assertAlmostEqual(out[6,3],20.)
        with self.assertRaises(ValueError):fm.simulate(raw,[6,0,0,0,0],follow=[999,-1,-1,-1,-1])

    def test_group_baseline_leave_one_out_discount_and_singleton(self):
        ep=[dict(advantage=np.array([.2,.4],np.float32),returns=np.array([7,8]),terminated=np.array([False,True])) for _ in range(4)]
        meta=[dict(scenario_sha256='same',initial_state_sha256='same',sc2_seed=1,model_sha256='frozen',
                   sample_seed=i,outcome='win' if i==0 else 'loss') for i in range(4)]
        meta[3]['scenario_sha256']='other'
        self.assertEqual(blend_group_baseline(ep,meta,1.,.5),3)
        np.testing.assert_array_equal(ep[0]['advantage'],[.5,1.])
        np.testing.assert_array_equal(ep[1]['advantage'],[-.25,-.5])
        np.testing.assert_array_equal(ep[2]['advantage'],[-.25,-.5])
        np.testing.assert_array_equal(ep[3]['advantage'],np.array([.2,.4],np.float32))
        np.testing.assert_array_equal(ep[0]['returns'],[7,8])
        old=deepcopy(ep);self.assertEqual(blend_group_baseline(ep,meta,0.),0)
        for a,b in zip(old,ep):np.testing.assert_array_equal(a['advantage'],b['advantage'])
        meta[1]['sample_seed']=0
        with self.assertRaises(ValueError):blend_group_baseline(ep,meta,.5)

    def test_terminal_hp_only_terminal_default_exact_noop(self):
        reward=np.array([0.,0.,1.],np.float32);done=np.array([False,False,True])
        stats=dict(terminal_hp=dict(ally_hp_ratio=.5,enemy_hp_ratio=.1))
        np.testing.assert_array_equal(add_terminal_hp(reward,done,{},0.),reward)
        shaped=add_terminal_hp(reward,done,stats,.02)
        np.testing.assert_array_equal(shaped[:-1],reward[:-1]);self.assertAlmostEqual(shaped[-1],1.008,places=6)
        np.testing.assert_array_equal(add_terminal_hp(reward,np.zeros(3,bool),{},.02),reward)
        with self.assertRaises(ValueError):add_terminal_hp(reward,done,{},.02)


if __name__=='__main__':unittest.main(verbosity=2)
