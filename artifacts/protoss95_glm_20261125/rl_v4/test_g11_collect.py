"""G-11 CPU collection tests. No real environment is ever constructed."""
from contextlib import ExitStack
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from rl_v4.paths import HERE, ROOT, STUDY
from rl_v4.model import ActorCritic, Config, export_numpy
from rl_v4.numpy_inference import NumpyLatentPolicy
from rl_v4.data import content_hash, shard_files, tensor_batch
from rl_v4.rollout import (LearningTeam, TrainingSignals, signal_metadata, save_episode,
                           build_parser, collect, default_manifest, source_fingerprint,
                           BEST_Z_EXPERT, _run_zerg as run_zerg_boundary,
                           _run_protoss as run_protoss_boundary)
from rl_v4.option_rollout import _run_zerg as run_option_boundary, canonical_hash
from rl_v3.g6_fixtures import state
from rl_v3.fm_runtime import legal_mask
from rl_v3.baseline import G_ARM_SHA256

METRICS = dict(native_games=0, gpu_updates=0, max_per_agent_replay_error=0.,
               muster_unit_commands_zero_diff=0, native_boundary_mock_cases=0)


class PublicExpert:
    needs_base = False
    def __init__(self, race='zerg'):
        self.race, self.calls, self.telemetry = race, 0, {}
    def act(self, payload, base=None):
        s = payload['state'] if self.race == 'protoss' else payload
        self.telemetry['phase'] = 'muster' if self.calls < 2 else 'combat'
        self.calls += 1
        actions = legal_mask(s).argmax(-1).tolist()
        return (actions, 'z_muster' if self.calls <= 2 else 'z_combat') if self.race == 'zerg' else actions


def public(race, step):
    types = (74,73,4,74,73) if race == 'protoss' else (107,105,9,107,105)
    own = [(kind,8+(i%3),8+(i//3)) for i,kind in enumerate(types)]
    return {'state':state(race, own=own, step=step)}


class G11CollectorTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(111)
        temp = tempfile.TemporaryDirectory(prefix='g11_collect_', dir=HERE/'runs')
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.addCleanup(source_fingerprint.cache_clear)

    def policy(self, race='zerg'):
        model = ActorCritic(Config(hidden_dim=16, race=race, num_latents=4)).eval()
        path = self.folder/(race+'.npz')
        export_numpy(model, path)
        return model,NumpyLatentPolicy.load(path),path

    def metadata(self, team, digest, seed=2100011001):
        return dict(race=team.race,purpose='training',mode=team.mode,model_sha256=digest,
                    g_arm_sha256=G_ARM_SHA256,expert_sha256='e'*64,
                    initial_state_sha256='initial_'+str(seed),scenario_sha256='scenario_'+str(seed),
                    sc2_seed=seed,outcome='win',sampling='categorical_temperature_1',
                    num_latents=team.policy.num_latents,combat_start_step=team.combat_start_step,
                    **signal_metadata(team.records,'training'))

    def test_signal_capture_alignment_and_evaluation_never_reads_state(self):
        class Env:
            def __init__(self): self.env=self;self.t=0;self.calls=0
            def get_state(self): self.calls+=1;return [self.t,100+self.t]
        env=Env();capture=TrainingSignals('training',True);records=[]
        for t in range(3):
            env.t=t;record={'rewards':np.float32(t==2),'environment_rewards':np.float32(t==2)}
            capture.before_step(env);env.t+=1;capture.after_step(record,float(t)+.5);records.append(record)
        np.testing.assert_array_equal(np.stack([r['ctde_state'] for r in records]),[[0,100],[1,101],[2,102]])
        self.assertEqual(signal_metadata(records,'training')['native_reward_sum'],4.5)
        self.assertEqual([r['rewards'] for r in records],[0,0,1])
        self.assertEqual([r['environment_rewards'] for r in records],[0,0,1])
        class HiddenForbidden:
            def __getattribute__(self,key): raise AssertionError('evaluation touched native state '+key)
        evaluation=TrainingSignals('evaluation');record={'rewards':np.float32(1)}
        evaluation.before_step(HiddenForbidden());evaluation.after_step(record,object())
        self.assertNotIn('ctde_state',record);self.assertNotIn('native_rewards',record)
        with self.assertRaises(ValueError): signal_metadata(records,'evaluation')
        with self.assertRaises(ValueError): TrainingSignals('evaluation',True)

    def test_signal_missing_nonfinite_dimension_and_partial_rejected(self):
        optional=TrainingSignals();optional.before_step(object());row={};optional.after_step(row,.2)
        self.assertNotIn('ctde_state',row)
        with self.assertRaises(ValueError): TrainingSignals(require_ctde_state=True).before_step(object())
        for value in ([np.nan], [[1,2]], []):
            with self.subTest(value=value), self.assertRaises(ValueError):
                TrainingSignals(state_getter=lambda:value).before_step(object())
        getter=iter(([1,2],[1,2,3]));capture=TrainingSignals(state_getter=lambda:next(getter))
        capture.before_step(object());capture.after_step({},0.)
        with self.assertRaises(ValueError): capture.before_step(object())
        capture=TrainingSignals();capture.before_step(object())
        with self.assertRaises(ValueError): capture.after_step({},np.inf)
        with self.assertRaises(ValueError): signal_metadata([{'native_rewards':np.float32(1)},{}],'training')

    def test_real_best_expert_muster_parity_gru_warmup_and_sticky_takeover(self):
        from artifacts.tz90_20261129.policies import make_policy
        _,policy,_=self.policy()
        baseline=make_policy('zerg',BEST_Z_EXPERT);teacher=make_policy('zerg',BEST_Z_EXPERT)
        team=LearningTeam(policy,'zerg',baseline=baseline,mode='combat_after_muster',greedy=True)
        rows=[(107,4,4),(107,24,24),(105,3,24),(105,25,3),(9,17,17)]
        carries=[]
        for t in range(18):
            payload={'state':state('zerg',own=rows,foes=[(107,30,30),(105,30,29)],step=t)}
            expected,tag=teacher.act(deepcopy(payload['state']))
            actual=team.act(payload)
            rec=team.records[-1]
            if tag=='z_muster':
                self.assertEqual(actual,expected);self.assertFalse(rec['control_mask'].any())
                METRICS['muster_unit_commands_zero_diff']+=5
            else:
                np.testing.assert_array_equal(rec['control_mask'],rec['alive'])
            carries.append(team.hidden.copy())
        self.assertEqual(team.combat_start_step,15)
        self.assertFalse(np.array_equal(carries[0],carries[1]))
        np.testing.assert_array_equal(team.records[1]['prev_exec_action'],team.records[0]['actions'])
        np.testing.assert_array_equal(team.records[1]['prev_base_action'],team.records[0]['actions'])
        # A later public phase indication cannot undo the first combat handover.
        baseline.base_pol.assembled=False
        baseline.base_pol.age=0
        team.act({'state':state('zerg',own=rows,foes=[],step=18)})
        np.testing.assert_array_equal(team.records[-1]['control_mask'],team.records[-1]['alive'])

    def test_both_races_full_and_combat_modes_per_agent_replay_and_update(self):
        from rl_v4.ppo_train import load_rollout,replay_check,update_minibatch
        for race in ('protoss','zerg'):
            model,policy,path=self.policy(race)
            for mode in ('full_team','combat_after_muster'):
                team=LearningTeam(policy,race,baseline=PublicExpert(race),mode=mode,sample_seed=11)
                capture=TrainingSignals(state_getter=lambda:np.arange(7,dtype=np.float32))
                for t in range(6):
                    capture.before_step(object());team.act(public(race,t));capture.after_step(team.records[-1],t*.2)
                terminal=team.finish(public(race,6),True)
                destination=self.folder/(race+'_'+mode+'.npz')
                metadata=self.metadata(team,content_hash(path));save_episode(destination,team,metadata,terminal)
                episode,_=load_rollout(shard_files([destination],race)[0],content_hash(path),1.,.95,num_latents=4)
                error=replay_check(model,[episode],tolerance=1e-6,ratio_mode='per_agent')
                METRICS['max_per_agent_replay_error']=max(METRICS['max_per_agent_replay_error'],*error.values())
                self.assertLess(max(error.values()),1e-6)
                episode['policy_advantage']=episode['advantage'].copy()
                batch=tensor_batch([episode]);self.assertNotIn('ctde_state',batch)
                optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
                for _ in range(2):
                    output=update_minibatch(model,optimizer,batch,ratio_mode='per_agent')
                    self.assertTrue(all(np.isfinite(v) for v in output.values() if isinstance(v,(float,int))))
                # Each mode starts from the same frozen behavior checkpoint.
                from rl_v4.model import load_checkpoint
                model,_=load_checkpoint(path)

    def test_combat_expert_demo_full_fm_labels_and_window_bc(self):
        from artifacts.tz90_20261129.policies import make_policy
        from rl_v4.bc_filtered import WeightedEpisode,load_demonstration,public_initial_cell
        _,policy,path=self.policy()
        teacher=make_policy('zerg',BEST_Z_EXPERT);reference=make_policy('zerg',BEST_Z_EXPERT)
        team=LearningTeam(policy,'zerg',baseline=teacher,mode='expert_combat_collect')
        for t in range(5):
            payload=public('zerg',t)
            expected,_=reference.act(deepcopy(payload['state']))
            self.assertEqual(team.act(payload),expected)
            np.testing.assert_array_equal(team.records[-1]['base_action'],expected)
            self.assertFalse(team.records[-1]['control_mask'].any())
        terminal=team.finish(public('zerg',5),True)
        metadata=self.metadata(team,content_hash(path));metadata.update(collection_mode='expert_combat_collect',sampling='expert')
        destination=self.folder/'expert.npz';save_episode(destination,team,metadata,terminal)
        source=shard_files([destination],'zerg')[0]
        item=WeightedEpisode(source,'win',public_initial_cell(team.records[0],'zerg'),1.)
        episode=load_demonstration(item,'zerg',control_mask_only=True)
        np.testing.assert_array_equal(episode['bc_control_mask'],episode['alive'])
        self.assertEqual(len(episode['valid']),5)
        from rl_v4.ppo_train import load_rollout
        with self.assertRaises(ValueError): load_rollout(source,content_hash(path),1.,.95,num_latents=4)

    def test_no_torch_new_combat_and_expert_dry_modes_and_eval_guard(self):
        _,_,path=self.policy()
        native=ROOT/'SMAC_skills/sc2_skill_adapter/.venv/bin/python'
        script='''import sys,runpy
class NoTorch:
 def find_spec(self,name,path=None,target=None):
  if name=='torch' or name.startswith('torch.'):
   raise AssertionError('collector tried importing Torch')
sys.meta_path.insert(0,NoTorch())
sys.argv=['rl_v4.rollout',*sys.argv[1:]]
runpy.run_module('rl_v4.rollout',run_name='__main__')
assert 'torch' not in sys.modules
'''
        for mode in ('combat_after_muster','expert_combat_collect'):
            cmd=[str(native),'-c',script,'--race','zerg','--mode',mode,'--weights',str(path),
                 '--output',str(self.folder/mode),'--require-ctde-state','--dry-run']
            completed=subprocess.run(cmd,cwd=STUDY,env=os.environ.copy(),capture_output=True,text=True,timeout=40)
            self.assertEqual(completed.returncode,0,completed.stderr)
            result=json.loads(completed.stdout)
            self.assertEqual(result['mode'],mode);self.assertEqual(result['native_games'],0)
            self.assertFalse((self.folder/mode).exists())
        args=['--race','zerg','--weights',str(path),'--output',str(self.folder/'guard'),'--dry-run']
        for extra in (['--purpose','evaluation','--require-ctde-state'],
                      ['--purpose','evaluation','--mode','expert_combat_collect']):
            with self.assertRaises(ValueError):collect(build_parser().parse_args(args+extra))

    def test_actual_native_collection_boundaries_with_fake_env_training_and_eval(self):
        """Run the actual private collector bodies; every env dependency is fake."""
        for race,kind in (('protoss','regular'),('zerg','regular'),('zerg','option')):
            _,policy,weights=self.policy(race)
            for purpose in ('training','evaluation'):
                instances=[]
                class Env:
                    def __init__(self,*args,**kwargs):
                        self.env=self;self.t=0;self.state_calls=0
                        self._controller=SimpleNamespace(data=lambda:None)
                        self._sc2_proc=SimpleNamespace(running=True)
                        self._sc2_proc.close=lambda:setattr(self._sc2_proc,'running',False)
                        def native_unit(u):
                            return SimpleNamespace(tag=int(u['tag']),health=u['health'],shield=u['shield'],
                                                   health_max=u['max_health'],shield_max=u['max_shield'])
                        s=public(race,0)['state']
                        self.agents={i:native_unit(u) for i,u in enumerate(s['allies'].values())}
                        self.enemies={i:native_unit(u) for i,u in enumerate(s['visible_enemies'].values())}
                        instances.append(self)
                    def reset_record(self,ep):pass
                    def get_state(self):
                        if purpose=='evaluation':raise AssertionError('eval read hidden state')
                        self.state_calls+=1
                        return np.asarray([self.t,111+self.t],np.float64)
                    def get_avail_actions(self):return legal_mask(public(race,self.t)['state']).tolist()
                    def step(self,actions):
                        self.t+=1
                        return .25*self.t,self.t==4,{'battle_won':True}
                    def close(self):self._sc2_proc.close()
                class Match:
                    def __init__(self,*args,**kwargs):
                        self.env=Env();self.done=False;self.payload=public('protoss',0)
                        self.initial_state_sha256='i'*64
                    def step(self):
                        self.team.act(self.payload)
                        reward,self.done,_=self.env.step(None)
                        self.payload=public('protoss',self.env.t)
                        return dict(observation_errors=[],reward_env=reward),None
                    def finish(self,path):return dict(complete=True,balance_audit={'passed':True},outcome='win')
                    def close(self):self.env.close()
                folder=self.folder/(race+'_'+kind+'_'+purpose);folder.mkdir()
                contract=self.folder/'contract.json';contract.write_text('{}')
                config=build_parser().parse_args(['--race',race,'--weights',str(weights),
                    '--output',str(folder),'--purpose',purpose,'--mode','combat_after_muster'])
                config._source_snapshot=dict(expert_sha256='e'*64,source_sha256='s'*64)
                config._source_manifest=folder/'source.json'
                config.expert=BEST_Z_EXPERT
                if kind=='option':
                    from rl_v4.zerg_option_shell import validate_schedule
                    config.mode='option_train' if purpose=='training' else 'option_eval'
                    config._purpose=purpose;config._library='K1';config.latent_z=0;config.training_seed=11
                    config._schedule_path=HERE/'schedules/p0_legacy_zerg.json'
                    config._schedule=validate_schedule(json.loads(config._schedule_path.read_text()))
                    config._schedule_file_hash=content_hash(config._schedule_path)
                    config._schedule_hash=canonical_hash(config._schedule)
                    config._library_hash='l'*64;config._model_hash=content_hash(weights)
                manifest=dict(env_args={'episode_limit':8},sha256='m'*64,
                              episodes=[dict(sc2_seed=2100011111,index=0,sha256='q'*64)])
                plan=dict(sample_seed=11,group_member=0,group_id=0,latent_round_robin_index=0,initial_latent_z=0)
                source=dict(path='fixture.json',manifest_path='fixture.json',file_sha256='f'*64,manifest_sha256='m'*64)
                if race=='protoss':
                    with patch('rl_v3.rollout.native_runtime',return_value=(Match,contract,lambda _:None,None,None)), \
                         patch('rl_v3.baseline.FrozenG',side_effect=lambda:PublicExpert('protoss')), \
                         patch('rl_v3.baseline.assert_clean_g'):
                        meta=run_protoss_boundary(manifest,0,folder,policy,content_hash(weights),config,plan,source)
                else:
                    def module(name,**attributes):
                        result=ModuleType(name);result.__dict__.update(attributes);return result
                    fake={
                        'absl':module('absl',flags=SimpleNamespace(FLAGS=SimpleNamespace(is_parsed=lambda:True))),
                        'bridge.config':module('bridge.config',public_brief=lambda cfg:{}),
                        'bridge.environment':module('bridge.environment',ReplayableEnv=Env,audit_unit_balance=lambda *a:{'passed':True}),
                        'bridge.policy':module('bridge.policy',build_request=lambda env,*args:public('zerg',env.t)),
                        'bridge.feedback':module('bridge.feedback',action_feedback=lambda *a:{'unmatched_observation_errors':[],'actors':{}}),
                        'bridge.runner':module('bridge.runner',initial_state_digest=lambda env:'i'*64,outcome=lambda *a:'win'),
                        'bridge.skill_runtime':module('bridge.skill_runtime',load_manager=None,manager_configuration=None),
                    }
                    with patch.dict(sys.modules,fake),patch('artifacts.tz90_20261129.policies.make_policy',side_effect=lambda *a:PublicExpert()):
                        if kind=='option':
                            meta=run_option_boundary(manifest,0,folder,policy,config,plan,source)
                        else:
                            meta=run_zerg_boundary(manifest,0,folder,policy,content_hash(weights),config,plan,source)
                with np.load(folder/'episode.npz',allow_pickle=False) as data:
                    np.testing.assert_array_equal(data['rewards'],[0,0,0,1])
                    if purpose=='training':
                        np.testing.assert_array_equal(data['ctde_state'][:,0],np.arange(4))
                        np.testing.assert_allclose(data['native_rewards'],[.25,.5,.75,1.])
                        self.assertEqual(meta['native_reward_sum'],2.5)
                        self.assertTrue(meta['has_ctde_state'])
                        self.assertEqual(instances[-1].state_calls,4)
                    else:
                        self.assertNotIn('ctde_state',data.files);self.assertNotIn('native_rewards',data.files)
                        self.assertFalse(meta['has_ctde_state']);self.assertEqual(instances[-1].state_calls,0)
                self.assertFalse(instances[-1]._sc2_proc.running)
                METRICS['native_boundary_mock_cases']+=1


if __name__=='__main__':
    unittest.main(verbosity=2)
