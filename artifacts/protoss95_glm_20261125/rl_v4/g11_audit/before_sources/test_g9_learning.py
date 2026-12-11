"""G-9 public reward and recurrent window PPO/BC integration, synthetic CPU only."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from rl_v4.paths import HERE, configure_runtime
configure_runtime()
from rl_v4.model import Config,ActorCritic,save_checkpoint,load_checkpoint
from rl_v4.data import shard_files,tensor_batch
from rl_v4.ppo_train import (load_rollout,replay_check,main,update_minibatch,
                             primitive_log_probs,apply_auxiliary_rewards)
from rl_v4.reward_sandbox import (RewardSandbox,public_reward_steps,
                                  public_unit_relational_steps,UNIT_RELATIONAL_KEYS)
from rl_v4.test_learning_v4 import synthetic_episode
from rl_v4.test_g8_bc import expert_fixture
from rl_v4.bc_filtered import main as bc_main

METRICS={}


def option_fixture(model,checkpoint,folder,index,windows):
    path,meta=synthetic_episode(model,checkpoint,folder,sample_seed=59100+index,won=index%2==0)
    with np.load(path,allow_pickle=False) as data:
        arrays={k:data[k].copy() for k in data.files}
    n=len(arrays['valid']); mask=np.zeros((n,5),bool)
    wid=np.full(n,-1,np.int64); steps=wid.copy(); events=[]
    for j,(start,end) in enumerate(windows):
        mask[start:end]=arrays['alive'][start:end]
        wid[start:end]=j;steps[start:end]=np.arange(end-start)
        events.append(dict(entry_step=start,end_step=end,exit_reason='timeout',window_id=j))
    arrays['control_mask']=mask;arrays['window_mask']=mask.copy()
    arrays['option_active']=wid>=0;arrays['option_window_id']=wid;arrays['option_step']=steps
    # Synthetic baseline is exactly the recorded action on noncontrolled slots.
    # No changed network inputs: this preserves an independently generated replay.
    arrays['base_action'][~mask]=arrays['actions'][~mask]
    p=arrays['behavior_probabilities']
    p[~mask]=np.eye(11)[arrays['actions'][~mask]]
    chosen=np.take_along_axis(p,arrays['actions'][...,None],-1).squeeze(-1)
    arrays['old_log_prob']=np.log(np.where(mask,chosen,1.)).sum(-1)
    meta.update(mode='option_window',collection_mode='option_train',library='K1',
                window_events=events,schedule_sha256='1'*64,library_sha256='2'*64,
                source_sha256='3'*64,expert_sha256='a'*64)
    arrays['metadata_json']=np.asarray(json.dumps(meta))
    np.savez_compressed(path,**arrays)
    return path,meta


class G9LearningTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(341)
        temp=tempfile.TemporaryDirectory(prefix='g9_learn_',dir=HERE/'runs')
        self.addCleanup(temp.cleanup);self.folder=Path(temp.name)

    def fixtures(self,windows=((),((1,4),),((0,2),(4,6))),K=4):
        model=ActorCritic(Config(race='zerg',hidden_dim=16,num_latents=K))
        checkpoint=self.folder/f'initial_{K}.pt'
        save_checkpoint(model,checkpoint,{'method':'synthetic_G9'})
        paths=[option_fixture(model,checkpoint,self.folder,i,w)[0] for i,w in enumerate(windows)]
        loaded=[load_rollout(item,str(np.load(item.path)['model_sha256'].item()),1.,.95,num_latents=K)
                for item in shard_files(paths,'zerg')]
        return model,checkpoint,paths,[x[0] for x in loaded],[x[1] for x in loaded]

    def test_zero_single_multi_window_replay_and_full_ppo_cli(self):
        model,checkpoint,paths,eps,meta=self.fixtures()
        errors=replay_check(model,eps,ratio_mode='per_agent')
        self.assertLess(max(errors.values()),1e-6)
        args=['--race','zerg','--checkpoint',str(checkpoint),'--ratio-mode','per_agent',
              '--epochs','2','--batch-size','1','--device','cpu','--output',str(self.folder/'next.pt')]
        for p in paths:args.extend(['--shards',str(p)])
        with redirect_stdout(io.StringIO()): report=main(args)
        self.assertEqual(report['active_windows'],3)
        self.assertEqual(report['active_episodes'],2)
        self.assertEqual(report['controlled_unit_decisions'],14)
        self.assertTrue(all(np.isfinite(r['policy_loss']) for r in report['history']))
        self.assertEqual(report['ratio_mode'],'per_agent')
        changed,_=load_checkpoint(self.folder/'next.pt')
        self.assertTrue(any(not torch.equal(v,changed.state_dict()[k]) for k,v in model.state_dict().items()))
        METRICS['option_per_agent_replay']=errors

    def test_zero_window_generation_updates_critic_without_actor(self):
        model,checkpoint,paths,eps,_=self.fixtures(windows=((),),K=0)
        args=['--race','zerg','--checkpoint',str(checkpoint),'--ratio-mode','per_agent',
              '--epochs','2','--rnd-coef','.02','--device','cpu','--output',str(self.folder/'zero.pt'),
              '--shards',str(paths[0])]
        with redirect_stdout(io.StringIO()):report=main(args)
        updated,_=load_checkpoint(self.folder/'zero.pt')
        for k,v in model.state_dict().items():
            if k.startswith('actor'):
                torch.testing.assert_close(v,updated.state_dict()[k],rtol=0,atol=0)
        self.assertEqual(report['controlled_unit_decisions'],0)
        self.assertEqual(report['active_windows'],0)
        self.assertEqual(report['history'][0]['policy_loss'],0.)
        self.assertEqual(report['auxiliary_skipped'],['RND: no controlled decisions'])

    def test_unit_replay_detects_cancelling_joint_errors(self):
        model,_,_,eps,_=self.fixtures(windows=(((0,6),),))
        ep=deepcopy(eps[0]); t=0
        for i,mult in ((0,1.01),(1,1/1.01)):
            action=int(ep['actions'][t,i]); row=ep['behavior_probabilities'][t,i]
            old=float(row[action]);new=old*mult
            row *= (1-new)/(1-old);row[action]=new
        # Joint probability is unchanged, but each actor's behavior is different.
        with self.assertRaisesRegex(ValueError,'per_unit'):
            replay_check(model,[ep],ratio_mode='per_agent')

    def test_per_agent_clips_each_ratio_and_averages_only_controlled_units(self):
        model,_,_,eps,_=self.fixtures(windows=(((1,4),),))
        ep=eps[0];ep['policy_advantage']=np.arange(6,dtype=np.float32)-2
        batch=tensor_batch([ep]); out=model(batch)
        active=batch['control_mask'] & batch['alive'] & batch['valid'][...,None]
        pred=primitive_log_probs(out,batch).gather(-1,batch['actions'][...,None]).squeeze(-1)
        old=batch['behavior_probabilities'].gather(-1,batch['actions'][...,None]).squeeze(-1).log()
        ratio=(pred[active]-old[active]).exp()
        advantage=batch['policy_advantage'][...,None].expand_as(active)[active]
        expected=-torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).mean()
        optimizer=torch.optim.SGD(model.parameters(),lr=0.)
        metrics=update_minibatch(model,optimizer,batch,entropy_coef=0.,value_coef=0.,ratio_mode='per_agent')
        self.assertAlmostEqual(metrics['policy_loss'],float(expected),places=12)
        self.assertEqual(metrics['decisions'],int(active.sum()))

    def test_joint_default_equals_explicit_joint(self):
        model,_,_,eps,_=self.fixtures(windows=(((1,4),),))
        eps[0]['policy_advantage']=eps[0]['advantage'].copy()
        batch=tensor_batch(eps); other=deepcopy(model)
        a=update_minibatch(model,torch.optim.SGD(model.parameters(),lr=.001),batch)
        b=update_minibatch(other,torch.optim.SGD(other.parameters(),lr=.001),batch,ratio_mode='joint')
        self.assertEqual(a,b)
        for key,value in model.state_dict().items():
            torch.testing.assert_close(value,other.state_dict()[key],rtol=0,atol=0)

    def test_option_rollout_rejects_bad_events_controls_and_eval(self):
        _,_,paths,_,_=self.fixtures(windows=(((1,4),),))
        path=paths[0]
        with np.load(path) as data:original={k:data[k].copy() for k in data.files}
        mutations=('event','outside','evaluation','window_id')
        for mutation in mutations:
            data=deepcopy(original);meta=json.loads(str(data['metadata_json'].item()))
            if mutation=='event':meta['window_events'][0]['end_step']=5
            elif mutation=='outside':data['base_action'][0,0]=2 if data['actions'][0,0]!=2 else 1
            elif mutation=='evaluation':meta['collection_mode']='option_eval'
            else:data['option_window_id'][2]=8
            data['metadata_json']=np.asarray(json.dumps(meta));np.savez_compressed(path,**data)
            with self.assertRaises(ValueError):
                load_rollout(shard_files([path],'zerg')[0],meta['model_sha256'],1.,.95,num_latents=4)

    def relational_episode(self):
        _,_,_,eps,_=self.fixtures(windows=(((1,4),),))
        ep=eps[0]
        # Mark the sole visible enemy as Baneling in a controlled public fixture.
        for t in range(6):
            for e in np.flatnonzero(ep['enemy_mask'][t]):
                ep['enemies'][t,e,:3]=[0,0,1]
                ep['enemies'][t,e,5]=1.-.1*t
        return ep

    def test_relational_fields_next_effects_fog_and_last_frame(self):
        ep=self.relational_episode()
        ep['summary'][2,0,1]=-.2;ep['summary'][2,1,1]=-.3
        ep['summary'][2,0,6]=1.
        rows=public_unit_relational_steps(ep)
        self.assertEqual(set(rows[0]),UNIT_RELATIONAL_KEYS)
        self.assertEqual(rows[1]['next_multi_ally_hit'],2)
        self.assertEqual(rows[1]['next_ally_shot_observed'][0],1)
        self.assertAlmostEqual(rows[1]['visible_bane_hp_drop'],3.,places=5)
        ep['enemy_mask'][2]=False
        self.assertEqual(public_unit_relational_steps(ep)[1]['visible_bane_hp_drop'],0.)
        self.assertEqual(rows[-1]['next_ally_hp_delta'],[0.]*5)
        self.assertEqual(rows[-1]['next_ally_shot_observed'],[0]*5)
        self.assertEqual(rows[-1]['visible_bane_hp_drop'],0.)
        self.assertEqual(rows[0]['ally_kind'][2],-1)

    def test_relational_hidden_fields_masked_nans_and_mortal_transition(self):
        ep=self.relational_episode();before=public_unit_relational_steps(ep)
        ep['outcome']='hidden_win';ep['terminal_hp']={'secret':999}
        ep['enemies'][~ep['enemy_mask']]=np.nan
        ep['allies'][~ep['alive']]=np.nan
        self.assertEqual(public_unit_relational_steps(ep),before)
        ep['alive'][2,0]=False;ep['control_mask'][2,0]=False
        ep['allies'][2,0]=0.;ep['summary'][2,0]=0.
        row=public_unit_relational_steps(ep)[1]
        self.assertEqual(row['next_ally_hp_delta'][0],-float(ep['allies'][1,0,5]))

    def test_relational_ast_negative_cases_example_and_cross_window_l1_cap(self):
        ep=self.relational_episode();rows=public_unit_relational_steps(ep)
        for source in ("def reward(ctx): return ctx['hidden_hp']", "def reward(ctx): return ctx.__class__",
                       'def reward(ctx):\n import os\n return 0', 'def reward(ctx):\n for i in ctx: pass\n return 0'):
            with self.assertRaises(ValueError):RewardSandbox(source,schema='unit_relational_v1')
        with self.assertRaises(ValueError):
            RewardSandbox("def reward(ctx): return ctx['ally_hp'][0]")
        hook=RewardSandbox('def reward(ctx): return .1 if ctx["latent_z"] == 0 else -.1',schema='unit_relational_v1')
        rewards=hook.episode_rewards(rows)
        self.assertLessEqual(float(np.abs(rewards).sum()),.25)
        example=RewardSandbox.from_spec(str(HERE/'rewards/bane_problem_example.py')+':reward',schema='unit_relational_v1')
        self.assertTrue(np.isfinite(example.episode_rewards(rows)).all())
        old=RewardSandbox('def reward(ctx): return 0.01')
        np.testing.assert_array_equal(old.episode_rewards(public_reward_steps(ep)),[.01]*6)

    def test_option_auxiliary_and_kl_orthogonal_cli(self):
        _,checkpoint,paths,_,_=self.fixtures(windows=(((0,2),(4,6)),((0,4),)))
        args=['--race','zerg','--checkpoint',str(checkpoint),'--ref-checkpoint',str(checkpoint),
              '--kl-coef','.01','--group-baseline','.5','--rnd-coef','.02','--mi-coef','.01',
              '--mi-steps','2','--reward-schema','unit_relational_v1','--ratio-mode','per_agent',
              '--reward-hook',str(HERE/'rewards/bane_problem_example.py')+':reward',
              '--epochs','2','--output',str(self.folder/'aux.pt')]
        for path in paths:args+=['--shards',str(path)]
        with redirect_stdout(io.StringIO()):report=main(args)
        self.assertEqual(report['reward_hook']['schema'],'unit_relational_v1')
        self.assertEqual(report['mi']['total_updates'],4)
        self.assertTrue(all(np.isfinite(row['policy_loss']) for row in report['history']))

        # A window-free intermediate generation must not erase trained novelty
        # or discriminator memories before the next active generation resumes.
        previous,saved=load_checkpoint(self.folder/'aux.pt')
        zero_path,_=option_fixture(previous,self.folder/'aux.pt',self.folder,20,())
        with redirect_stdout(io.StringIO()):
            zero_report=main(['--race','zerg','--checkpoint',str(self.folder/'aux.pt'),
                '--shards',str(zero_path),'--rnd-coef','.02','--mi-coef','.01','--epochs','1',
                '--output',str(self.folder/'aux_zero.pt')])
        zero_model,zero_saved=load_checkpoint(self.folder/'aux_zero.pt')
        self.assertEqual(len(zero_report['auxiliary_skipped']),2)
        for module in ('rnd','mi'):
            for key,value in saved['auxiliary_state'][module].items():
                torch.testing.assert_close(value,zero_saved['auxiliary_state'][module][key],rtol=0,atol=0)
            self.assertEqual(saved['auxiliary_state'][module+'_config'],zero_saved['auxiliary_state'][module+'_config'])
        active_path,_=option_fixture(zero_model,self.folder/'aux_zero.pt',self.folder,21,((0,6),))
        with redirect_stdout(io.StringIO()):
            resumed=main(['--race','zerg','--checkpoint',str(self.folder/'aux_zero.pt'),
                '--shards',str(active_path),'--rnd-coef','.02','--mi-coef','.01','--mi-steps','1',
                '--epochs','1','--output',str(self.folder/'resumed.pt')])
        self.assertTrue(resumed['rnd']['restored'])
        self.assertEqual(resumed['mi']['total_updates'],1)

    def test_window_bc_complete_prefix_and_masked_action_loss(self):
        paths=[]
        for i in range(8):
            path=expert_fixture(self.folder,'zerg',i)
            with np.load(path) as data:arrays={k:data[k].copy() for k in data.files}
            meta=json.loads(str(arrays['metadata_json'].item()))
            meta.update(mode='option_window',collection_mode='window_bc_collect',library='K0')
            arrays['window_mask']=np.zeros((3,5),bool);arrays['window_mask'][1:,0:2]=True
            arrays['metadata_json']=np.asarray(json.dumps(meta));np.savez_compressed(path,**arrays)
            paths.append(path)
        args=['--race','zerg','--control-mask-only','--epochs','1','--batch-size','1',
              '--hidden-dim','16','--validation-fraction','.25','--output',str(self.folder/'bc.pt')]
        for path in paths:args+=['--shards',str(path)]
        with redirect_stdout(io.StringIO()):report=bc_main(args)
        check=report['history'][0]['validation']
        self.assertEqual(check['beats'],6)
        self.assertEqual(check['alive_unit_beats'],8)
        self.assertEqual(report['validation_outcomes'],{'win':1,'loss':1})
        METRICS['window_bc_validation']=check


if __name__=='__main__':unittest.main()
