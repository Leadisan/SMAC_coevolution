"""Bounded CPU tests: public geometry, recurrent parity, BC/PPO and collection plumbing."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from . import ROOT
from .features import FeatureBuilder
from .model import ActorCritic, Config, export_numpy
from .numpy_inference import NumpyPolicy
from .rollout import LearningTeam, save_episode, manifest_slice
from .data import shard_files
from .bc_train import main as bc
from .ppo_train import main as ppo
from rl_v3.data import content_hash, save_checkpoint, load_checkpoint, INPUT_KEYS
from rl_v3.fm_runtime import legal_mask
from rl_v3.g6_fixtures import state
from rl_v3.ppo_train import load_rollout, replay_check
from rl_v3.test_model import _batch, _permute

HERE=Path(__file__).resolve().parent


class StopExpert:
    def act(self,s,base=None):
        return legal_mask(s).argmax(-1).tolist(),'stop'


def fixture_episode(folder,policy,digest,seed,mode='full_team',opening=None):
    team=LearningTeam(StopExpert(),policy,mode,sample_seed=seed)
    for t in range(4):team.act({'state':state('zerg',step=t)})
    terminal=team.finish({'state':state('zerg',step=4)},bool(seed%2))
    meta=dict(race='zerg',purpose='training',mode=mode,model_sha256=digest,expert_sha256='e'*64,
              scenario_sha256='scenario_'+str(opening or seed),initial_state_sha256='initial_'+str(opening or seed),
              sc2_seed=opening or seed,sample_seed=seed,outcome='win' if seed%2 else 'loss',
              sampling='categorical_temperature_1' if mode=='full_team' else 'expert_greedy',
              terminal_hp=dict(ally_hp_ratio=.7,enemy_hp_ratio=.1))
    destination=folder/f'{seed}.npz';save_episode(destination,team,meta,terminal)
    return destination,team


class ZergRLTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(93)
        (HERE/'runs').mkdir(exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(dir=HERE/'runs');self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)

    def test_public_zerg_geometry_and_offline_online_history(self):
        online,offline=FeatureBuilder(),FeatureBuilder()
        for t in range(3):
            s=state('zerg',own=[(107,8+t*.1,8),(9,9,8)],foes=[(107,14,8),(9,11,8)],step=t)
            mask=legal_mask(s);base=mask.argmax(-1).astype(np.int64);executed=base.copy();executed[0]=2
            row=dict(step=t+1,masks=mask.tolist(),allies={},visible_enemies={})
            for field in ('allies','visible_enemies'):
                for k,u in s[field].items():
                    if u['alive']:row[field][k]=[u['unit_type_id'],u['position'],u['health'],u['shield'],u['weapon_cooldown_loops'] if field=='allies' else None]
            a=online.build({'state':s},base);b=offline.build(row,base)
            for k in a:np.testing.assert_array_equal(a[k],b[k],err_msg=k)
            self.assertEqual(a['self_geometry'].shape,(5,16));self.assertEqual(a['enemy_edges'].shape,(5,5,11))
            self.assertEqual(a['self_geometry'][1,13],1.);self.assertEqual(a['enemy_edges'][0,1,8],1.)
            self.assertEqual(a['enemy_edges'][0,0,10],1.)
            self.assertFalse(a['enemy_edges'][2:].any());self.assertFalse(a['enemy_edges'][:,2:].any())
            if t:self.assertNotEqual(a['prev_base_action'][0],a['prev_exec_action'][0])
            online.commit(executed);offline.commit(executed)

    def test_torch_numpy_under_one_micro_causality_equivariance_and_dead_masks(self):
        model=ActorCritic(Config(hidden_dim=16)).eval();batch=_batch()
        rng=np.random.default_rng(555)
        batch['self_geometry']=rng.normal(size=(*batch['alive'].shape,16)).astype(np.float32)
        batch['enemy_edges']=rng.normal(size=(*batch['alive'].shape,5,11)).astype(np.float32)
        tensors={k:torch.as_tensor(v) for k,v in batch.items()}
        with torch.no_grad():original=model(tensors)
        export_numpy(model,self.path/'model.npz');policy=NumpyPolicy.load(self.path/'model.npz')
        out=policy.forward(batch)
        errors=[float(np.max(np.abs(out[k]-v.numpy()))) for k,v in original.items()]
        hidden=critic=None
        for t in range(6):
            result=policy.step({k:v[:,t] for k,v in batch.items()},hidden,critic)
            hidden,critic=result['final_hidden'],result['final_critic_hidden']
            for k in ('logits','values','termination_logits'):
                errors.append(float(np.max(np.abs(result[k]-original[k][:,t].numpy()))))
        self.assertLess(max(errors),1e-6);print('ZERG Torch/NumPy max_abs_error',max(errors),flush=True)
        future={k:v.clone() for k,v in tensors.items()}
        for k in ('allies','enemies','global','enemy_edges','ally_edges','self_geometry'):future[k][:,3:]*=-7
        with torch.no_grad():changed=model(future)
        for k in ('logits','values','hidden','critic_hidden','termination_logits'):
            self.assertTrue(torch.equal(original[k][:,:3],changed[k][:,:3]),k)
        dirty={k:v.clone() for k,v in tensors.items()}
        live=tensors['alive']&tensors['valid'][...,None]
        seen=tensors['enemy_mask']&tensors['valid'][...,None]
        for k in ('allies','summary','self_geometry'):dirty[k][~live]=float('nan')
        dirty['enemies'][~seen]=float('nan')
        dirty['ally_edges'][~(live.unsqueeze(-1)&live.unsqueeze(-2))]=float('nan')
        dirty['enemy_edges'][~(live.unsqueeze(-1)&seen.unsqueeze(-2))]=float('nan')
        with torch.no_grad():masked=model(dirty)
        for k in original:self.assertTrue(torch.equal(original[k],masked[k]),k)
        self.assertTrue((original['hidden'][~live]==0).all())
        ap=np.array([2,0,4,1,3]);ep=np.array([4,3,1,2,0])
        with torch.no_grad():permuted=model({k:torch.as_tensor(v) for k,v in _permute(batch,ap,ep).items()})
        expected=original['logits'][:,:,ap];expected=torch.cat((expected[...,:6],expected[...,6:][...,ep]),-1)
        torch.testing.assert_close(permuted['logits'],expected,rtol=0,atol=1e-6)
        torch.testing.assert_close(permuted['values'],original['values'],rtol=0,atol=1e-6)
        model(tensors)['values'].sum().backward()
        for name,param in model.named_parameters():
            self.assertEqual(param.grad is not None,name.startswith(('critic_','value.')),name)

    def test_bc_ppo_kl_group_baseline_and_terminal_hp_roundtrip_cpu(self):
        initial=ActorCritic(Config(hidden_dim=8));checkpoint=self.path/'initial.pt'
        weights=save_checkpoint(initial,checkpoint,dict(method='test'));digest=content_hash(weights)
        policy=NumpyPolicy.load(weights)
        demo=self.path/'demo';demo.mkdir()
        for seed in range(971501,971507):fixture_episode(demo,None,'',seed,mode='expert')
        self.assertEqual(len(shard_files(sorted(demo.glob('*.npz')))),6)
        bcdir=self.path/'bc';bcdir.mkdir()
        report=bc(['--shards',str(demo),'--init-checkpoint',str(checkpoint),'--output',str(bcdir/'model.pt'),
                   '--epochs','1','--batch-size','2','--workers','0','--device','cpu','--move-weight','1.2','--cosine-lr'])
        self.assertIsNotNone(report['parent_checkpoint_sha256'])
        self.assertTrue((bcdir/'model_best.npz').is_file())
        sample=self.path/'sample';sample.mkdir()
        for seed in (975101,975102):fixture_episode(sample,policy,digest,seed,opening=975100)
        files=shard_files(sorted(sample.glob('*.npz')))
        episodes=[load_rollout(x,digest,1.,.95,.01)[0] for x in files]
        evidence=replay_check(initial,episodes,2,'cpu');self.assertLess(evidence['max_joint_logp_error'],1e-4)
        report=ppo(['--checkpoint',str(checkpoint),'--ref-checkpoint',str(checkpoint),'--kl-coef','.1',
                    '--shards',str(sample),'--output',str(self.path/'next.pt'),'--group-baseline','.5',
                    '--terminal-hp-coef','.01','--epochs','1','--batch-size','2','--device','cpu'])
        self.assertEqual(report['grouped_episodes'],2)
        restored,_=load_checkpoint(self.path/'next.pt');self.assertEqual(restored.config.race,'zerg')
        print('ZERG PPO replay',evidence,flush=True)

    def test_rng_independence_resets_hybrid_bypasses_and_illegal_rejection(self):
        weights=self.path/'policy.npz';export_numpy(ActorCritic(Config(hidden_dim=8)),weights)
        policy=NumpyPolicy.load(weights);digest=content_hash(weights)
        _,a=fixture_episode(self.path,policy,digest,980001)
        _,b=fixture_episode(self.path,policy,digest,980002)
        self.assertFalse(np.array_equal([r['actions'] for r in a.records],[r['actions'] for r in b.records]))
        fresh=LearningTeam(StopExpert(),policy,'full_team',sample_seed=980001)
        for t in range(4):self.assertEqual(fresh.act({'state':state('zerg',step=t)}),a.records[t]['actions'].tolist())
        greedy=LearningTeam(StopExpert(),policy,'full_team',greedy=True)
        hybrid=LearningTeam(StopExpert(),policy,'hybrid',hybrid_cfg='hybrid_mode=nn_only')
        baseline=LearningTeam(StopExpert(),policy,'hybrid',hybrid_cfg='hybrid_mode=g_only')
        for t in range(4):
            payload={'state':state('zerg',step=t)}
            self.assertEqual(hybrid.act(payload),greedy.act(payload))
            self.assertEqual(baseline.act(payload),[1,1,0,0,0])
        class Illegal:
            def act(self,s,base):return [10]*5,'bad'
        with self.assertRaises(ValueError):LearningTeam(Illegal()).act({'state':state('zerg')})
        # A searched action is deliberately not admissible as an on-policy draw.
        hybrid.records[-1]['terminated']=np.bool_(True)

    def test_manifest_formal_exclusion_and_numpy_only_import(self):
        manifests=HERE.parent/'manifests'
        data,indices=manifest_slice(manifests/'z_dev.json',3,2)
        self.assertEqual(indices,[3,4]);self.assertEqual(len(data['episodes']),300)
        with self.assertRaises(ValueError):manifest_slice(manifests/'z_dev.json',299,2)
        with self.assertRaises(ValueError):manifest_slice(manifests/'t_dev.json',0,1)
        with self.assertRaises(ValueError):manifest_slice(manifests/'z_formal_1.json',0,1)
        self.assertEqual(manifest_slice(manifests/'z_formal_1.json',0,1,'evaluation')[1],[0])
        python=ROOT/'SMAC_skills/sc2_skill_adapter/.venv/bin/python'
        program='from artifacts.tz90_20261129.zerg_rl.rollout import manifest_slice; import sys; assert "torch" not in sys.modules; print("NumPy-only collector PASS")'
        result=subprocess.run([str(python),'-B','-c',program],cwd=ROOT,text=True,capture_output=True,check=True)
        print(result.stdout.strip(),flush=True)


if __name__=='__main__':unittest.main(verbosity=2)
