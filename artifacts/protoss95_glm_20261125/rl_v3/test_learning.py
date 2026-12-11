"""Tiny supervised and on-policy numerical tests. No SC2 process or long training run."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from .paths import configure_runtime

configure_runtime()

import numpy as np
import torch

from .baseline import G_ARM_SHA256, HERE
from .bc_train import evaluate_or_train
from .data import (EpisodeFile, ImitationData, content_hash, development_split, discover_shards,
                   load_checkpoint, save_checkpoint, shard_files, tensor_batch)
from .features import FeatureBuilder
from .model import ActorCritic, Config
from .numpy_inference import NumpyPolicy
from .ppo_train import (gae, joint_statistics, load_rollout, main as ppo, normalize_policy_advantages,
                        replay_check, selected_policy_kl, update_minibatch)
from .rollout import probabilities
from .test_features import trace_row


def sample_shard(folder, policy, digest, mode, seed, contract=False):
    dest = folder / f'g{seed:04d}_m00' / 'episode.npz'
    dest.parent.mkdir()
    base = np.array([9,1,0,0,0], dtype=np.int64)
    rng = np.random.default_rng(seed)
    builder = FeatureBuilder()
    hidden = None
    critic_hidden = None
    records = []
    for t in range(5):
        row = trace_row(t+1)
        roles = np.array([1,2,0,0,0]) if mode == 'pair_option' and t < 3 else np.zeros(5,np.int64)
        focus = np.zeros(5, np.int64)
        protected = np.zeros(5, bool)
        if contract:
            row['allies']['u2'] = [74, [8., 7.], 80., 80., 0.]
            row['masks'][2] = row['masks'][0].copy()
            base[2] = 1
            if t < 3:
                roles[2] = 3
                protected[2] = True
                focus[3] = 1
        feat = builder.build(row, base, roles, enemy_roles=focus, protected_mask=protected)
        pred = policy.step({k:v[None] for k,v in feat.items()}, hidden, **(
            {'critic_hidden': critic_hidden} if critic_hidden is not None else {}))
        hidden = pred['final_hidden']
        critic_hidden = pred.get('final_critic_hidden')
        # Exercise continue, learned stop, and two G-only tail beats in the pair trace.
        term_mask = mode == 'pair_option' and t in (1,2)
        stop = term_mask and t == 2
        control = feat['alive'].copy() if mode == 'full_team' else np.isin(roles,(1,2)) & (not stop)
        a = base.copy()
        effective = feat['legal'].copy()
        if contract and t < 3:
            effective[:2, 2:6] = False
        logits = np.where(effective, pred['logits'][0], -1e9)
        prob = probabilities(logits); logp = 0.
        for unit in np.flatnonzero(control):
            a[unit] = rng.choice(11, p=prob[unit]); logp += np.log(prob[unit,a[unit]])
        if term_mask:
            z = pred['termination_logits'][0]
            logp -= np.logaddexp(0., -z if stop else z)
        builder.commit(a)
        records.append(dict(**feat, actions=a, control_mask=control, old_log_prob=np.float32(logp),
                            old_values=np.float32(pred['values'][0]), rewards=np.float32(t==4),
                            terminated=np.bool_(t==4), truncated=np.bool_(False),
                            termination_action=np.int64(stop), termination_mask=np.bool_(term_mask)))
        if contract:
            records[-1]['effective_legal'] = effective
        else:
            records[-1].pop('protected_mask', None)
            records[-1].pop('enemy_roles', None)
    meta = dict(purpose='training', model_sha256=digest, mode=mode, sampling='categorical_temperature_1',
                outcome='win', initial_state_sha256=str(seed), sc2_seed=seed, sample_seed=seed,
                g_arm_sha256=G_ARM_SHA256)
    np.savez_compressed(dest, **{k:np.stack([r[k] for r in records]) for k in records[0]},
                        bootstrap_value=np.float32(0.), metadata_json=np.asarray(json.dumps(meta)),
                        model_sha256=np.asarray(digest))
    return dest


class LearningTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.tmp_parent = HERE / 'runs/tmp'
        self.tmp_parent.mkdir(parents=True, exist_ok=True)

    def test_gae_terminal_and_collector_cutoff(self):
        r = np.array([0,1],np.float32); v = np.array([.2,.4],np.float32)
        no = np.array([False,False]); end = np.array([False,True])
        adv, ret = gae(r,v,end,no,0.,1.,1.)
        np.testing.assert_allclose(ret,[1,1]); np.testing.assert_allclose(adv,[.8,.6])
        adv, ret = gae(np.zeros_like(r),v,no,end,.8,.5,.25)
        np.testing.assert_allclose(ret,[.2,.4]); np.testing.assert_allclose(adv,0.,atol=1e-7)
        _, ret = gae(np.zeros_like(r),v,no,end,.6,.8,1.)
        np.testing.assert_allclose(ret,[.384,.48])

    def test_scoring_has_no_gradient_on_uncontrolled_actions(self):
        z = torch.randn(1,3,5,11,requires_grad=True)
        stop = torch.randn(1,3,requires_grad=True)
        batch = dict(legal=torch.ones(1,3,5,11,dtype=torch.bool), valid=torch.ones(1,3,dtype=torch.bool), actions=torch.zeros(1,3,5,dtype=torch.long),
                     control_mask=torch.zeros(1,3,5,dtype=torch.bool), termination_mask=torch.tensor([[False,True,False]]),
                     termination_action=torch.tensor([[0,1,0]]))
        batch['control_mask'][0,0,[0,2]] = True
        logp, ent, active = joint_statistics(dict(logits=z,termination_logits=stop),batch)
        self.assertEqual(active.tolist(),[[True,True,False]])
        self.assertAlmostEqual(logp[0,1].item(),torch.nn.functional.logsigmoid(stop[0,1]).item(),places=6)
        (logp+ent*.01).sum().backward()
        self.assertFalse(z.grad[~batch['control_mask']].any()); self.assertTrue(z.grad[batch['control_mask']].any())
        self.assertFalse(stop.grad[~batch['termination_mask']].any()); self.assertTrue(stop.grad[batch['termination_mask']].any())

    def test_replay_bc_and_ppo_roundtrip(self):
        with tempfile.TemporaryDirectory(dir=self.tmp_parent) as tmp:
            root = Path(tmp); m = ActorCritic(Config(hidden_dim=8))
            initial = root / 'initial.pt'; weights = save_checkpoint(m,initial,{'method':'test'})
            digest = content_hash(weights); inference = NumpyPolicy.load(weights)
            for i,mode in enumerate(('full_team','pair_option')):
                folder=root/mode; folder.mkdir()
                path=sample_shard(folder,inference,digest,mode,seed=i)
                self.assertEqual(discover_shards([folder]),[path]); item=shard_files([path])[0]
                with self.assertRaisesRegex(ValueError,'hash mismatch'):
                    load_rollout(item,'wrong',1.,.95)
                ep,_=load_rollout(item,digest,1.,.95)
                model,_=load_checkpoint(initial)
                report=replay_check(model,[ep],1,'cpu')
                self.assertLess(report['max_joint_logp_error'],1e-5)
                altered={**ep,'old_log_prob':ep['old_log_prob']+.3}
                with self.assertRaisesRegex(ValueError,'replay disagreement'):
                    replay_check(model,[altered],1,'cpu')
                out=root/f'{mode}.pt'; meta=ppo(['--checkpoint',str(initial),'--shards',str(folder),
                                                '--output',str(out),'--epochs','1','--batch-size','1'])
                self.assertEqual(meta['controlled_decisions'],5 if i==0 else 3)
                trained,_=load_checkpoint(out)
                self.assertGreater(float((trained.memory.weight_ih-m.memory.weight_ih).abs().max().detach()),0.)
                demo=ImitationData([item])[0]; self.assertTrue(np.isnan(demo['win_target']).all())
                acc=evaluate_or_train(model,[tensor_batch([demo],'cpu')],'cpu',torch.optim.Adam(model.parameters()),0.)
                self.assertEqual(acc['alive_unit_beats'],10); self.assertIn('joint_action_accuracy',acc)
                # Actor weights (including Adam momentum) remain unchanged on G-only observations.
                ep['control_mask'][:]=False; ep['termination_mask'][:]=False
                normalize_policy_advantages([ep]); batch=tensor_batch([ep],'cpu'); opt=torch.optim.Adam(trained.parameters())
                before={k:v.detach().clone() for k,v in trained.named_parameters()}
                update_minibatch(trained,opt,batch,.2,.01,.5,1.)
                for k,v in trained.named_parameters():
                    if not k.startswith(('critic_', 'value.')):
                        self.assertTrue(torch.equal(before[k],v))
                self.assertFalse(torch.equal(before['value.weight'],trained.value.weight))

    def test_contract_replay_and_frozen_checkpoint_kl(self):
        with tempfile.TemporaryDirectory(dir=self.tmp_parent) as tmp:
            root = Path(tmp)
            trained = ActorCritic(Config(hidden_dim=8))
            weights = save_checkpoint(trained, root / 'start.pt', {'method': 'test'})
            digest = content_hash(weights)
            path = sample_shard(root, NumpyPolicy.load(weights), digest, 'pair_option', 7, contract=True)
            item = shard_files([path])[0]
            ep, _ = load_rollout(item, digest, 1., .95)
            self.assertEqual(ep['roles'][0].tolist(), [1, 2, 3, 0, 0])
            self.assertFalse(ep['control_mask'][:, 2].any())
            self.assertTrue(ep['protected_mask'][0, 2])
            self.assertEqual(ep['enemy_roles'][0, 3], 1)
            check = replay_check(trained, [ep], 1, 'cpu')
            self.assertLess(check['max_joint_logp_error'], 1e-5)
            with self.assertRaisesRegex(ValueError, 'replay disagreement'):
                replay_check(trained, [{**ep, 'effective_legal': ep['legal']}], 1, 'cpu')
            normalize_policy_advantages([ep])
            batch = tensor_batch([ep], 'cpu')
            old = deepcopy(trained)
            with torch.no_grad():
                old.basic_action.bias[1] += .8
                old.termination.bias += .35
            # A coefficient of zero must reproduce the original PPO update bit for bit.
            a, b = deepcopy(trained), deepcopy(trained)
            for model, keyword_args in ((a, {}), (b, dict(ref_model=old, kl_coef=0.))):
                opt = torch.optim.Adam(model.parameters(), lr=1e-4)
                update_minibatch(model, opt, batch, .2, .01, .5, .5, **keyword_args)
            for name, param in a.state_dict().items():
                self.assertTrue(torch.equal(param, b.state_dict()[name]), name)
            initial_reference = {k: v.clone() for k, v in old.state_dict().items()}
            reference_file = root / 'reference.pt'
            save_checkpoint(old, reference_file, {'method': 'test'})
            report = ppo(['--checkpoint', str(root / 'start.pt'), '--shards', str(path),
                          '--output', str(root / 'result.pt'), '--epochs', '1',
                          '--ref-checkpoint', str(reference_file), '--kl-coef', '.1'])
            self.assertGreater(report['history'][0]['reference_kl'], 0.)
            self.assertEqual(report['reference_checkpoint_sha256'], content_hash(reference_file))
            reloaded, _ = load_checkpoint(reference_file)
            for k, v in reloaded.state_dict().items():
                self.assertTrue(torch.equal(v, initial_reference[k]))
            # A hand-edit cannot introduce an empty set on a controlled unit.
            with np.load(path, allow_pickle=False) as archive:
                broken = dict(archive)
            broken['effective_legal'][0, 0] = False
            np.savez_compressed(path, **broken)
            with self.assertRaisesRegex(ValueError, 'empty contract intersection'):
                load_rollout(item, digest, 1., .95)

    def test_forward_kl_masks_and_gradients(self):
        control = torch.tensor([[[True, False, False, False, False], [False]*5, [False]*5]])
        term = torch.tensor([[False, True, False]])
        native = torch.ones(1, 3, 5, 11, dtype=torch.bool)
        effective = native.clone()
        effective[..., 2:] = False
        batch = dict(legal=native, effective_legal=effective, valid=torch.ones_like(term),
                     control_mask=control, termination_mask=term)
        current = dict(logits=torch.randn(1, 3, 5, 11, requires_grad=True),
                       termination_logits=torch.randn(1, 3, requires_grad=True))
        ref = {k: torch.randn_like(v, requires_grad=True) for k, v in current.items()}
        penalty = selected_policy_kl(current, ref, batch)
        torch.testing.assert_close(selected_policy_kl(current, current, batch), torch.zeros_like(penalty))
        categorical = torch.distributions.Categorical
        bernoulli = torch.distributions.Bernoulli
        exact_kl = torch.distributions.kl_divergence
        torch.testing.assert_close(penalty[0, 0], exact_kl(categorical(logits=current['logits'][0,0,0,:2]),
                                                          categorical(logits=ref['logits'][0,0,0,:2])))
        torch.testing.assert_close(penalty[0, 1], exact_kl(bernoulli(logits=current['termination_logits'][0,1]),
                                                          bernoulli(logits=ref['termination_logits'][0,1])))
        self.assertEqual(penalty[0, 2].item(), 0.)
        penalty.sum().backward()
        self.assertTrue(all(t.grad is None for t in ref.values()))
        self.assertTrue(current['logits'].grad[control].any())
        self.assertFalse(current['logits'].grad[~control].any())
        self.assertFalse(current['logits'].grad[~effective].any())
        self.assertTrue(current['termination_logits'].grad[term].any())
        self.assertFalse(current['termination_logits'].grad[~term].any())

    def test_related_openings_cannot_cross_development_split(self):
        data=[EpisodeFile(Path(str(i)),opening,seed,'','') for i,(opening,seed) in
              enumerate([('a','1'),('a','2'),('b','2'),('c','3'),('d','4')])]
        tr,va=development_split(data,.5,19)
        self.assertFalse({e.opening for e in tr}&{e.opening for e in va})
        self.assertFalse({e.seed for e in tr}&{e.seed for e in va})


if __name__=='__main__':
    unittest.main()
