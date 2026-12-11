"""CPU-only synthetic recurrent PPO and disabled-hook integration tests."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from rl_v4.paths import HERE, configure_runtime
configure_runtime()
from rl_v4.model import ActorCritic, Config, save_checkpoint, load_checkpoint
from rl_v4.numpy_inference import NumpyLatentPolicy
from rl_v4.data import content_hash, shard_files, tensor_batch
from rl_v4.ppo_train import (main, gae, replay_check, load_rollout, joint_statistics,
                             selected_policy_kl, update_minibatch, apply_auxiliary_rewards,
                             verify_behavior_artifact)
from rl_v3.learning_extensions import blend_group_baseline
from rl_v3.baseline import G_ARM_SHA256
from rl_v3.test_features import trace_row


METRICS = {}


def synthetic_episode(model, checkpoint, directory, sample_seed=2001, won=True, window=2):
    """A public-observation fixture, not a native game or performance claim."""
    if model.config.race == 'zerg':
        from zerg_rl.features import FeatureBuilder
    else:
        from rl_v3.features import FeatureBuilder
    builder = FeatureBuilder()
    policy = NumpyLatentPolicy.load(checkpoint.with_suffix('.npz'))
    hidden = critic = None
    records = []
    rng = np.random.default_rng(sample_seed)
    for t in range(6):
        row = trace_row(t+1)
        row['allies']['u0'][1][0] += .1*t
        row['allies']['u0'][4] = float((6-t) % 4)
        if model.config.race == 'zerg':
            for raw in (*row['allies'].values(), *row['visible_enemies'].values()):
                raw[0] = {74:107, 73:105}[raw[0]]
                raw[2], raw[3] = (90. if raw[0] == 107 else 35.), 0.
        base = np.asarray([9, 1, 0, 0, 0], np.int64)
        frame = builder.build(row, base)
        frame['latent_z'] = np.int64((t//window)%model.config.num_latents if model.config.num_latents else -1)
        out = policy.step({k: np.asarray(v)[None] for k, v in frame.items()}, hidden,
                          critic_hidden=critic)
        hidden, critic = out['final_hidden'], out['final_critic_hidden']
        logits = np.asarray(out['logits'][0], np.float64)
        logits = np.where(frame['legal'], logits, -1e9)
        probability = np.exp(logits-logits.max(-1, keepdims=True))
        probability /= probability.sum(-1, keepdims=True)
        actions = np.zeros(5, np.int64)
        for i in np.flatnonzero(frame['alive']):
            actions[i] = rng.choice(11, p=probability[i])
        logp = sum(np.log(probability[i, actions[i]]) for i in np.flatnonzero(frame['alive']))
        builder.commit(actions)
        frame.update(base_action=base, actions=actions, control_mask=frame['alive'].copy(),
                     effective_legal=frame['legal'].copy(), old_log_prob=np.float64(logp),
                     old_values=np.float32(out['values'][0]), rewards=np.float32(0),
                     terminated=np.bool_(t==5), truncated=np.bool_(False),
                     termination_action=np.int64(0), termination_mask=np.bool_(False),
                     behavior_probabilities=probability)
        records.append(frame)
    records[-1]['rewards'] = np.float32(won)
    ep = {k: np.stack([r[k] for r in records]) for k in records[0]}
    metadata = dict(purpose='training', race=model.config.race, panel='g7_synthetic_dev',
                    model_sha256=content_hash(checkpoint.with_suffix('.npz')),
                    g_arm_sha256=G_ARM_SHA256, expert_sha256='a'*64,
                    sampling='categorical_temperature_1', mode='full_team',
                    initial_state_sha256='b'*64, scenario_sha256='c'*64, sc2_seed=987654321,
                    sample_seed=sample_seed, outcome='win' if won else 'loss',
                    num_latents=model.config.num_latents, latent_window=window,
                    terminal_hp={'ally_hp_ratio':.6, 'enemy_hp_ratio':.2})
    path = directory / f'episode_{sample_seed}.npz'
    np.savez_compressed(path, **ep, metadata_json=np.asarray(json.dumps(metadata)),
                        model_sha256=np.asarray(metadata['model_sha256']), bootstrap_value=np.float32(0.))
    return path, metadata


class LearningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=HERE/'runs')
        self.directory = Path(self.tmp.name)
        torch.manual_seed(71)

    def tearDown(self):
        self.tmp.cleanup()

    def model_and_episode(self, race='protoss', K=4, seed=2001, won=True):
        model = ActorCritic(Config(hidden_dim=16, race=race, num_latents=K, latent_init_seed=27))
        path = self.directory / f'{race}_{K}_{seed}.pt'
        save_checkpoint(model, path, {'method':'fixture'})
        shard, metadata = synthetic_episode(model, path, self.directory, seed, won)
        item = shard_files([shard], race)[0]
        episode, metadata = load_rollout(item, metadata['model_sha256'], 1., .95, num_latents=K)
        return model, path, shard, episode, metadata

    def test_numpy_behavior_probabilities_replay_both_races(self):
        for race in ('protoss', 'zerg'):
            for K in (0, 4):
                with self.subTest(race=race, K=K):
                    model, _, _, ep, _ = self.model_and_episode(race, K, 2001+K+(race=='zerg')*10)
                    result = replay_check(model, [ep], 1)
                    METRICS[f'{race}_K{K}_replay'] = result
                    self.assertLess(result['max_joint_logp_error'], 1e-6)
                    changed = deepcopy(ep)
                    changed['old_log_prob'][0] += .01
                    with self.assertRaises(ValueError):
                        replay_check(model, [changed])

    def test_k0_reference_kl_matches_and_has_actor_gradient(self):
        model, _, _, ep, _ = self.model_and_episode()
        reference = ActorCritic(Config(hidden_dim=16))
        reference.load_state_dict({k:v for k,v in model.state_dict().items() if not k.startswith(('actor_latent.','critic_latent.'))})
        reference.requires_grad_(False)
        batch = tensor_batch([ep])
        out, ref = model(batch), reference(batch)
        kl = selected_policy_kl(out, ref, batch).mean()
        self.assertGreater(float(kl), 0.)
        kl.backward()
        self.assertGreater(float(model.actor_latent.weight.grad.abs().sum()), 0.)
        self.assertIsNone(model.critic_latent.weight.grad)
        self.assertTrue(all(x.grad is None for x in reference.parameters()))

    def test_group_baseline_math_and_true_rewards_unchanged(self):
        episodes = [dict(terminated=np.array([False,True]), advantage=np.array([.2,.4]), returns=np.ones(2)) for _ in range(2)]
        metadata = [dict(scenario_sha256='same', initial_state_sha256='same', sc2_seed=11,
                         model_sha256='same', sample_seed=i, outcome='win' if i==0 else 'loss') for i in range(2)]
        self.assertEqual(blend_group_baseline(episodes, metadata, .5, .9), 2)
        np.testing.assert_allclose(episodes[0]['advantage'], [.55,.7])
        np.testing.assert_allclose(episodes[1]['advantage'], [-.35,-.3])
        np.testing.assert_array_equal(episodes[0]['returns'], [1,1])
        metadata[1]['sample_seed'] = 0
        with self.assertRaises(ValueError):
            blend_group_baseline(episodes, metadata, .5)

    def test_default_hooks_do_not_instantiate_or_mutate_real_rewards(self):
        _, _, _, ep, metadata = self.model_and_episode()
        original = ep['rewards'].copy()
        with patch('rl_v4.rnd.RND', side_effect=AssertionError('disabled RND constructed')):
            metrics, x = apply_auxiliary_rewards([ep], [metadata])
        np.testing.assert_array_equal(ep['rewards'], original)
        np.testing.assert_array_equal(ep['training_rewards'], original)
        self.assertEqual(metrics['unshaped_win_rate'], 1.)
        self.assertIsNone(x)

    def test_terminal_hp_only_final_and_hash_mismatch_rejected(self):
        _, _, shard, ep, metadata = self.model_and_episode()
        item = shard_files([shard])[0]
        shaped, _ = load_rollout(item, metadata['model_sha256'], 1., .95, .1, 4)
        np.testing.assert_array_equal(shaped['rewards'][:-1], ep['rewards'][:-1])
        self.assertAlmostEqual(float(shaped['rewards'][-1]), 1.04, places=6)
        np.testing.assert_array_equal(shaped['environment_rewards'], ep['rewards'])
        with self.assertRaises(ValueError):
            load_rollout(item, 'wrong', 1., .95, num_latents=4)
        with self.assertRaises(ValueError):
            load_rollout(item, metadata['model_sha256'], 1., .95, num_latents=0)

    def test_cpu_one_update_and_roundtrip_for_both_races(self):
        for race in ('protoss', 'zerg'):
            model, checkpoint, shard, _, _ = self.model_and_episode(race, 4, 2100+(race=='zerg'))
            output = self.directory / f'{race}_trained.pt'
            report = main(['--race',race,'--checkpoint',str(checkpoint),'--shards',str(shard),
                           '--output',str(output),'--epochs','1','--batch-size','1', '--device','cpu'])
            restored, saved = load_checkpoint(output)
            self.assertEqual(saved['training']['method'], 'Latent-PPO')
            self.assertEqual(restored.config.race, race)
            self.assertEqual(report['unshaped_win_rate'], 1.)
            self.assertTrue(any(not torch.equal(v, model.state_dict()[k]) for k,v in restored.state_dict().items()))

    def test_hotstart_separate_collection_and_cli_dry_run(self):
        _, checkpoint, shard, _, _ = self.model_and_episode('protoss', 0)
        output = self.directory/'latent_init.pt'
        report = main(['--init-checkpoint',str(checkpoint),'--num-latents','4','--seed','9',
                       '--output',str(output)])
        model, saved = load_checkpoint(output)
        self.assertEqual(model.config.num_latents,4)
        self.assertEqual(report['optimizer_steps'],0)
        with self.assertRaises(SystemExit):
            main(['--init-checkpoint',str(checkpoint),'--num-latents','4','--shards',str(shard),
                  '--output',str(self.directory/'invalid.pt')])
        dry = main(['--checkpoint',str(checkpoint),'--shards',str(shard),'--output',str(self.directory/'dry.pt'), '--dry-run'])
        self.assertTrue(dry['dry_run'])
        self.assertFalse((self.directory/'dry.pt').exists())

    def test_rnd_mi_reward_hook_integration_and_checkpoint_state(self):
        _, checkpoint, shard, ep, _ = self.model_and_episode()
        hook = self.directory/'public_bonus.py'
        hook.write_text('def reward(ctx):\n    return 0.1 if ctx["alive"][0] else -0.1\n')
        output = self.directory/'auxiliary.pt'
        report = main(['--checkpoint',str(checkpoint),'--shards',str(shard),'--output',str(output),
                       '--epochs','1','--batch-size','1','--rnd-coef','.02','--mi-coef','.01',
                       '--reward-hook',str(hook)+':reward','--reward-cap','.25'])
        _, saved = load_checkpoint(output)
        self.assertIn('rnd', saved['auxiliary_state'])
        self.assertIn('mi', saved['auxiliary_state'])
        self.assertLessEqual(report['history'][0]['reward_hook_abs_sum'], .250001)
        self.assertEqual(report['unshaped_win_rate'], 1.)
        with np.load(shard) as d:
            np.testing.assert_array_equal(d['rewards'], ep['environment_rewards'])

    def test_companion_integrity_numpy_checkpoint_and_cpu_dry_run(self):
        model, checkpoint, shard, _, _ = self.model_and_episode()
        _, saved = load_checkpoint(checkpoint)
        expected = content_hash(checkpoint.with_suffix('.npz'))
        self.assertEqual(verify_behavior_artifact(model, saved, checkpoint), expected)
        bad = dict(saved, numpy_sha256='not_the_frozen_artifact')
        with self.assertRaises(ValueError):
            verify_behavior_artifact(model, bad, checkpoint)
        numpy_source = checkpoint.with_suffix('.npz')
        with patch('torch.cuda._lazy_init', side_effect=AssertionError('dry-run touched GPU')):
            report = main(['--checkpoint',str(numpy_source),'--shards',str(shard),
                           '--output',str(self.directory/'not_written.pt'),'--device','cuda','--dry-run'])
        self.assertTrue(report['dry_run'])
        self.assertFalse((self.directory/'not_written.pt').exists())

    def test_recorded_probability_corruption_rejected(self):
        _, _, shard, _, metadata = self.model_and_episode()
        with np.load(shard, allow_pickle=False) as d:
            fields = {k:d[k] for k in d.files}
        fields['behavior_probabilities'][0,0,1] += .1
        corrupt = self.directory/'corrupted.npz'
        np.savez_compressed(corrupt, **fields)
        with self.assertRaisesRegex(ValueError, 'behavior probabilities'):
            load_rollout(shard_files([corrupt])[0], metadata['model_sha256'], 1., .95, num_latents=4)


if __name__ == '__main__':
    unittest.main()
