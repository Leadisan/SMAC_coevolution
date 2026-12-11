"""G-8 RND migration/normalization and bounded MI training, CPU only."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from .paths import HERE
from .rnd import RND, RunningMeanStd, public_relative_features
from .mi import TrajectoryDiscriminator, train_discriminator
from .test_exploration_v4 import episode
from rl_v3.features import geometry_features


METRICS = {}


def separable_episodes():
    result = []
    rng = np.random.default_rng(901)
    velocities = np.asarray([[.02, 0.], [-.02, 0.], [0., .02], [0., -.02]])
    for repeat in range(8):
        jitter = rng.uniform(-.005, .005, (5, 2)).astype(np.float32)
        for z in range(4):
            ep = episode(steps=6)
            start = np.asarray([[.35+.01*i, .35+.01*i] for i in range(5)], np.float32)+jitter
            ep['allies'][..., 3:5] = start[None]+np.arange(6)[:, None, None]*velocities[z]
            ep['enemies'][..., 3:5] = np.asarray([[.6+.01*i, .6+.01*i] for i in range(5)])
            ep['allies'][..., 7] = .3
            ep['global'][..., 5:7] = ep['allies'][..., 3:5].mean(1)
            ep['latent_z'][:] = z
            ep.update(geometry_features(ep))
            result.append(ep)
    return result


class IntrinsicG8Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_rms_twenty_generations_does_not_zero_positive_declining_errors(self):
        rms = RND(3, seed=2, normalizer_mode='rms', decay=.8)
        old = RND(3, seed=2, normalizer_mode='centered', decay=.99)
        observations = np.zeros((4, 3), np.float32)
        rms_rewards, old_rewards = [], []
        for generation in range(20):
            errors = torch.tensor([.8, 1., 1.2, 1.4]) * .8**generation
            with patch.object(rms, 'errors', return_value=errors), patch.object(old, 'errors', return_value=errors):
                a = rms.intrinsic(observations)
                b = old.intrinsic(observations)
            self.assertTrue((a > 0).all())
            self.assertTrue((a <= 1).all())
            rms_rewards.append(float(a.mean()))
            old_rewards.append(float(b.mean()))
        self.assertEqual(old_rewards[-1], 0.)
        self.assertGreater(rms_rewards[-1], 0.)
        METRICS['rnd_twenty_generation_rms_bonus'] = rms_rewards
        METRICS['rnd_twenty_generation_centered_bonus'] = old_rewards
        with patch.object(rms, 'errors', return_value=torch.zeros(4)):
            np.testing.assert_array_equal(rms.intrinsic(observations), np.zeros(4))

    def test_second_moment_ema_math_and_frozen_stats(self):
        stats = RunningMeanStd(decay=.8)
        stats.update(torch.tensor([1., 3.]))
        self.assertAlmostEqual(float(stats.second_moment), 5.)
        stats.update(torch.tensor([2., 4.]))
        self.assertAlmostEqual(float(stats.second_moment), .8*5+.2*10)
        self.assertAlmostEqual(float(stats.variance+stats.mean.square()), float(stats.second_moment))
        model = RND(2, decay=.8)
        errors = torch.tensor([1., 3.])
        with patch.object(model, 'errors', return_value=errors):
            bonus = model.intrinsic(np.zeros((2,2)))
            before = deepcopy(model.normalizer.state_dict())
            frozen = model.intrinsic(np.zeros((2,2)), update_stats=False)
        np.testing.assert_allclose(bonus, np.clip([1/np.sqrt(5+1e-8), 3/np.sqrt(5+1e-8)], 0, 1), rtol=1e-6)
        np.testing.assert_array_equal(bonus, frozen)
        for key, value in before.items():
            self.assertTrue(torch.equal(value, model.normalizer.state_dict()[key]))

    def test_rms_twenty_predictor_updates_keep_nonzero_residual_bonus(self):
        x = public_relative_features(episode('zerg'))
        model = RND(46, hidden_dim=24, seed=15, decay=.8, normalizer_mode='rms')
        optimizer = torch.optim.Adam(model.predictor.parameters(), lr=.005)
        errors, bonuses = [], []
        for _ in range(20):
            errors.append(float(model.loss(x).detach()))
            bonuses.append(float(model.intrinsic(x).mean()))
            for _ in range(3):
                optimizer.zero_grad(set_to_none=True)
                loss = model.loss(x)
                loss.backward()
                optimizer.step()
        self.assertLess(errors[-1], errors[0]*.05)
        self.assertGreater(errors[-1], 0.)
        self.assertTrue(all(value > 0. for value in bonuses))
        METRICS['rnd_twenty_trained_generations'] = dict(error_start=errors[0], error_end=errors[-1],
                                                        bonus_start=bonuses[0], bonus_end=bonuses[-1])

    def test_old_state_migration_and_new_roundtrip(self):
        model = RND(34, seed=71, normalizer_mode='centered', decay=.99)
        x = public_relative_features(episode())
        model.intrinsic(x)
        legacy = deepcopy(model.state_dict())
        del legacy['normalizer.second_moment']
        clone = RND(34, seed=0, normalizer_mode='rms', decay=.8)
        incompatible = clone.load_state_dict(legacy, strict=True)
        self.assertEqual(incompatible.missing_keys, [])
        self.assertEqual(incompatible.unexpected_keys, [])
        self.assertTrue(clone.normalizer.migrated_legacy_state)
        expected = legacy['normalizer.variance']+legacy['normalizer.mean'].square()
        torch.testing.assert_close(clone.normalizer.second_moment, expected)
        self.assertEqual(clone.configuration()['normalizer_mode'], 'rms')
        self.assertEqual(clone.configuration()['decay'], .8)
        restored = RND(34, normalizer_mode='rms', decay=.8)
        restored.load_state_dict(clone.state_dict())
        np.testing.assert_array_equal(restored.intrinsic(x, False), clone.intrinsic(x, False))
        centered = RND(34, normalizer_mode='centered', decay=.99)
        centered.load_state_dict(legacy)
        np.testing.assert_array_equal(centered.intrinsic(x, False), model.intrinsic(x, False))
        self.assertNotIn('normalizer.second_moment', legacy)  # loader must not mutate caller's mapping

    def test_existing_g10_auxiliary_state_migrates_read_only(self):
        path = HERE/'runs/r1_explore/r1_rnd_s101/g10/model.pt'
        if not path.is_file():
            self.fail('G-8 regression fixture missing: '+str(path))
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        state = checkpoint['auxiliary_state']['rnd']
        model = RND(46, normalizer_mode='rms', decay=.8)
        model.load_state_dict(state, strict=True)
        self.assertTrue(torch.isfinite(model.normalizer.second_moment))
        x = public_relative_features(episode('zerg'))
        self.assertTrue(np.isfinite(model.intrinsic(x, False)).all())
        METRICS['g10_rnd_old_state_migrated'] = model.normalizer.migrated_legacy_state
        METRICS['g10_normalizer_updates'] = int(model.normalizer.updates)

    def test_invalid_normalizers_and_malformed_buffers_rejected(self):
        for mode in ('bad', None):
            with self.assertRaises(ValueError):RND(3, normalizer_mode=mode)
        for decay in (-.1, 1., float('nan')):
            with self.assertRaises(ValueError):RND(3, decay=decay)
        state = RND(3).state_dict()
        state['normalizer.second_moment'] = torch.tensor(-1.)
        with self.assertRaises(RuntimeError):RND(3).load_state_dict(state)

    def test_mi_multistep_training_improves_separable_public_trajectories(self):
        episodes = separable_episodes()
        model = TrajectoryDiscriminator(34, 4, hidden_dim=32, seed=7)
        optimizer = torch.optim.Adam(model.parameters(), lr=.01)
        with torch.no_grad():
            _, initial_bonus, initial = model.loss_and_bonus(episodes)
        frozen_bonus = [b.copy() for b in initial_bonus]
        info = train_discriminator(model, optimizer, episodes, steps=100, batch_size=16,
                                   rng=np.random.default_rng(31))
        self.assertEqual(info['mi_updates'], 100)
        self.assertEqual(info['mi_segment_samples'], 1600)
        self.assertGreater(info['mi_accuracy_after'], info['mi_accuracy_before'])
        self.assertGreaterEqual(info['mi_accuracy_after'], .95)
        self.assertLess(info['mi_loss_after'], info['mi_loss_before']*.5)
        for original, frozen in zip(initial_bonus, frozen_bonus):
            np.testing.assert_array_equal(original, frozen)
        METRICS['mi_separable_training'] = info

    def test_mi_minibatches_reproducible_and_do_not_mutate_episode_rewards(self):
        episodes = separable_episodes()
        for ep in episodes:ep['rewards'] = np.arange(len(ep['valid']), dtype=np.float32)
        before = deepcopy(episodes)
        one = TrajectoryDiscriminator(34, 4, seed=9)
        two = TrajectoryDiscriminator(34, 4, seed=9)
        reports = []
        for model in (one, two):
            optimizer = torch.optim.Adam(model.parameters(), lr=.001)
            reports.append(train_discriminator(model, optimizer, episodes, steps=8, batch_size=7,
                                                rng=np.random.default_rng(22)))
        self.assertEqual(reports[0], reports[1])
        self.assertEqual(reports[0]['mi_updates'], 8)
        self.assertLessEqual(reports[0]['mi_segment_samples'], 8*7)
        for key in one.state_dict():torch.testing.assert_close(one.state_dict()[key], two.state_dict()[key], atol=0, rtol=0)
        for a,b in zip(episodes,before):
            for key in a:np.testing.assert_array_equal(a[key], b[key])
        zero = train_discriminator(one, torch.optim.Adam(one.parameters()), episodes, steps=0)
        self.assertEqual(zero['mi_updates'], 0)
        self.assertEqual(zero['mi_loss_before'], zero['mi_loss_after'])

    def test_mi_no_segments_is_noop_and_invalid_budget_rejected(self):
        model = TrajectoryDiscriminator(34, 4)
        optimizer = torch.optim.Adam(model.parameters())
        ep = episode(steps=1)
        before = deepcopy(model.state_dict())
        report = train_discriminator(model, optimizer, [ep])
        self.assertEqual(report['mi_updates'], 0)
        for key in before:torch.testing.assert_close(before[key], model.state_dict()[key], atol=0, rtol=0)
        for kwargs in ({'steps':-1}, {'steps':1.5}, {'batch_size':0}):
            with self.assertRaises(ValueError):train_discriminator(model, optimizer, [ep], **kwargs)


if __name__ == '__main__':
    unittest.main()
