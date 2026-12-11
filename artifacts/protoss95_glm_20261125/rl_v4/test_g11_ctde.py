"""G-11 centralized critic CPU tests; native state never crosses policy ABI."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

from rl_v4.paths import HERE, configure_runtime
configure_runtime()
from rl_v4.model import (ActorCritic, Config, CTDEConfig, CTDECritic,
                         save_checkpoint, load_checkpoint, export_numpy)
from rl_v4.numpy_inference import NumpyLatentPolicy
from rl_v4.data import INPUT_KEYS
from rl_v4.ctde import (ctde_batch, prepare_critic, predict_values, value_metrics,
                        warmup, update, checkpoint_extra, validate_episodes,
                        explained_variance)
from rl_v4.test_model_v4 import batch as public_batch, tensor

METRICS = {}


def episodes(k=0, count=12):
    rng = np.random.default_rng(222)
    result = []
    for i in range(count):
        n = 3 + i % 4
        states = rng.normal(0, .1, (n, 6)).astype(np.float32)
        states[:, 0] += 2. if i % 2 else -2.
        states[:, 1] += -2. if i % 2 else 2.
        outcome = float(i % 2)
        result.append(dict(ctde_state=states, valid=np.ones(n, bool),
                           latent_z=np.full(n, i % k if k else -1, np.int64),
                           ctde_warmup_returns=np.full(n, outcome, np.float32),
                           returns=np.full(n, outcome, np.float32)))
    return result


class CTDETests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(812)
        tmp = tempfile.TemporaryDirectory(prefix='g11_ctde_', dir=HERE/'runs')
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_zero_initialized_independent_value_and_positive_warmup(self):
        eps = episodes()
        critic, optimizer, resumed = prepare_critic({}, eps, num_latents=0,
                                                    hidden_dim=16, lr=.02, seed=1)
        self.assertFalse(resumed)
        np.testing.assert_array_equal(np.concatenate(predict_values(critic, eps)),
                                      np.zeros(sum(len(ep['valid']) for ep in eps)))
        actor = ActorCritic(Config(hidden_dim=16))
        actor_before = deepcopy(actor.state_dict())
        result = warmup(critic, optimizer, eps, epochs=10, batch_size=4)
        self.assertLess(result['after']['ctde_value_mse'], result['before']['ctde_value_mse']*.1)
        self.assertGreater(result['after']['ctde_explained_variance'], .8)
        for name, value in actor.state_dict().items():
            torch.testing.assert_close(value, actor_before[name], atol=0, rtol=0)
            self.assertIsNone(dict(actor.named_parameters())[name].grad)
        METRICS['synthetic_warmup'] = result

    def test_causal_prefix_reset_and_padding_are_exact(self):
        critic = CTDECritic(CTDEConfig(6, 16, 4))
        with torch.no_grad():
            critic.value.weight.fill_(.2)
        state = torch.randn(2, 7, 6)
        valid = torch.ones(2, 7, dtype=torch.bool)
        valid[1, 5:] = False
        reset = torch.zeros_like(valid)
        reset[:, 0] = True
        z = torch.arange(14).reshape(2, 7) % 4
        with torch.no_grad():
            expected = critic(state, valid, reset, z)
            future, future_z = state.clone(), z.clone()
            future[:, 3:] += 100
            future_z[:, 3:] = (future_z[:, 3:] + 1) % 4
            actual = critic(future, valid, reset, future_z)
            for key in ('values', 'hidden_sequence'):
                self.assertTrue(torch.equal(expected[key][:, :3], actual[key][:, :3]), key)
            dirty = state.clone()
            dirty[~valid] = float('nan')
            dirty_z = z.clone()
            dirty_z[~valid] = -999
            padded = critic(dirty, valid, reset, dirty_z)
            for key in expected:
                self.assertTrue(torch.equal(expected[key], padded[key]), key)
            # Explicit reset drops prior carry; unrelated prior sequence cannot leak.
            with_history = critic(state, valid, reset, z, torch.randn(2, 16))
            for key in expected:
                self.assertTrue(torch.equal(expected[key], with_history[key]), key)
        METRICS['ctde_causal_prefix_max_error'] = 0.

    def test_actor_and_numpy_are_invariant_to_global_state_changes(self):
        for race, k in (('protoss', 0), ('zerg', 4)):
            actor = ActorCritic(Config(hidden_dim=16, race=race, num_latents=k)).eval()
            source = public_batch(race)
            source['latent_z'] = np.zeros_like(source['valid'], np.int64) if k else np.full(source['valid'].shape, -1, np.int64)
            source['ctde_state'] = np.zeros((*source['valid'].shape, 6), np.float32)
            changed = deepcopy(source)
            changed['ctde_state'][:] = 999
            # Use the explicit public ABI, same as a deployment policy receives.
            clean = {key: value for key, value in source.items() if key in INPUT_KEYS}
            other = {key: value for key, value in changed.items() if key in INPUT_KEYS}
            self.assertNotIn('ctde_state', clean)
            with torch.no_grad():
                left, right = actor(tensor(clean)), actor(tensor(other))
            for key in left:
                self.assertTrue(torch.equal(left[key], right[key]), key)
            path = self.folder/(race+'.npz')
            export_numpy(actor, path)
            policy = NumpyLatentPolicy.load(path)
            left_np, right_np = policy.forward(clean), policy.forward(other)
            for key in left_np:
                np.testing.assert_array_equal(left_np[key], right_np[key])
            with np.load(path) as exported:
                self.assertFalse(any('ctde' in name for name in exported.files))
            self.assertFalse(any('ctde' in name for name in actor.state_dict()))
        METRICS['actor_ctde_state_change_max_error'] = 0.
        METRICS['numpy_ctde_state_change_max_error'] = 0.

    def test_separate_checkpoint_roundtrip_and_optimizer_continuation(self):
        eps = episodes(k=4)
        critic, optimizer, _ = prepare_critic({}, eps, num_latents=4, hidden_dim=16, lr=.02, seed=5)
        warmup(critic, optimizer, eps, epochs=4)
        actor = ActorCritic(Config(hidden_dim=16, race='zerg', num_latents=4))
        actor_state = deepcopy(actor.state_dict())
        target = self.folder/'with_ctde.pt'
        save_checkpoint(actor, target, **checkpoint_extra(critic, optimizer))
        loaded_actor, saved = load_checkpoint(target)
        restored, restored_optimizer, resumed = prepare_critic(saved, eps, num_latents=4, lr=.02)
        self.assertTrue(resumed)
        self.assertEqual(asdict(critic.config), saved['ctde_critic_config'])
        for key, value in actor_state.items():
            self.assertTrue(torch.equal(value, loaded_actor.state_dict()[key]))
        for left, right in zip(predict_values(critic, eps), predict_values(restored, eps)):
            np.testing.assert_array_equal(left, right)
        batch = ctde_batch(eps[:4], target_key='returns')
        one, two = update(critic, optimizer, batch), update(restored, restored_optimizer, batch)
        self.assertEqual(one, two)
        for key, value in critic.state_dict().items():
            self.assertTrue(torch.equal(value, restored.state_dict()[key]), key)
        with np.load(target.with_suffix('.npz')) as npz:
            self.assertEqual(set(npz.files)-{'metadata'}, set(actor_state))

    def test_value_clipping_and_zero_epoch_warmup(self):
        eps = episodes(count=4)
        critic, optimizer, _ = prepare_critic({}, eps, num_latents=0, hidden_dim=16, lr=.01)
        untouched = deepcopy(critic.state_dict())
        result = warmup(critic, optimizer, eps, epochs=0)
        self.assertEqual(result['before'], result['after'])
        for key, value in untouched.items():
            self.assertTrue(torch.equal(value, critic.state_dict()[key]))
        for ep, old in zip(eps, predict_values(critic, eps)):
            ep['ctde_old_values'] = old
        batch = ctde_batch(eps, target_key='returns', old_value_key='ctde_old_values')
        # Deliberately displace current value away from the frozen reference.
        with torch.no_grad():
            critic.value.bias.fill_(.4)
        out = critic(batch['ctde_state'], batch['valid'], batch['reset'], batch['latent_z'])['values']
        expected = torch.maximum((out-batch['targets']).square(),
                                 (out.clamp(-.1, .1)-batch['targets']).square())[batch['valid']].mean()
        report = update(critic, optimizer, batch, value_clip=.1)
        self.assertAlmostEqual(report['ctde_value_loss'], float(expected.detach()), places=7)
        self.assertIsNone(explained_variance(np.ones(4), np.zeros(4)))

    def test_invalid_shapes_privileged_values_and_checkpoint_schema_rejected(self):
        eps = episodes(k=4)
        for bad in ('missing', 'dtype', 'dim', 'nan', 'latent'):
            altered = deepcopy(eps)
            if bad == 'missing':
                altered[0].pop('ctde_state')
            elif bad == 'dtype':
                altered[0]['ctde_state'] = altered[0]['ctde_state'].astype(np.float64)
            elif bad == 'dim':
                altered[0]['ctde_state'] = altered[0]['ctde_state'][:, :2]
            elif bad == 'nan':
                altered[0]['ctde_state'][0, 0] = np.nan
            else:
                altered[0]['latent_z'][0] = 99
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_episodes(altered, 4)
        with self.assertRaises(ValueError):
            prepare_critic({'ctde_critic_state': {}}, eps, num_latents=4)
        critic, opt, _ = prepare_critic({}, eps, num_latents=4, hidden_dim=16)
        payload = checkpoint_extra(critic, opt)
        with self.assertRaises(ValueError):
            prepare_critic(payload, episodes(k=0), num_latents=0)
        b = ctde_batch(eps)
        for change in ('valid', 'reset', 'latent', 'hidden'):
            valid, reset, latent, hidden = b['valid'], b['reset'], b['latent_z'], None
            if change == 'valid': valid = valid.float()
            elif change == 'reset': reset = reset[:, :-1]
            elif change == 'latent': latent = latent.float()
            else: hidden = torch.full((len(eps), 16), float('nan'))
            with self.subTest(change=change), self.assertRaises(ValueError):
                critic(b['ctde_state'], valid, reset, latent, hidden)


if __name__ == '__main__':
    unittest.main(verbosity=2)
