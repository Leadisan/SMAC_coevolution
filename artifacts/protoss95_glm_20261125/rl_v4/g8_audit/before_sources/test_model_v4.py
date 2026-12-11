"""CPU-only model ABI, causal recurrence and portable inference acceptance."""
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rl_v4.paths import HERE, ROOT, STUDY, configure_runtime
configure_runtime()

import numpy as np
import torch
from rl_v4.model import ActorCritic, Config, load_checkpoint, save_checkpoint, export_numpy
from rl_v4.numpy_inference import NumpyLatentPolicy
from rl_v3.model import ActorCritic as BaseModel, Config as BaseConfig
from rl_v3.numpy_inference import NumpyPolicy as BaseNumpy
from rl_v3.data import read_inputs
from rl_v3.test_model import _batch, _permute

METRICS = {}


def batch(race='protoss'):
    b = _batch()
    if race == 'zerg':
        rng = np.random.default_rng(73)
        b['self_geometry'] = rng.normal(0, .2, (*b['alive'].shape, 16)).astype(np.float32)
        b['enemy_edges'] = rng.normal(0, .2, (*b['alive'].shape, 5, 11)).astype(np.float32)
    return b


def tensor(b):
    return {k: torch.as_tensor(v) for k, v in b.items()}


def maximum(a, b):
    return max(float(np.max(np.abs(a[k] - b[k]))) for k in a)


class ModelV4Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(19)
        self.temp = tempfile.TemporaryDirectory(dir=HERE / 'runs', prefix='model_test_')
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def _parity(self, model, b, name):
        with torch.no_grad():
            original = {k: v.numpy() for k, v in model(tensor(b)).items()}
        path = self.folder / (name + '.npz')
        export_numpy(model, path)
        policy = NumpyLatentPolicy.load(path)
        errors = [maximum(original, policy.forward(b))]
        hidden = critic = None
        for t in range(b['valid'].shape[1]):
            step = policy.step({k: v[:, t] for k, v in b.items()}, hidden, critic)
            hidden, critic = step['final_hidden'], step['final_critic_hidden']
            for key in ('logits', 'values', 'termination_logits'):
                errors.append(float(np.max(np.abs(step[key] - original[key][:, t]))))
            mask = b['valid'][:, t]
            if mask.any():
                errors.append(float(np.max(np.abs(step['hidden'][mask] - original['hidden'][mask, t]))))
        errors.extend([float(np.max(np.abs(hidden - original['final_hidden']))),
                       float(np.max(np.abs(critic - original['final_critic_hidden'])))])
        METRICS[name + '_torch_numpy_max'] = max(errors)
        self.assertLess(max(errors), 1e-6)
        return original, policy

    def test_k0_legacy_pt_npz_exact_both_races(self):
        for race in ('protoss', 'zerg'):
            original = BaseModel(BaseConfig(hidden_dim=16, race=race)).eval()
            path = self.folder / (race + '.pt')
            torch.save(dict(config=asdict(original.config), state_dict=original.state_dict()), path)
            new, _ = load_checkpoint(path)
            b = batch(race)
            with torch.no_grad():
                oldout, newout = original(tensor(b)), new(tensor(b))
            self.assertEqual(set(original.state_dict()), set(new.state_dict()))
            for key in oldout:
                self.assertTrue(torch.equal(oldout[key], newout[key]), key)
            export_numpy(new, path.with_suffix('.npz'))
            oldnp = BaseNumpy.load(path.with_suffix('.npz')).forward(b)
            newnp = NumpyLatentPolicy.load(path.with_suffix('.npz')).forward(b)
            for key in oldnp:
                np.testing.assert_array_equal(oldnp[key], newnp[key])
            from_np, _ = load_checkpoint(path.with_suffix('.npz'))
            with torch.no_grad():
                restored = from_np(tensor(b))
            for key in oldout:
                self.assertTrue(torch.equal(oldout[key], restored[key]))
            METRICS[race + '_k0_legacy_torch_max'] = 0.
            METRICS[race + '_k0_legacy_numpy_max'] = 0.

    def test_k4_protoss_numpy_sequence_padding_death(self):
        b = batch('protoss')
        b['latent_z'] = np.arange(b['valid'].size).reshape(b['valid'].shape) % 4
        b['latent_z'][~b['valid']] = -1
        self._parity(ActorCritic(Config(hidden_dim=32, num_latents=4)).eval(), b, 'protoss_k4')

    def test_k4_zerg_numpy_sequence_padding_death(self):
        b = batch('zerg')
        b['latent_z'] = np.arange(b['valid'].size).reshape(b['valid'].shape) % 4
        b['latent_z'][~b['valid']] = -1
        self._parity(ActorCritic(Config(hidden_dim=32, race='zerg', num_latents=4)).eval(), b, 'zerg_k4')

    def test_future_input_and_latent_cannot_change_prefix(self):
        for race in ('protoss', 'zerg'):
            b = batch(race)
            b['latent_z'] = np.zeros_like(b['valid'], np.int64)
            model = ActorCritic(Config(hidden_dim=16, race=race, num_latents=4))
            original, _ = self._parity(model, b, race + '_causal')
            changed = {k: v.copy() for k, v in b.items()}
            for k in ('allies', 'enemies', 'summary', 'global', 'self_geometry', 'ally_edges', 'enemy_edges'):
                changed[k][:, 3:] *= -7
            changed['latent_z'][:, 3:] = 3
            with torch.no_grad():
                out = model(tensor(changed))
            for key in ('logits', 'values', 'hidden', 'critic_hidden', 'termination_logits'):
                np.testing.assert_array_equal(out[key][:, :3].numpy(), original[key][:, :3])
        METRICS['causal_prefix_max'] = 0.

    def test_masked_dead_tokens_and_permutation(self):
        for race in ('protoss', 'zerg'):
            b = batch(race)
            b['latent_z'] = np.ones_like(b['valid'], np.int64)
            model = ActorCritic(Config(hidden_dim=16, race=race, num_latents=4))
            live = b['alive'] & b['valid'][..., None]
            seen = b['enemy_mask'] & b['valid'][..., None]
            dirty = {k: v.copy() for k, v in b.items()}
            for key in ('allies', 'summary', 'self_geometry'):
                dirty[key][~live] = np.nan
            dirty['enemies'][~seen] = np.nan
            dirty['ally_edges'][~(live[..., :, None] & live[..., None, :])] = np.nan
            dirty['enemy_edges'][~(live[..., :, None] & seen[..., None, :])] = np.nan
            dirty['roles'][~live] = 900
            with torch.no_grad():
                original, masked = model(tensor(b)), model(tensor(dirty))
            for key in original:
                self.assertTrue(torch.equal(original[key], masked[key]), key)
            ap, ep = np.array([3, 1, 0, 4, 2]), np.array([4, 0, 3, 2, 1])
            perm = _permute({k: v for k, v in b.items() if k != 'latent_z'}, ap, ep)
            perm['latent_z'] = b['latent_z']
            with torch.no_grad():
                reordered = model(tensor(perm))
            expected = original['logits'][:, :, ap]
            expected = torch.cat((expected[..., :6], expected[..., 6:][..., ep]), -1)
            torch.testing.assert_close(expected, reordered['logits'], atol=1e-12, rtol=0)
            torch.testing.assert_close(original['values'], reordered['values'], atol=1e-12, rtol=0)

    def test_orthogonal_hotstart_seed_trunk_and_logit_symmetry_break(self):
        for race in ('protoss', 'zerg'):
            base = ActorCritic(Config(hidden_dim=16, race=race))
            path = self.folder / (race + '.pt')
            save_checkpoint(base, path)
            a, _ = load_checkpoint(path, num_latents=4, seed=1337)
            b, _ = load_checkpoint(path, num_latents=4, seed=1337)
            c, _ = load_checkpoint(path, num_latents=4, seed=1338)
            for name, value in base.state_dict().items():
                self.assertTrue(torch.equal(value, a.state_dict()[name]), name)
            for name in a.state_dict():
                self.assertTrue(torch.equal(a.state_dict()[name], b.state_dict()[name]))
            self.assertFalse(torch.equal(a.actor_latent.weight, c.actor_latent.weight))
            for layer in (a.actor_latent, a.critic_latent):
                gram = layer.weight @ layer.weight.T
                torch.testing.assert_close(gram, torch.eye(4) * .05 ** 2, atol=1e-9, rtol=1e-5)
            outputs = []
            inp = batch(race)
            with torch.no_grad():
                baseout = base(tensor(inp))['logits']
                for z in range(4):
                    inp['latent_z'] = np.full(inp['valid'].shape, z, np.int64)
                    outputs.append(a(tensor(inp))['logits'])
            differences = [float((outputs[i] - outputs[j]).abs().max())
                           for i in range(4) for j in range(i + 1, 4)]
            self.assertGreater(min(differences), 0.)
            # A small input perturbation is a measured property, not a guarantee
            # of preserving win rate or creating distinct greedy actions.
            drift = max(float((o - baseout).abs().max()) for o in outputs)
            self.assertLess(drift, .05)
            METRICS[race + '_initial_min_logit_disagreement'] = min(differences)
            METRICS[race + '_initial_max_logit_drift'] = drift

    def test_independent_critic_gradients_and_latent_update(self):
        model = ActorCritic(Config(hidden_dim=16, num_latents=4))
        b = batch()
        b['latent_z'] = np.ones_like(b['valid'], np.int64)
        before = model.critic_latent.weight.detach().clone()
        model(tensor(b))['values'].square().sum().backward()
        for name, parameter in model.named_parameters():
            self.assertEqual(parameter.grad is not None, name.startswith(('critic_', 'value.')), name)
        torch.optim.SGD(model.parameters(), lr=.01).step()
        self.assertFalse(torch.equal(before, model.critic_latent.weight))
        model.zero_grad(set_to_none=True)
        logits = model(tensor(b))['logits']
        logits[..., 1].sum().backward()
        self.assertIsNotNone(model.actor_latent.weight.grad)
        self.assertIsNone(model.critic_latent.weight.grad)

    def test_checkpoint_roundtrip_preserves_config_and_npz(self):
        model = ActorCritic(Config(hidden_dim=16, race='zerg', num_latents=4, latent_init_seed=37))
        path = self.folder / 'snapshot.pt'
        exported = save_checkpoint(model, path, {'method': 'Latent-PPO'}, epoch=3)
        loaded, payload = load_checkpoint(path)
        self.assertEqual(loaded.config, model.config)
        self.assertEqual(payload['epoch'], 3)
        np_loaded, _ = load_checkpoint(exported)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, loaded.state_dict()[key]))
            self.assertTrue(torch.equal(value, np_loaded.state_dict()[key]))
        with self.assertRaises(FileExistsError):
            save_checkpoint(model, path)

    def test_invalid_latent_inputs_and_metadata_rejected(self):
        model = ActorCritic(Config(hidden_dim=16, num_latents=4))
        b = batch()
        with self.assertRaises(ValueError):
            model(tensor(b))
        b['latent_z'] = np.full(b['valid'].shape, 4, np.int64)
        with self.assertRaises(ValueError):
            model(tensor(b))
        path = self.folder / 'bad.npz'
        export_numpy(model, path)
        policy = NumpyLatentPolicy.load(path)
        with self.assertRaises(ValueError):
            policy.forward(b)
        with np.load(path, allow_pickle=False) as d:
            stored = {k: d[k] for k in d.files}
        meta = json.loads(stored['metadata'].item())
        meta['feature_schema']['allies'].reverse()
        stored['metadata'] = np.asarray(json.dumps(meta))
        np.savez(path, **stored)
        with self.assertRaises(ValueError):
            NumpyLatentPolicy.load(path)

    def test_numpy_import_has_zero_torch_dependency(self):
        code = ('import sys; sys.path.insert(0, ' + repr(str(STUDY)) + '); '
                'from rl_v4.numpy_inference import NumpyLatentPolicy; '
                'assert not any(k == "torch" or k.startswith("torch.") for k in sys.modules); '
                'print("NumPy import: torch absent")')
        result = subprocess.run([sys.executable, '-c', code], check=True, capture_output=True, text=True)
        self.assertIn('torch absent', result.stdout)

    def test_actual_h128_checkpoints_and_public_episodes(self):
        fixtures = [
            ('protoss', STUDY / 'rl_v3/runs/bc_s3_dagger1/model.pt',
             STUDY / 'rl_v3/runs/eval_bc_g8k_nat/p4/pair0001/g/episode.npz'),
            ('zerg', ROOT / 'artifacts/tz90_20261129/zerg_rl/runs/bc_s3_h128/model.pt',
             ROOT / 'artifacts/tz90_20261129/zerg_rl/runs/demo_4k/w01/00200_0/episode.npz'),
        ]
        for race, checkpoint, shard in fixtures:
            self.assertTrue(checkpoint.is_file(), str(checkpoint))
            with np.load(shard, allow_pickle=False) as d:
                b = {k: v[None] for k, v in read_inputs(d).items()}
            original = torch.load(checkpoint, map_location='cpu', weights_only=True)
            old = BaseModel(BaseConfig(**original['config']))
            old.load_state_dict(original['state_dict'])
            k0, _ = load_checkpoint(checkpoint)
            with torch.no_grad():
                oldout, newout = old(tensor(b)), k0(tensor(b))
            for key in oldout:
                self.assertTrue(torch.equal(oldout[key], newout[key]))
            oldnp = BaseNumpy.load(checkpoint.with_suffix('.npz')).forward(b)
            k0np = NumpyLatentPolicy.load(checkpoint.with_suffix('.npz')).forward(b)
            for key in oldnp:
                np.testing.assert_array_equal(oldnp[key], k0np[key])
            # Report inherited FP32 cross-backend drift; K0 must preserve old
            # execution exactly, so this is not falsely called a new regression.
            METRICS[race + '_inherited_k0_cross_backend_max'] = maximum(
                {k: v.numpy() for k, v in oldout.items()}, oldnp)
            k4, _ = load_checkpoint(checkpoint, num_latents=4, seed=1)
            b['latent_z'] = np.arange(b['valid'].size).reshape(b['valid'].shape) % 4
            self._parity(k4, b, race + '_trained_h128_k4')
        print('MODEL_V4_METRICS ' + json.dumps(METRICS, sort_keys=True), flush=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
