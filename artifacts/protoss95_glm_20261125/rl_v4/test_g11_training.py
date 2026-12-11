"""G-11 synthetic full-episode learner integration; no native engine/GPU."""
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
from rl_v4.model import Config, ActorCritic, save_checkpoint, load_checkpoint
from rl_v4.data import shard_files, tensor_batch, read_inputs, read_training_signals
from rl_v4.ppo_train import main, load_rollout, replay_check, apply_auxiliary_rewards
from rl_v4.test_learning_v4 import synthetic_episode
from rl_v4.test_g9_learning import option_fixture

METRICS = {}


def read_shard(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def write_shard(path, arrays, meta):
    arrays['metadata_json'] = np.asarray(json.dumps(meta))
    np.savez_compressed(path, **arrays)


def add_training_signals(path, dim=6, with_state=True, with_native=True):
    arrays = read_shard(path)
    meta = json.loads(str(arrays['metadata_json'].item()))
    n = len(arrays['valid'])
    if with_state:
        states = np.zeros((n, dim), np.float32)
        states[:, 0] = 1. if meta['outcome'] == 'win' else -1.
        states[:, 1] = -states[:, 0]
        states[:, 2] = np.arange(n) / n
        arrays['ctde_state'] = states
    if with_native:
        arrays['native_rewards'] = np.asarray([2., -1., 0., 4., 3., 200.], np.float32)[:n]
    meta.update(has_ctde_state=with_state, ctde_state_dim=dim if with_state else 0,
                has_native_rewards=with_native,
                native_reward_sum=float(arrays['native_rewards'].astype(np.float64).sum()) if with_native else 0.)
    write_shard(path, arrays, meta)
    return path


def fixture(model, checkpoint, directory, number=0, mode='full_team', windows=None,
            with_state=True, with_native=True):
    if mode == 'option_window':
        path, _ = option_fixture(model, checkpoint, directory, number,
                                 ((1, 4),) if windows is None else windows)
    else:
        path, _ = synthetic_episode(model, checkpoint, directory,
                                    sample_seed=76000+number, won=number % 2 == 0)
    arrays = read_shard(path)
    meta = json.loads(str(arrays['metadata_json'].item()))
    if mode == 'combat_after_muster':
        n = len(arrays['valid'])
        started = np.arange(n) >= 2
        arrays['combat_started'] = started
        arrays['g_phase'] = np.where(started, 'combat', 'muster')
        arrays['control_mask'] = arrays['alive'] & started[:, None]
        inactive = ~arrays['control_mask']
        arrays['base_action'][inactive] = arrays['actions'][inactive]
        arrays['behavior_probabilities'][inactive] = np.eye(11)[arrays['actions'][inactive]]
        chosen = np.take_along_axis(arrays['behavior_probabilities'], arrays['actions'][..., None], -1).squeeze(-1)
        arrays['old_log_prob'] = np.log(np.where(arrays['control_mask'], chosen, 1.)).sum(-1)
        meta.update(mode=mode, combat_start_step=2)
    write_shard(path, arrays, meta)
    return add_training_signals(path, with_state=with_state, with_native=with_native)


class G11TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(112)
        temp = tempfile.TemporaryDirectory(prefix='g11_training_', dir=HERE/'runs')
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def build(self, race='zerg', mode='full_team', windows=None,
              with_state=True, with_native=True, tag='start'):
        folder = self.folder/tag
        folder.mkdir()
        model = ActorCritic(Config(race=race, hidden_dim=16, num_latents=4, latent_init_seed=91))
        checkpoint = folder/'model.pt'
        save_checkpoint(model, checkpoint, {'method':'fixture'})
        shards = [fixture(model, checkpoint, folder, i, mode, windows,
                           with_state, with_native) for i in (0, 1)]
        return model, checkpoint, shards

    def loaded(self, model, checkpoint, shards):
        _, saved = load_checkpoint(checkpoint)
        data = [load_rollout(item, saved['numpy_sha256'], 1., .95, num_latents=model.config.num_latents)
                for item in shard_files(shards, model.config.race)]
        return [x[0] for x in data], [x[1] for x in data]

    def run_ppo(self, checkpoint, shards, race='zerg', output='next.pt', extra=()):
        args = ['--race', race, '--checkpoint', str(checkpoint), '--ratio-mode', 'per_agent',
                '--epochs', '2', '--batch-size', '2', '--device', 'cpu', '--seed', '31',
                '--output', str(self.folder/output)]
        for shard in shards:
            args += ['--shards', str(shard)]
        args += list(extra)
        with redirect_stdout(io.StringIO()):
            return main(args)

    def test_five_deployments_per_agent_replay_and_ctde_update(self):
        modes = [('protoss', 'full_team'), ('protoss', 'combat_after_muster'),
                 ('zerg', 'full_team'), ('zerg', 'combat_after_muster'), ('zerg', 'option_window')]
        measurements = {}
        for race, mode in modes:
            with self.subTest(race=race, mode=mode):
                name = race+'_'+mode
                model, checkpoint, shards = self.build(race, mode, tag=name)
                episodes, _ = self.loaded(model, checkpoint, shards)
                errors = replay_check(model, episodes, ratio_mode='per_agent')
                self.assertLess(max(errors.values()), 1e-6)
                report = self.run_ppo(checkpoint, shards, race, output=name+'.pt',
                    extra=['--critic-mode', 'ctde_state', '--ctde-hidden', '16', '--ctde-lr', '.01',
                           '--ctde-warmup-epochs', '1', '--native-reward-coef', '.5', '--value-clip', '.2'])
                self.assertEqual(report['ratio_mode'], 'per_agent')
                self.assertEqual(report['critic_mode'], 'ctde_state')
                self.assertFalse(report['ctde']['resumed'])
                self.assertEqual(report['unshaped_win_rate'], .5)
                self.assertEqual(report['ctde']['warmup']['epochs'], 1)
                self.assertGreater(report['native_reward_abs_sum'], 0.)
                self.assertTrue(all(row['value_loss'] == 0. for row in report['history']))
                for row in report['history']:
                    self.assertTrue(np.isfinite(row['policy_loss']))
                    self.assertTrue(np.isfinite(row['ctde_value_metrics']['ctde_value_mse']))
                updated, saved = load_checkpoint(self.folder/(name+'.pt'))
                self.assertIn('ctde_critic_optimizer', saved)
                self.assertTrue(any(not torch.equal(v, updated.state_dict()[key])
                                    for key, v in model.state_dict().items()))
                # A privileged critic must not accidentally train the public critic.
                for key, value in model.state_dict().items():
                    if key.startswith(('critic_', 'value.')):
                        self.assertTrue(torch.equal(value, updated.state_dict()[key]), key)
                measurements[name] = errors
        METRICS['five_deployment_replay_errors'] = measurements

    def test_ctde_resume_skips_warmup_and_restores_separate_optimizer(self):
        model, checkpoint, shards = self.build()
        first = self.run_ppo(checkpoint, shards, extra=[
            '--critic-mode', 'ctde_state', '--ctde-hidden', '16', '--ctde-warmup-epochs', '2'])
        self.assertEqual(first['ctde']['warmup']['epochs'], 2)
        updated, saved = load_checkpoint(self.folder/'next.pt')
        next_folder = self.folder/'next_generation'
        next_folder.mkdir()
        fresh = [fixture(updated, self.folder/'next.pt', next_folder, i+3) for i in (0, 1)]
        second = self.run_ppo(self.folder/'next.pt', fresh, output='generation2.pt', extra=[
            '--critic-mode', 'ctde_state', '--ctde-warmup-epochs', '100'])
        self.assertTrue(second['ctde']['resumed'])
        self.assertEqual(second['ctde']['warmup']['epochs'], 0)
        _, continued = load_checkpoint(self.folder/'generation2.pt')
        old_steps = [float(s['step']) for s in saved['ctde_critic_optimizer']['state'].values()]
        new_steps = [float(s['step']) for s in continued['ctde_critic_optimizer']['state'].values()]
        self.assertTrue(old_steps)
        self.assertTrue(all(new > old for new, old in zip(new_steps, old_steps)))

    def test_zero_option_windows_update_only_ctde_and_no_public_weights(self):
        model, checkpoint, shards = self.build(mode='option_window', windows=())
        report = self.run_ppo(checkpoint, shards, extra=[
            '--critic-mode', 'ctde_state', '--ctde-hidden', '16', '--ctde-warmup-epochs', '0'])
        self.assertEqual(report['controlled_unit_decisions'], 0)
        self.assertEqual(report['active_windows'], 0)
        self.assertTrue(all(row['policy_loss'] == row['value_loss'] == 0 for row in report['history']))
        updated, saved = load_checkpoint(self.folder/'next.pt')
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, updated.state_dict()[key]), key)
        self.assertGreater(float(saved['ctde_critic_state']['value.weight'].abs().sum()), 0.)

    def test_zero_coef_obs_explicit_flags_preserve_default_weights_bitwise(self):
        _, checkpoint, shards = self.build()
        default = self.run_ppo(checkpoint, shards, output='default.pt')
        explicit = self.run_ppo(checkpoint, shards, output='explicit.pt',
                                extra=['--critic-mode', 'obs', '--native-reward-coef', '0'])
        a, first = load_checkpoint(self.folder/'default.pt')
        b, second = load_checkpoint(self.folder/'explicit.pt')
        for key, value in a.state_dict().items():
            self.assertTrue(torch.equal(value, b.state_dict()[key]), key)
        self.assertEqual(default['history'], explicit['history'])
        self.assertNotIn('ctde_critic_state', first)
        self.assertNotIn('ctde_critic_state', second)
        self.assertEqual(default['native_reward_abs_sum'], 0.)
        METRICS['zero_coef_obs_parameter_max_error'] = 0.

    def test_privileged_data_cannot_reach_actor_batch_or_public_projection(self):
        model, checkpoint, shards = self.build()
        episodes, metadata = self.loaded(model, checkpoint, shards)
        before = tensor_batch(episodes)
        changed = deepcopy(episodes)
        for ep in changed:
            ep['ctde_state'] *= -999
            ep['global_state'] = ep['ctde_state'].copy()
        after = tensor_batch(changed)
        self.assertFalse(any(k.startswith('ctde_') or k == 'global_state' for k in before))
        self.assertFalse(any(k.startswith('ctde_') or k == 'global_state' for k in after))
        with torch.no_grad():
            a, b = model(before), model(after)
        for key in a:
            self.assertTrue(torch.equal(a[key], b[key]), key)
        from rl_v4.reward_sandbox import public_unit_relational_steps
        self.assertEqual(public_unit_relational_steps(episodes[0]), public_unit_relational_steps(changed[0]))
        rewards = [ep['environment_rewards'].copy() for ep in episodes]
        metrics, _ = apply_auxiliary_rewards(episodes, metadata, native_reward_coef=.5)
        for ep, real in zip(episodes, rewards):
            np.testing.assert_array_equal(ep['environment_rewards'], real)
            np.testing.assert_array_equal(ep['rewards'], real)
            self.assertEqual(ep['training_rewards'][-1], real[-1])
        self.assertEqual(metrics['unshaped_win_rate'], .5)

    def test_training_rejects_missing_signal_and_mixed_dimensions(self):
        for which in ('ctde', 'native', 'dimension'):
            model, checkpoint, shards = self.build(tag=which, with_state=which != 'ctde',
                                                    with_native=which != 'native')
            extra = ['--critic-mode', 'ctde_state'] if which != 'native' else ['--native-reward-coef', '.5']
            if which == 'dimension':
                add_training_signals(shards[1], dim=7)
            with self.subTest(which=which), self.assertRaises(ValueError):
                self.run_ppo(checkpoint, shards, output=which+'_bad.pt', extra=extra)

    def test_training_signal_loader_rejects_bad_metadata_and_nonfinite_arrays(self):
        _, _, paths = self.build()
        original = read_shard(paths[0])
        meta = json.loads(str(original['metadata_json'].item()))
        for which in ('state_nan', 'reward_nan', 'wrong_dim', 'wrong_sum', 'evaluation'):
            data, info = deepcopy(original), deepcopy(meta)
            if which == 'state_nan': data['ctde_state'][0, 0] = np.nan
            elif which == 'reward_nan': data['native_rewards'][0] = np.inf
            elif which == 'wrong_dim': info['ctde_state_dim'] += 1
            elif which == 'wrong_sum': info['native_reward_sum'] += 100
            else: info['purpose'] = 'evaluation'
            with self.subTest(which=which), self.assertRaises(ValueError):
                read_training_signals(data, info, len(data['valid']))
        self.assertNotIn('ctde_state', read_inputs(original, 'zerg'))


if __name__ == '__main__':
    unittest.main(verbosity=2)
