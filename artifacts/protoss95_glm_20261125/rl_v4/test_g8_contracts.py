"""G-8 CPU integration: replay gates, per-latent hooks, geometry ABI and CLI."""
from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from rl_v4.paths import HERE, configure_runtime
configure_runtime()
from rl_v4.model import ActorCritic, Config, save_checkpoint, load_checkpoint
from rl_v4.data import shard_files
from rl_v4.ppo_train import (main, parser, load_rollout, replay_check, resolve_replay_tolerance,
                             apply_auxiliary_rewards, latent_embed_norms)
from rl_v4.public_geometry import feature_index, public_relative_features
from rl_v4.reward_sandbox import RewardSandbox, public_reward_steps
from rl_v4.test_exploration_v4 import episode
from rl_v4.test_learning_v4 import synthetic_episode

METRICS = {}


class G8ContractsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(51)
        torch.set_num_threads(1)
        temporary = tempfile.TemporaryDirectory(dir=HERE/'runs', prefix='g8_contract_')
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)

    def source(self, K=4, race='protoss'):
        model = ActorCritic(Config(hidden_dim=16, num_latents=K, race=race))
        path = self.folder/f'{race}_k{K}.pt'
        save_checkpoint(model, path, {'method':'synthetic_fixture'})
        shard, meta = synthetic_episode(model, path, self.folder, sample_seed=5100+K)
        ep, meta = load_rollout(shard_files([shard], race)[0], meta['model_sha256'], 1., .95, num_latents=K)
        return model, path, shard, ep, meta

    def test_replay_tolerance_legacy_explicit_and_latent_nonrelaxable(self):
        plain, _, _, ep, _ = self.source(0)
        self.assertEqual(resolve_replay_tolerance(plain), 2e-5)
        altered = deepcopy(ep)
        altered['old_log_prob'][0] += 8e-6
        result = replay_check(plain, [altered])
        self.assertGreater(result['max_joint_logp_error'], 1e-6)
        with self.assertRaises(ValueError):
            replay_check(plain, [altered], tolerance=1e-6)
        latent, _, _, ep, _ = self.source(4)
        self.assertEqual(resolve_replay_tolerance(latent), 1e-6)
        for invalid in (2e-5, float('nan'), 0., -1.):
            with self.assertRaises(ValueError):
                replay_check(latent, [ep], tolerance=invalid)
        ep['old_values'][0] += 3e-6
        with self.assertRaises(ValueError):
            replay_check(latent, [ep])

    def test_latent_hook_slots_cap_and_unshaped_rewards(self):
        _, _, _, ep, meta = self.source()
        ep['latent_z'] = np.array([0,0,1,1,3,3], np.int64)
        original = ep['rewards'].copy()
        hook = RewardSandbox("def reward(ctx):\n if ctx['latent_z'] == 3:\n  return 0.0\n if ctx['latent_z'] == 0:\n  return .1\n return -.1", cap=.25)
        metrics, _ = apply_auxiliary_rewards([ep], [meta], sandbox=hook)
        self.assertLessEqual(float(np.abs(ep['hook_reward']).sum()), .25)
        np.testing.assert_array_equal(ep['hook_reward'][-2:], [0.,0.])
        np.testing.assert_array_equal(ep['rewards'], original)
        self.assertAlmostEqual(metrics['reward_hook_abs_sum_by_z']['0'], .2)
        self.assertAlmostEqual(metrics['reward_hook_abs_sum_by_z']['1'], .05)
        self.assertEqual(metrics['reward_hook_abs_sum_by_z']['3'], 0.)
        self.assertEqual(metrics['unshaped_win_rate'],1.)
        ep.pop('latent_z')
        self.assertTrue(all(x['latent_z']==-1 for x in public_reward_steps(ep)))

    def test_latent_hook_rejects_noninteger_and_hidden_access(self):
        ep = episode()
        ep['latent_z'] = np.zeros(6, np.float32)
        with self.assertRaises(ValueError): public_reward_steps(ep)
        for source in ("def reward(ctx): return ctx['latent_z'].__class__", "def reward(ctx): return ctx['enemy_hidden_hp']"):
            with self.assertRaises(ValueError): RewardSandbox(source)
        ep['latent_z'] = np.zeros(6, np.int64)
        ctx = public_reward_steps(ep)[0]
        ctx['latent_z'] = True
        with self.assertRaises(ValueError): RewardSandbox('def reward(ctx): return 0.0')(ctx)

    def test_all_feature_indices_match_actual_pooling_both_races(self):
        for race, dimension in (('protoss',34),('zerg',46)):
            ep = episode(race)
            expected = public_relative_features(ep)[0]
            specs = feature_index(race)
            self.assertEqual([x['index'] for x in specs], list(range(dimension)))
            for spec in specs:
                x = ep[spec['source']][0,...,spec['column']]
                if spec['source'] == 'self_geometry':
                    mask = ep['alive'][0]
                elif spec['source'] == 'ally_edges':
                    mask = ep['alive'][0,:,None]&ep['alive'][0,None,:]&~np.eye(5,dtype=bool)
                else:
                    mask = ep['alive'][0,:,None]&ep['enemy_mask'][0,None,:]
                values = x[mask].astype(np.float64)
                result = values.mean() if spec['statistic']=='mean' else values.std(ddof=0)
                self.assertAlmostEqual(float(expected[spec['index']]), float(result), places=6)
            self.assertEqual([s['column'] for s in specs if s['source']=='enemy_edges' and s['statistic']=='mean'],
                             [0,1,2,3,4,6,7]+([8,9,10] if race=='zerg' else []))

    def test_cli_aux_lrs_multistep_metrics_and_resume(self):
        _, path, shard, _, _ = self.source(race='zerg')
        out = self.folder/'next.pt'
        arguments = ['--race','zerg','--checkpoint',str(path),'--shards',str(shard),'--output',str(out),
                     '--epochs','2','--batch-size','1','--lr','.0001','--rnd-coef','.02',
                     '--rnd-lr','.0002','--rnd-decay','.7','--rnd-normalizer-mode','rms',
                     '--mi-coef','.01','--mi-lr','.003','--mi-steps','3','--device','cpu']
        with redirect_stdout(io.StringIO()): report = main(arguments)
        self.assertEqual(report['mi']['total_updates'],6)
        self.assertEqual(report['replay']['tolerance'],1e-6)
        self.assertEqual(report['rnd']['decay'],.7)
        for row in report['history']:
            for key in ('mi_loss_before','mi_loss_after','mi_accuracy_before','mi_accuracy_after',
                        'mi_bonus_mean_before','mi_bonus_mean_after','latent_embed_norms'):
                self.assertIn(key,row)
            self.assertEqual(row['mi_bonus_mean'], report['history'][0]['mi_bonus_mean'])
        restored, saved = load_checkpoint(out)
        self.assertEqual(saved['auxiliary_state']['rnd_optimizer']['param_groups'][0]['lr'],.0002)
        self.assertEqual(saved['auxiliary_state']['mi_optimizer']['param_groups'][0]['lr'],.003)
        self.assertEqual(len(report['latent_embed_norms']['actor']),4)
        self.assertEqual(len(report['latent_embed_norms']['critic']),4)
        shard2, _ = synthetic_episode(restored, out, self.folder, sample_seed=5900)
        out2 = self.folder/'next_again.pt'
        with redirect_stdout(io.StringIO()):
            resumed = main(['--race','zerg','--checkpoint',str(out),'--shards',str(shard2),
                '--output',str(out2),'--epochs','1','--batch-size','1','--rnd-coef','.02','--rnd-lr','.0003',
                '--rnd-normalizer-mode','centered','--rnd-decay','.99','--mi-coef','.01','--mi-lr','.002','--mi-steps','2'])
        _, saved2 = load_checkpoint(out2)
        self.assertEqual(saved2['auxiliary_state']['rnd_optimizer']['param_groups'][0]['lr'],.0003)
        self.assertEqual(saved2['auxiliary_state']['mi_optimizer']['param_groups'][0]['lr'],.002)
        self.assertEqual(resumed['rnd']['normalizer_mode'],'centered')
        self.assertEqual(resumed['rnd']['previous_config']['normalizer_mode'],'rms')
        self.assertEqual(resumed['mi']['total_updates'],2)
        METRICS['integration'] = dict(mi_updates_first=6, mi_updates_resumed=2, replay=report['replay'])

    def test_default_cli_values_and_disabled_auxiliary_state(self):
        cfg = parser().parse_args(['--init-checkpoint','ignored.pt','--output',str(self.folder/'output.pt')])
        self.assertEqual(cfg.rnd_decay,.8)
        self.assertEqual(cfg.rnd_normalizer_mode,'rms')
        self.assertIsNone(cfg.rnd_lr)
        self.assertEqual(cfg.mi_lr,.001)
        self.assertEqual(cfg.mi_steps,8)
        self.assertIsNone(cfg.replay_tol)
        model, path, shard, _, _ = self.source(0)
        out = self.folder/'base_next.pt'
        with redirect_stdout(io.StringIO()):
            report = main(['--checkpoint',str(path),'--shards',str(shard),'--output',str(out),'--epochs','1','--batch-size','1'])
        _, saved = load_checkpoint(out)
        self.assertEqual(saved['auxiliary_state'],{})
        self.assertEqual(report['replay']['tolerance'],2e-5)
        self.assertEqual(latent_embed_norms(model),dict(actor=[],critic=[]))

    def test_invalid_cli_learning_parameters_rejected(self):
        for values in (['--mi-steps','0'],['--mi-lr','nan'],['--rnd-lr','0'],['--rnd-decay','1'],['--replay-tol','inf']):
            with self.subTest(values=values), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    main(['--init-checkpoint','unused.pt','--output',str(self.folder/'out.pt'),*values])


if __name__ == '__main__': unittest.main()
