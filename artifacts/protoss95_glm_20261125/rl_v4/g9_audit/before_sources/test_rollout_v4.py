"""CPU-only synthetic public episodes; zero SC2 processes and GPU updates."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from rl_v4.paths import HERE, ROOT, STUDY, TEMP_ROOT
from rl_v4.model import ActorCritic, Config, export_numpy
from rl_v4.numpy_inference import NumpyLatentPolicy
from rl_v4.data import content_hash, read_inputs, shard_files, tensor_batch
from rl_v4.rollout import (LatentScheduler, LearningTeam, sampling_plan, save_episode,
                           manifest_slice, build_parser, collect)
from rl_v3.g6_fixtures import state
from rl_v3.fm_runtime import legal_mask
from rl_v3.baseline import G_ARM_SHA256

METRICS = {'max_rollout_replay_error': 0., 'native_games': 0, 'gpu_updates': 0}


class SyntheticBaseline:
    def __init__(self, race='protoss'):
        self.race, self.calls, self.telemetry = race, 0, {}

    def act(self, payload, base=None):
        public = payload['state'] if self.race == 'protoss' else payload
        self.telemetry['phase'] = 'muster' if self.calls < 2 else 'combat'
        self.calls += 1
        return legal_mask(public).argmax(-1).tolist()


def fixture_episode(folder, policy, digest, seed=2100000017, race='protoss', opening=2100000017,
                    group_member=0, latent_policy='round_robin', latent_window=2):
    team = LearningTeam(policy, race, seed, False, latent_policy, latent_window, group_member,
                        baseline=SyntheticBaseline(race))
    for t in range(6):
        team.act({'state': state(race, step=t)})
    terminal = team.finish({'state': state(race, step=6)}, bool(seed % 2))
    metadata = dict(race=race, purpose='training', mode=team.mode, model_sha256=digest,
                    g_arm_sha256=G_ARM_SHA256, expert_sha256='e' * 64,
                    scenario_sha256='fixture_scenario_' + str(opening),
                    initial_state_sha256='fixture_initial_' + str(opening), sc2_seed=opening,
                    sample_seed=seed, group_id=0, group_member=group_member,
                    outcome='win' if seed % 2 else 'loss', sampling='categorical_temperature_1',
                    num_latents=policy.num_latents, latent_policy=latent_policy,
                    latent_window=latent_window, combat_start_step=team.combat_start_step,
                    terminal_hp=dict(ally_hp_ratio=.7, enemy_hp_ratio=.2))
    metadata.update(team.decision_entry or {})
    destination = folder / f'episode_{race}_{seed}.npz'
    save_episode(destination, team, metadata, terminal)
    return destination, team, metadata


class RolloutV4Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(701)
        (HERE / 'runs').mkdir(exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix='collector_', dir=HERE / 'runs')
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)

    def policy(self, race='protoss', k=4):
        model = ActorCritic(Config(hidden_dim=16, race=race, num_latents=k)).eval()
        path = self.folder / f'{race}_k{k}.npz'
        export_numpy(model, path)
        return model, NumpyLatentPolicy.load(path), content_hash(path), path

    def test_round_robin_group_assignment_and_stable_slice_seeds(self):
        episodes = [dict(index=i, sc2_seed=2100000100 + i, sha256=str(i)) for i in range(4)]
        together = sampling_plan(episodes, [0, 1, 2, 3], 4, 71, 4, 'round_robin')
        sliced = sampling_plan(episodes, [2], 4, 71, 4, 'round_robin')
        self.assertEqual(sliced, together[8:12])
        self.assertEqual([x['initial_latent_z'] for x in sliced], list(range(4)))
        self.assertEqual(len({x['sample_seed'] for x in sliced}), 4)
        self.assertEqual(len({x['sc2_seed'] for x in sliced}), 1)
        self.assertEqual(len({x['scenario_sha256'] for x in sliced}), 1)
        single = sampling_plan(episodes, [0, 1, 2, 3], 1, 71, 4, 'round_robin')
        self.assertEqual([x['initial_latent_z'] for x in single], list(range(4)))

    def test_latent_window_counts_combat_only_and_fixed_is_constant(self):
        scheduler = LatentScheduler(4, 'round_robin', 71, 2, window=2)
        values = [scheduler.before_decision(active) for active in [False] * 3 + [True] * 6]
        self.assertEqual(values, [2, 2, 2, 2, 2, 3, 3, 0, 0])
        fixed = LatentScheduler(4, 'fixed:1', window=1)
        self.assertEqual([fixed.before_decision(True) for _ in range(6)], [1] * 6)
        plain = LatentScheduler(0, 'uniform')
        self.assertEqual(plain.before_decision(True), -1)
        with self.assertRaises(ValueError):
            LatentScheduler(4, 'fixed:4')
        with self.assertRaises(ValueError):
            LatentScheduler(4, 'uniform', window=-1)

    def test_both_races_complete_shards_legal_masks_history_and_replay(self):
        from rl_v4.ppo_train import load_rollout, replay_check
        for race in ('protoss', 'zerg'):
            model, policy, digest, _ = self.policy(race)
            path, team, _ = fixture_episode(self.folder, policy, digest, race=race)
            item = shard_files([path], race=race)[0]
            episode, meta = load_rollout(item, digest, 1., .95, num_latents=4)
            error = replay_check(model, [episode], batch_size=1, tolerance=1e-6)
            maximum = max(error.values())
            METRICS['max_rollout_replay_error'] = max(METRICS['max_rollout_replay_error'], maximum)
            self.assertLess(maximum, 1e-6)
            self.assertTrue(episode['terminated'][-1])
            self.assertEqual(episode['rewards'].sum(), 1.)
            with np.load(path, allow_pickle=False) as data:
                np.testing.assert_array_equal(data['effective_legal'], data['legal'])
                self.assertTrue(np.take_along_axis(data['legal'], data['actions'][..., None], -1).all())
                self.assertEqual(data['old_log_prob'].dtype, np.float64)
                probabilities = data['behavior_probabilities']
                np.testing.assert_allclose(probabilities.sum(-1), 1., rtol=0, atol=1e-12)
                self.assertFalse(probabilities[~data['legal']].any())
                np.testing.assert_array_equal(data['prev_exec_action'][1:], data['actions'][:-1])
            if race == 'protoss':
                self.assertFalse(episode['control_mask'][:2].any())
                for row in team.records[:2]:
                    np.testing.assert_array_equal(row['actions'], row['base_action'])
                self.assertTrue(episode['control_mask'][2:, :2].all())
                self.assertEqual(meta['combat_start_step'], 2)
                self.assertEqual(episode['latent_z'].tolist(), [0, 0, 0, 0, 1, 1])
            else:
                np.testing.assert_array_equal(episode['control_mask'], episode['alive'])
                self.assertEqual(episode['latent_z'].tolist(), [0, 0, 1, 1, 2, 2])

    def test_group_members_replay_and_not_forced_to_identical_trajectories(self):
        from rl_v4.ppo_train import load_rollout, replay_check
        model, policy, digest, _ = self.policy('protoss')
        episodes, actions, entries = [], [], []
        for z in range(4):
            path, team, metadata = fixture_episode(self.folder, policy, digest, seed=2100000020 + z,
                                             group_member=z, latent_window=0)
            episode, _ = load_rollout(shard_files([path])[0], digest, 1., .95, num_latents=4)
            episodes.append(episode)
            self.assertEqual(set(episode['latent_z']), {z})
            actions.append(np.stack([r['actions'] for r in team.records]).tobytes())
            entries.append(metadata)
        self.assertGreater(len(set(actions)), 1)
        self.assertEqual(len({x['entry_public_sha256'] for x in entries}), 1)
        self.assertEqual(len({x['entry_prefix_sha256'] for x in entries}), 1)
        self.assertEqual({x['entry_step'] for x in entries}, {2})
        self.assertTrue(all(x['feature_provenance'] == 'decision_entry_public' for x in entries))
        errors = replay_check(model, episodes, batch_size=4, tolerance=1e-6)
        METRICS['max_rollout_replay_error'] = max(METRICS['max_rollout_replay_error'], *errors.values())

    def test_legacy_k0_input_defaults_and_variable_length_padding(self):
        _, policy, digest, _ = self.policy('zerg', k=0)
        path, _, _ = fixture_episode(self.folder, policy, digest, race='zerg')
        with np.load(path, allow_pickle=False) as data:
            old = {k: data[k] for k in data.files if k != 'latent_z'}
        episode = read_inputs(old, race='zerg')
        self.assertTrue((episode['latent_z'] == -1).all())
        malformed = dict(old, latent_z=np.full(episode['valid'].shape, .5))
        with self.assertRaises(ValueError):
            read_inputs(malformed, race='zerg')
        short = {k: value[:3].copy() for k, value in episode.items()}
        batch = tensor_batch([episode, short])
        self.assertEqual(tuple(batch['latent_z'].shape), (2, 6))
        self.assertFalse(batch['valid'][1, 3:].any())
        self.assertEqual(batch['self_geometry'].shape[-1], 16)

    def test_formal_panels_rejected_even_when_renamed(self):
        for race, path in (
                ('protoss', STUDY / 'trials/manifests/test1.json'),
                ('zerg', ROOT / 'artifacts/tz90_20261129/manifests/z_formal_1.json')):
            if not path.exists() and race == 'protoss':
                candidates = sorted((STUDY / 'trials/manifests').glob('final*.json'))
                self.assertTrue(candidates)
                path = candidates[0]
            copied = self.folder / (race + '_renamed.json')
            copied.write_bytes(path.read_bytes())
            with self.assertRaisesRegex(ValueError, 'formal'):
                manifest_slice(copied, race, 0, 1, 'training')
            manifest, positions, _ = manifest_slice(copied, race, 0, 1, 'evaluation')
            self.assertEqual(positions, [0])
            self.assertTrue(manifest['episodes'])

    def test_manifest_checks_and_dry_run_cannot_enter_native_runner(self):
        for race in ('protoss', 'zerg'):
            _, _, _, path = self.policy(race)
            cfg = build_parser().parse_args(['--race', race, '--weights', str(path),
                    '--output', str(self.folder / ('dry_' + race)), '--group-size', '4',
                    '--latent-policy', 'round_robin', '--dry-run'])
            with (patch('rl_v4.rollout._run_protoss', side_effect=AssertionError('native run forbidden')),
                  patch('rl_v4.rollout._run_zerg', side_effect=AssertionError('native run forbidden'))):
                result = collect(cfg)
            self.assertEqual(result['native_games'], 0)
            self.assertEqual(result['requested_games'], 4)
            self.assertFalse(cfg.output.exists())
            self.assertEqual([p['initial_latent_z'] for p in result['sampling_plan']], [0, 1, 2, 3])
            with self.assertRaises(ValueError):
                manifest_slice(cfg.manifest or (STUDY / 'trials/manifests/dev1.json'), race, -1, 1)

    def test_evaluate_all_latents_is_unshaped_and_dry(self):
        from rl_v4.evaluate import main
        _, _, _, path = self.policy('zerg')
        with redirect_stdout(io.StringIO()):
            result = main(['--race', 'zerg', '--weights', str(path), '--output', str(self.folder / 'evaluation'),
                           '--all-latents', '--dry-run'])
        self.assertEqual(result['native_games'], 0)
        self.assertEqual(len(result['candidates']), 4)
        self.assertEqual([c['latent_policy'] for c in result['candidates']], ['fixed:' + str(z) for z in range(4)])
        self.assertFalse((self.folder / 'evaluation').exists())
        self.assertEqual(Path(tempfile.gettempdir()), TEMP_ROOT)


if __name__ == '__main__':
    unittest.main(verbosity=2)
