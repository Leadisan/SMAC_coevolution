"""G-8 CPU-only collector regressions; native calls are mocked, never launched."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch

from rl_v4.paths import HERE, ROOT, STUDY
from rl_v4.model import ActorCritic, Config, export_numpy
from rl_v4 import admission
from rl_v4.data import content_hash
from rl_v4.rollout import (build_parser, collect, default_manifest, source_fingerprint,
                           assert_frozen_sources, _metadata)

METRICS = {'no_torch_cli_cases': 0, 'native_games': 0, 'gpu_updates': 0}

NO_TORCH_RUNNER = r'''
import sys, runpy
attempts = []
class NoTorch:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            attempts.append(fullname)
            raise ModuleNotFoundError('torch is deliberately unavailable')
sys.meta_path.insert(0, NoTorch())
sys.argv = ['rl_v4.rollout', *sys.argv[1:]]
runpy.run_module('rl_v4.rollout', run_name='__main__')
assert not attempts, attempts
assert not any(k == 'torch' or k.startswith('torch.') for k in sys.modules)
print('TORCH_IMPORT_ATTEMPTS=0')
'''


class G8CollectorTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(310)
        temp = tempfile.TemporaryDirectory(prefix='g8_collect_', dir=HERE/'runs')
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.addCleanup(source_fingerprint.cache_clear)

    def weights(self, race):
        path = self.folder/(race+'.npz')
        export_numpy(ActorCritic(Config(hidden_dim=16, race=race, num_latents=4)), path)
        return path

    def test_native_interpreter_dry_runs_without_torch_both_races_and_purposes(self):
        native = ROOT/'SMAC_skills/sc2_skill_adapter/.venv/bin/python'
        self.assertTrue(native.is_file(), 'native interpreter is part of this checkout')
        for race in ('protoss', 'zerg'):
            weights = self.weights(race)
            for purpose in ('training', 'evaluation'):
                args = [str(native), '-c', NO_TORCH_RUNNER, '--race', race,
                        '--weights', str(weights), '--manifest', str(default_manifest(race)),
                        '--start', '0', '--count', '1', '--group-size', '4',
                        '--latent-policy', 'round_robin', '--purpose', purpose,
                        '--output', str(self.folder/(race+'_'+purpose)), '--dry-run']
                result = subprocess.run(args, cwd=STUDY, env=os.environ.copy(),
                                        capture_output=True, text=True, timeout=45)
                self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
                self.assertIn('TORCH_IMPORT_ATTEMPTS=0', result.stdout)
                report = json.loads(result.stdout.splitlines()[0])
                self.assertEqual(report['native_games'], 0)
                self.assertEqual(report['requested_games'], 4)
                self.assertFalse((self.folder/(race+'_'+purpose)).exists())
                METRICS['no_torch_cli_cases'] += 1

    def test_data_index_import_is_torch_free(self):
        code = NO_TORCH_RUNNER.split("sys.argv =")[0] + '''
from rl_v4 import data
from rl_v4.paths import HERE
assert len(data.content_hash(HERE/'data.py')) == 64
assert data.discover_shards([]) == []
assert not attempts, attempts
assert 'torch' not in sys.modules
'''
        result = subprocess.run([sys.executable, '-c', code], cwd=STUDY,
                                env=os.environ.copy(), capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_native_bridge_imports_need_no_torch_without_constructing_environment(self):
        native = ROOT/'SMAC_skills/sc2_skill_adapter/.venv/bin/python'
        code = NO_TORCH_RUNNER.split("sys.argv =")[0] + '''
from rl_v4.paths import ROOT, HERE
from rl_v3.rollout import native_runtime
native_runtime(HERE/'runs')
from bridge.config import public_brief
from bridge.environment import ReplayableEnv, audit_unit_balance
from bridge.policy import build_request
from bridge.feedback import action_feedback
from bridge.runner import initial_state_digest, outcome
from bridge.skill_runtime import load_manager, manager_configuration
from artifacts.tz90_20261129.policies import make_policy
from zerg_rl.rollout import expert_fingerprint
assert not attempts, attempts
assert 'torch' not in sys.modules
'''
        result = subprocess.run([str(native), '-c', code], cwd=STUDY,
                                env=os.environ.copy(), capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_slice_writes_reference_not_full_manifest_and_hashes_sources_once(self):
        sys.path.insert(0, str(ROOT/'SMAC_skills/sc2_skill_adapter'))
        from bridge.config import digest
        manifest = json.loads(default_manifest('zerg').read_text())
        manifest['padding_for_regression_only'] = 'x' * 2_000_000
        manifest['sha256'] = digest({k:v for k,v in manifest.items() if k != 'sha256'})
        source = self.folder/'large_training_manifest.json'
        source.write_text(json.dumps(manifest))
        weights = self.weights('zerg')
        destination = self.folder/'collected'
        cfg = build_parser().parse_args(['--race','zerg','--manifest',str(source),
                '--start','2','--count','2','--group-size','4','--latent-policy','round_robin',
                '--weights',str(weights),'--output',str(destination)])
        snapshot = dict(race='zerg', expert_arm=cfg.expert, expert_sha256='e'*64,
                        source_sha256='f'*64, files={}, stat_signatures={})
        def fake_native(_manifest, position, _folder, _policy, _model_hash, _config, plan, _source):
            return dict(initial_state_sha256=f'initial_{position}',outcome='win',
                        sample_seed=plan['sample_seed'])
        with patch('rl_v4.rollout.source_fingerprint', return_value=snapshot) as fingerprint, \
                patch('rl_v4.rollout._run_zerg', side_effect=fake_native) as run:
            report = collect(cfg)
        self.assertEqual(run.call_count, 8)
        self.assertEqual(fingerprint.call_count, 1)
        self.assertEqual(report['completed'], 8)
        self.assertFalse((destination/'manifest.json').exists())
        reference = json.loads((destination/'manifest_ref.json').read_text())
        self.assertEqual(reference['manifest_path'], str(source))
        self.assertEqual(reference['file_sha256'], content_hash(source))
        self.assertEqual(reference['manifest_sha256'], manifest['sha256'])
        self.assertEqual(reference['positions'], [2,3])
        self.assertEqual([x['index'] for x in reference['sampled_openings']], [2,3])
        self.assertLess((destination/'manifest_ref.json').stat().st_size, 4096)
        self.assertGreater(source.stat().st_size, 2_000_000)
        team = SimpleNamespace(policy=SimpleNamespace(num_latents=4), race='zerg', mode='full_team',
                               combat_start_step=0, records=[dict(actions=np.zeros(5, np.int64))],
                               decision_entry=None)
        plan = dict(sample_seed=1, group_id=0, group_member=0, initial_latent_z=0)
        one_game = _metadata(team, manifest, 2, 'm'*64, cfg, plan, 'initial_2',
                             'win', {'ally_hp_ratio':1.,'enemy_hp_ratio':0.}, reference)
        self.assertNotIn('sampled_openings', one_game['manifest_source'])
        self.assertEqual(one_game['manifest_source']['reference_path'], str(destination/'manifest_ref.json'))
        METRICS['manifest_reference_bytes'] = (destination/'manifest_ref.json').stat().st_size
        METRICS['source_manifest_bytes'] = source.stat().st_size

    def test_cached_source_fingerprint_and_mutation_detection(self):
        import zerg_rl.rollout as legacy
        source = self.folder/'mock_expert_source.py'
        source.write_text('version = 1\n')
        entries = {str(source.relative_to(ROOT)): content_hash(source)}
        source_fingerprint.cache_clear()
        with patch.object(legacy, 'expert_fingerprint', return_value=('a'*64, entries)) as backend:
            one = source_fingerprint('zerg', 'synthetic_expert')
            two = source_fingerprint('zerg', 'synthetic_expert')
            self.assertIs(one, two)
            self.assertEqual(backend.call_count, 1)
        assert_frozen_sources(one)
        source.write_text('version = 2\n')
        with self.assertRaisesRegex(ValueError, 'source artifact changed'):
            assert_frozen_sources(one)

    def test_sealed_identity_guard_is_torch_free_equivalent_and_includes_sh2(self):
        from rl_v3.data import _formal_openings as old_openings
        old_seeds, old_scenarios = old_openings()
        new_seeds, new_scenarios = admission._formal_openings()
        self.assertTrue(set(old_seeds) <= set(new_seeds))
        self.assertTrue(set(old_scenarios) <= set(new_scenarios))
        renamed = self.folder/'renamed_training.json'
        for seed, scenario in ((next(iter(old_seeds)), 'new'), (999999999, next(iter(old_scenarios)))):
            with self.assertRaisesRegex(ValueError, 'formal'):
                admission.assert_development_source(renamed, 'development', seed, scenario)
        with self.assertRaisesRegex(ValueError, 'formal'):
            admission.assert_development_source(renamed, 'sh2', 999999999, 'new')


if __name__ == '__main__':
    unittest.main(verbosity=2)
