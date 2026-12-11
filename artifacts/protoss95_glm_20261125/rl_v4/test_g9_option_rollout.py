"""CPU collector acceptance. Native execution is always replaced, never started."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rl_v4.paths import HERE, ROOT, STUDY, configure_runtime
configure_runtime()
from rl_v4.option_rollout import (BEST_Z_EXPERT, build_parser, canonical_hash, collect,
                                  episode_metadata)
from rl_v4.rollout import default_manifest, sha256, source_fingerprint

METRICS = dict(native_games=0, gpu_updates=0, no_torch_cli_cases=0)
NATIVE = ROOT/'SMAC_skills/sc2_skill_adapter/.venv/bin/python'
WEIGHTS = ROOT/'artifacts/tz90_20261129/zerg_rl/runs/bc_s3_h128/model_best.npz'

NO_TORCH = r'''
import sys, runpy
attempts = []
class BlockTorch:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            attempts.append(fullname)
            raise ModuleNotFoundError('native collection must not import torch')
sys.meta_path.insert(0, BlockTorch())
sys.argv = ['rl_v4.option_rollout', *sys.argv[1:]]
runpy.run_module('rl_v4.option_rollout', run_name='__main__')
assert not attempts, attempts
assert not any(x == 'torch' or x.startswith('torch.') for x in sys.modules)
print('TORCH_IMPORT_ATTEMPTS=0')
'''


class G9OptionCollectorTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='g9_option_collect_', dir=HERE/'runs')
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.addCleanup(source_fingerprint.cache_clear)
        from rl_v4.zerg_option_shell import validate_schedule
        self.schedule = validate_schedule(json.loads((HERE/'schedules/p0_legacy_zerg.json').read_text()))
        self.schedule_path = self.folder/'schedule.json'
        self.schedule_path.write_text(json.dumps(self.schedule))

    def config(self, *args):
        return build_parser().parse_args(['--mode', 'option_eval', '--library', 'K0',
                '--schedule', str(self.schedule_path), '--manifest', str(default_manifest('zerg')),
                '--output', str(self.folder/'collection'), *args])

    def snapshot(self):
        return dict(race='zerg', expert_arm=BEST_Z_EXPERT, expert_sha256='e'*64,
                    source_sha256='f'*64, files={str((HERE/'zerg_option_shell.py').relative_to(ROOT)): 'a'*64},
                    stat_signatures={})

    def test_actual_native_interpreter_all_modes_import_no_torch(self):
        for mode, library in (('option_train','K1'), ('option_eval','K1'),
                              ('option_eval','K0'), ('window_bc_collect','K0')):
            output = self.folder/(mode+library)
            args = [str(NATIVE), '-c', NO_TORCH, '--mode', mode, '--library', library,
                    '--schedule', str(self.schedule_path), '--manifest', str(default_manifest('zerg')),
                    '--count', '1', '--output', str(output), '--dry-run']
            if library == 'K1':
                args += ['--weights', str(WEIGHTS)]
            completed = subprocess.run(args, cwd=STUDY, env=os.environ.copy(), text=True,
                                       capture_output=True, timeout=60)
            self.assertEqual(completed.returncode, 0, completed.stdout+completed.stderr)
            self.assertIn('TORCH_IMPORT_ATTEMPTS=0', completed.stdout)
            report = json.loads(completed.stdout.splitlines()[0])
            self.assertEqual(report['native_games'], 0)
            self.assertEqual(report['library'], library)
            self.assertEqual(report['mode'], 'option_window')
            self.assertEqual(report['purpose'], 'evaluation' if mode == 'option_eval' else 'training')
            self.assertFalse(output.exists())
            METRICS['no_torch_cli_cases'] += 1

    def test_large_manifest_reference_and_grouped_sampling_no_full_copy(self):
        sys.path.insert(0, str(ROOT/'SMAC_skills/sc2_skill_adapter'))
        from bridge.config import digest
        manifest = json.loads(default_manifest('zerg').read_text())
        manifest['unused_padding_for_test'] = 'x'*2_000_000
        manifest['sha256'] = digest({k:v for k,v in manifest.items() if k != 'sha256'})
        path = self.folder/'development.json'
        path.write_text(json.dumps(manifest))
        cfg = self.config('--mode','option_train','--library','K1','--weights',str(WEIGHTS),
                          '--manifest',str(path),'--start','1','--count','2','--group-size','2')
        def run(_manifest, position, _folder, _policy, _config, plan, _source):
            return dict(initial_state_sha256=f'initial_{position}', outcome='win', sample_seed=plan['sample_seed'])
        with patch('rl_v4.option_rollout.source_fingerprint', return_value=self.snapshot()) as fingerprint, \
                patch('rl_v4.option_rollout._run_zerg', side_effect=run) as native:
            report = collect(cfg)
        self.assertEqual(native.call_count, 4)
        self.assertEqual(fingerprint.call_count, 1)
        self.assertEqual(report['completed'], 4)
        self.assertEqual(len({x['sample_seed'] for x in report['episodes']}), 4)
        self.assertFalse((cfg.output/'manifest.json').exists())
        ref = json.loads((cfg.output/'manifest_ref.json').read_text())
        self.assertEqual(ref['positions'], [1,2])
        self.assertEqual(ref['file_sha256'], sha256(path))
        self.assertEqual(ref['manifest_sha256'], manifest['sha256'])
        self.assertLess((cfg.output/'manifest_ref.json').stat().st_size, 4096)
        METRICS['manifest_reference_bytes'] = (cfg.output/'manifest_ref.json').stat().st_size
        METRICS['source_manifest_bytes'] = path.stat().st_size

    def test_mode_guards_and_sampling_overwrite_rejection(self):
        cases = [('--mode','option_train','--library','K0'),
                 ('--mode','window_bc_collect','--library','K1','--weights',str(WEIGHTS)),
                 ('--mode','option_train','--library','K1'),
                 ('--group-size','2'), ('--training-seed','-1'),
                 ('--library','K1','--weights',str(WEIGHTS),'--latent-z','99')]
        for case in cases:
            with self.assertRaises(ValueError):
                collect(self.config(*case, '--dry-run'))
        for section, flag in (('post_handover','apply_fm_during_option'),
                              ('termination','allow_policy_handover')):
            schedule = deepcopy(self.schedule)
            schedule['mode'] = 'conditional'
            schedule[section][flag] = True
            self.schedule_path.write_text(json.dumps(schedule))
            with self.assertRaises(ValueError):
                collect(self.config('--mode','option_train','--library','K1',
                                    '--weights',str(WEIGHTS),'--dry-run'))

    def test_frozen_schedule_mutation_stops_collection_before_second_game(self):
        cfg = self.config('--count','2')
        def mutate(_manifest, _position, _folder, _policy, _config, _plan, _source):
            self.schedule_path.write_text(self.schedule_path.read_text()+'\n')
            return dict(initial_state_sha256='first', outcome='win')
        with patch('rl_v4.option_rollout.source_fingerprint', return_value=self.snapshot()), \
                patch('rl_v4.option_rollout._run_zerg', side_effect=mutate) as native:
            with self.assertRaisesRegex(ValueError, 'frozen schedule changed'):
                collect(cfg)
        self.assertEqual(native.call_count, 1)

    def test_group_initial_mismatch_rejected(self):
        cfg = self.config('--mode','option_train','--library','K1','--weights',str(WEIGHTS),'--group-size','2')
        def run(_manifest, _position, _folder, _policy, _config, plan, _source):
            return dict(initial_state_sha256=str(plan['group_member']), outcome='win')
        with patch('rl_v4.option_rollout.source_fingerprint', return_value=self.snapshot()), \
                patch('rl_v4.option_rollout._run_zerg', side_effect=run):
            with self.assertRaisesRegex(ValueError, 'same initial state'):
                collect(cfg)

    def test_sealed_panel_cannot_enter_option_or_window_training(self):
        formal = sorted((ROOT/'artifacts/tz90_20261129/manifests').glob('z_formal*.json'))[0]
        for mode in ('option_train', 'window_bc_collect'):
            args = ['--mode',mode,'--library','K1' if mode == 'option_train' else 'K0',
                    '--manifest',str(formal),'--dry-run']
            if mode == 'option_train':
                args += ['--weights',str(WEIGHTS)]
            with self.assertRaisesRegex(ValueError, 'formal'):
                collect(self.config(*args))

    def test_metadata_complete_and_library_identity_schedule_independent(self):
        cfg = self.config('--dry-run','--training-seed','202')
        with patch('rl_v4.option_rollout.source_fingerprint', return_value=self.snapshot()):
            header = collect(cfg)
        manifest = json.loads(default_manifest('zerg').read_text())
        source = header['manifest']
        event = dict(window_id=0,enter_step=2,exit_step=4,exit_reason='timeout',duration_beats=2,
                     entry_features={'opening_cell':'compact|has_baneling'},
                     entry_public_sha256='b'*64,entry_prefix_sha256='c'*64,
                     handover_attackable_fraction=.6)
        team = SimpleNamespace(policy=None,window_events=[event],opening_cell='compact|has_baneling',
                               records=[dict(actions=np.ones(5,np.int64)) for _ in range(6)])
        plan = header['sampling_plan'][0]
        meta = episode_metadata(team,manifest,0,cfg,plan,'i'*64,'win',
                                dict(ally_hp_ratio=1.,enemy_hp_ratio=0.),source)
        for name in ('schedule_obj','schedule_sha256','library_sha256','model_sha256','expert_sha256',
                     'source_sha256','source_fingerprint','manifest_sha256','scenario_sha256',
                     'initial_state_sha256','sc2_seed','sample_seed','training_seed','opening_cell','window_events'):
            self.assertIn(name, meta)
        self.assertEqual(meta['schedule_sha256'],canonical_hash(meta['schedule_obj']))
        self.assertEqual(meta['training_seed'],202)
        self.assertEqual(meta['window_events'],[event])
        self.assertNotIn('sampled_openings',meta['manifest_source'])
        self.assertEqual(meta['mode'],'option_window')
        updated = deepcopy(self.schedule)
        updated['description'] += ' second description'
        self.schedule_path.write_text(json.dumps(updated))
        with patch('rl_v4.option_rollout.source_fingerprint', return_value=self.snapshot()):
            other = collect(self.config('--dry-run','--weights',str(WEIGHTS)))
        self.assertEqual(header['library_sha256'],other['library_sha256'])
        self.assertNotEqual(header['schedule_sha256'],other['schedule_sha256'])

    def _real_shell_artifact(self, name, library, mode, weights, distances, won=True, position=0):
        """Synthetic states, real collector metadata + shell + serialization."""
        from rl_v4.numpy_inference import NumpyLatentPolicy
        from rl_v4.rollout import save_episode
        from rl_v4.test_g9_shell import public_state
        from rl_v4.zerg_option_shell import OptionTeam
        args = ['--mode',mode,'--library',library,'--output',str(self.folder/name),
                '--training-seed','901','--start',str(position),'--dry-run']
        if library == 'K1':
            args += ['--weights',str(weights),'--latent-z','2']
        cfg = self.config(*args)
        # This fixture certifies its synthetic source scope self-consistently;
        # it makes no claim to have reproduced a native SC2 opening.
        snapshot = self.snapshot()
        snapshot['files'] = {str((HERE/'zerg_option_shell.py').relative_to(ROOT)):
                             sha256(HERE/'zerg_option_shell.py')}
        snapshot['source_sha256'] = hashlib.sha256(json.dumps(snapshot['files'],sort_keys=True).encode()).hexdigest()
        with patch('rl_v4.option_rollout.source_fingerprint', return_value=snapshot):
            header = collect(cfg)
        cfg.output.mkdir()
        cfg._source_manifest.write_text(json.dumps(snapshot,sort_keys=True))
        (cfg.output/'manifest_ref.json').write_text(json.dumps(header['manifest']))
        policy = NumpyLatentPolicy.load(weights) if library == 'K1' else None
        team = OptionTeam(policy=policy,library=library,schedule=cfg._schedule,
                          sample_seed=header['sampling_plan'][0]['sample_seed'],
                          greedy=mode!='option_train',latent_z=2)
        for step,distance in enumerate(distances):
            team.act({'state':public_state(step,distance=distance)})
        terminal = team.finish({'state':public_state(len(distances),distance=distances[-1])},won)
        manifest = json.loads(default_manifest('zerg').read_text())
        meta = episode_metadata(team,manifest,position,cfg,header['sampling_plan'][0],
                                canonical_hash(['synthetic_initial',position]),'win' if won else 'loss',
                                dict(ally_hp_ratio=.8 if won else .1,enemy_hp_ratio=.1 if won else .8),
                                header['manifest'])
        meta['synthetic_fixture'] = True
        save_episode(cfg.output/'episode.npz',team,meta,terminal)
        (cfg.output/'result.json').write_text(json.dumps(meta,sort_keys=True))
        return cfg.output,team,meta

    def test_real_shell_metadata_save_load_per_agent_replay_zero_one_many_windows(self):
        import torch
        from rl_v4.model import ActorCritic,Config,save_checkpoint
        from rl_v4.data import shard_files
        from rl_v4.ppo_train import load_rollout,replay_check
        torch.set_num_threads(1);torch.manual_seed(901)
        model = ActorCritic(Config(race='zerg',hidden_dim=16,num_latents=4,use_base_history=True)).eval()
        checkpoint = self.folder/'recurrent.pt'
        save_checkpoint(model,checkpoint,{'method':'G9_synthetic_fixture'})
        weights = checkpoint.with_suffix('.npz')
        episodes=[]
        sequences=((15.,)*9,(15.,15.,2.5,2.5,15.,15.,15.,15.,15.),
                   (15.,15.,2.5,2.5,15.,15.,2.5,2.5,15.))
        for i,distances in enumerate(sequences):
            folder,team,meta=self._real_shell_artifact('train'+str(i),'K1','option_train',weights,
                                                     distances,won=i!=1,position=i)
            self.assertEqual(len(team.window_events),i)
            item=shard_files([folder/'episode.npz'],'zerg')[0]
            ep,_=load_rollout(item,meta['model_sha256'],1.,.95,num_latents=4)
            np.testing.assert_array_equal(ep['control_mask'],ep['window_mask'])
            episodes.append(ep)
        result=replay_check(model,episodes,batch_size=3,tolerance=1e-6,ratio_mode='per_agent')
        self.assertLess(max(result.values()),1e-6)
        METRICS['shell_save_ppo_replay']=result
        METRICS['shell_window_counts']=[int(ep['option_window_id'].max()+1) for ep in episodes]

    def test_real_shell_evaluations_load_and_capability_card(self):
        import torch
        from rl_v4.model import ActorCritic,Config,save_checkpoint
        from rl_v4.option_analysis import load_evaluations
        from rl_v4.capability_card import build_capability_card
        torch.set_num_threads(1);torch.manual_seed(902)
        model=ActorCritic(Config(race='zerg',hidden_dim=16,num_latents=4)).eval()
        checkpoint=self.folder/'eval.pt';save_checkpoint(model,checkpoint,{'method':'G9_synthetic_fixture'})
        arms={}
        for library in ('K0','K1'):
            folders=[]
            for i in range(2):
                folder,_,_=self._real_shell_artifact(library+str(i),library,'option_eval',
                    checkpoint.with_suffix('.npz'),(15.,15.,2.5,2.5,15.,15.,15.),
                    won=library=='K0' or i==1,position=i)
                folders.append(folder)
            arms[library]=load_evaluations(folders)
        card=build_capability_card(arms['K0'],arms['K1'],bootstrap_samples=100)
        self.assertEqual(card['overall']['n'],2)
        self.assertEqual(card['overall']['net'],-1)
        self.assertEqual(len(card['counterexamples']),1)
        self.assertTrue(card['unknown_regions'])
        METRICS['real_metadata_card_paired_games']=2


if __name__ == '__main__':
    unittest.main()
