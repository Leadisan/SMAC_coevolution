"""Mandatory acceptance suite. Default includes exactly TWO native SC2 games.

Run with the PyTorch interpreter. SC2 runs in its archived NumPy-only venv.
--unit-only is an explicit development shortcut, never a native acceptance pass.
"""
import argparse
from copy import deepcopy
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rl_v3.paths import configure_runtime, output_path
configure_runtime()

import numpy as np
import torch

from rl_v3.baseline import ROOT, HERE, verify_g
from rl_v3.model import ActorCritic, Config, export_numpy
from rl_v3.rollout import LearningTeam, PairOption, sampling_seeds
from rl_v3.test_features import trace_row, payload_from

ARTIFACTS = None
UNIT_ONLY = False


class DummyG:
    def __init__(self):
        self.snapshot = {}
        self.telemetry = {}

    def act(self, payload, base_actions):
        return list(base_actions)


class FixedPolicy:
    def __init__(self, stop=-100.):
        self.stop = stop

    def step(self, batch, hidden=None):
        logits = np.where(batch['legal'], 0., -1e9).astype(np.float32)
        h = np.zeros((1, 5, 4), np.float32)
        return dict(logits=logits, values=np.zeros(1, np.float32),
                    hidden=h, final_hidden=h, termination_logits=np.array([self.stop], np.float32))


class RuntimeTests(unittest.TestCase):
    def test_outputs_and_temporary_files_stay_on_study_disk(self):
        from rl_v3.paths import DATA_ROOT, TEMP_ROOT
        self.assertEqual(Path(tempfile.gettempdir()).resolve(), TEMP_ROOT)
        for key in ('TMPDIR', 'TMP', 'TEMP', 'XDG_CACHE_HOME', 'TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR'):
            self.assertTrue(Path(os.environ[key]).resolve().is_relative_to(DATA_ROOT))
        with self.assertRaises(ValueError):
            output_path('/tmp/rl_v3_forbidden_output')
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as temp:
            link = Path(temp) / 'escape'
            link.symlink_to('/tmp', target_is_directory=True)
            with self.assertRaises(ValueError):
                output_path(link / 'forbidden')

    def test_torch_numpy_causality_identity_masks_and_independent_critic(self):
        from rl_v3.test_model import run
        evidence = run()
        (ARTIFACTS / 'model_consistency.json').write_text(json.dumps(evidence, indent=2))
        print('MODEL ' + json.dumps(evidence, sort_keys=True), flush=True)

    def test_pair_ownership_duration_early_handover_and_abort(self):
        with patch('rl_v3.rollout.FrozenG', DummyG), patch('rl_v3.rollout.assert_clean_g'):
            option = PairOption(units=(0, 1), start_step=0, max_steps=3, min_steps=2)
            team = LearningTeam(FixedPolicy(), 'pair_option', 31, option=option)
            for t in range(5):
                base = [9, 1, 0, 0, 0]
                commands = team.act(payload_from(trace_row(t+1)), base)
                record = team.records[-1]
                np.testing.assert_array_equal(np.flatnonzero(record['control_mask']), [0, 1] if t < 3 else [])
                np.testing.assert_array_equal(commands[2:], base[2:])
                if t >= 3:
                    self.assertEqual(commands, base)
            self.assertEqual(option.reason, 'max_steps')
            # The three untouched units are alive and have nontrivial commands.
            five = trace_row(1)
            for i in (2, 3, 4):
                five['allies']['u%d' % i] = [74, [7.+i, 8.], 80., 80., 0.]
                five['masks'][i] = five['masks'][0].copy()
            other_orders = [9, 1, 4, 9, 2]
            pair = LearningTeam(FixedPolicy(), 'pair_option', 63,
                                option=PairOption(units=(0, 1), start_step=0))
            command = pair.act(payload_from(five), other_orders)
            self.assertEqual(command[2:], other_orders[2:])
            early = LearningTeam(FixedPolicy(stop=100.), 'pair_option', 31,
                                 option=PairOption(start_step=0, min_steps=2, max_steps=6))
            for t in range(4):
                commands = early.act(payload_from(trace_row(t+1)), [9, 1, 0, 0, 0])
                if t == 2:
                    self.assertTrue(early.records[-1]['termination_mask'])
                    self.assertEqual(early.records[-1]['termination_action'], 1)
                    self.assertFalse(early.records[-1]['control_mask'].any())
                    self.assertEqual(commands, [9, 1, 0, 0, 0])
            self.assertEqual(early.option.reason, 'learned_handover')
            target = PairOption(start_step=0, target='e3')
            state = payload_from(trace_row(1))['state']
            self.assertEqual(target.update(0, state).tolist(), [1, 2, 0, 0, 0])
            state['visible_enemies'] = {}
            self.assertFalse(target.update(1, state).any())
            self.assertEqual(target.reason, 'target_not_visible')
            roles = PairOption(start_step=0)
            state = payload_from(trace_row(1))['state']
            roles.update(0, state)
            state['allies']['u0']['alive'] = False
            self.assertFalse(roles.update(1, state).any())
            self.assertEqual(roles.reason, 'role_dead')

    def test_group_seeds_different_stochastic_trajectories_same_initial_state(self):
        # A deterministic small transition fixture: different action RNG streams
        # must produce different executed trajectories, without consuming SC2.
        seeds = sampling_seeds(917, 2)
        self.assertNotEqual(*seeds)
        self.assertEqual(seeds, sampling_seeds(917, 2))
        def execute(seed):
            with patch('rl_v3.rollout.FrozenG', DummyG), patch('rl_v3.rollout.assert_clean_g'):
                team = LearningTeam(FixedPolicy(), 'full_team', sample_seed=seed)
                x, y = 7., 8.
                states, actions = [], []
                for t in range(12):
                    row = trace_row(t+1)
                    row['allies']['u0'][1] = [x, y]
                    states.append([x, y])
                    action = team.act(payload_from(row), [9, 1, 0, 0, 0])
                    actions.append(action)
                    dx, dy = {2: (0, .25), 3: (0, -.25), 4: (.25, 0), 5: (-.25, 0)}.get(action[0], (0, 0))
                    x, y = x+dx, y+dy
                return np.asarray(states), np.asarray(actions)
        a, b = execute(seeds[0]), execute(seeds[1])
        np.testing.assert_array_equal(a[0][0], b[0][0])
        self.assertFalse(np.array_equal(a[1], b[1]))
        self.assertFalse(np.array_equal(a[0], b[0]))
        replay = execute(seeds[0])
        np.testing.assert_array_equal(a[0], replay[0])
        np.testing.assert_array_equal(a[1], replay[1])

    def test_numpy_process_never_imports_torch(self):
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as temporary:
            bundle = Path(temporary) / 'weights.npz'
            export_numpy(ActorCritic(Config(hidden_dim=16)), bundle)
            script = ('import sys; from rl_v3.numpy_inference import NumpyPolicy; '
                      'NumpyPolicy.load(sys.argv[1]); assert "torch" not in sys.modules; print("numpy-only PASS")')
            result = subprocess.run([str(ROOT / 'SMAC_skills/sc2_skill_adapter/.venv/bin/python'), '-c', script, str(bundle)],
                                    cwd=HERE.parent, text=True, capture_output=True,
                                    env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('numpy-only PASS', result.stdout)

    def test_frozen_sources_unchanged(self):
        result = verify_g()
        self.assertEqual(result['source_count'], 128)


class NativeSmokeTests(unittest.TestCase):
    def test_two_native_games_G_command_identity_and_global_reset(self):
        bundle = ARTIFACTS / 'smoke_weights.npz'
        torch.manual_seed(31)
        export_numpy(ActorCritic(Config(hidden_dim=32)), bundle)
        output = ARTIFACTS / 'native'
        log = ARTIFACTS / 'native_smoke.log'
        command = [str(ROOT / 'SMAC_skills/sc2_skill_adapter/.venv/bin/python'),
                   str(HERE / 'rollout.py'), '--smoke', '--output', str(output), '--weights', str(bundle)]
        with log.open('w') as stream:
            process = subprocess.Popen(command, cwd=HERE.parent, stdout=stream, stderr=subprocess.STDOUT,
                                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'), start_new_session=True)
            try:
                status = process.wait(timeout=300)
            except BaseException:
                # SIGTERM is converted to KeyboardInterrupt in the worker, whose
                # finally block closes the SC2 controller before the process exits.
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, 9)
                    process.wait()
                raise
        self.assertEqual(status, 0, log.read_text(errors='replace')[-7000:])
        report = json.loads((output / 'smoke_report.json').read_text())
        self.assertEqual(report['games'], 2)
        self.assertEqual(report['command_agreement'], 1.)
        self.assertTrue(report['cross_game_actions_equal'])
        self.assertTrue(report['global_poison_reset'])
        self.assertTrue(report['native_process_closed'])
        print('SC2 smoke: games=2 commands=%s agreement=100%% globals_reset=PASS' % report['per_game_commands'], flush=True)


def main():
    global ARTIFACTS, UNIT_ONLY
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unit-only', action='store_true')
    parser.add_argument('--output', type=Path, help='New directory for test evidence')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(3)
    UNIT_ONLY = args.unit_only
    if args.output:
        args.output = output_path(args.output)
        args.output.mkdir(parents=True, exist_ok=False)
        ARTIFACTS = args.output.resolve()
    else:
        parent = HERE / 'test_artifacts'
        parent.mkdir(exist_ok=True)
        ARTIFACTS = Path(tempfile.mkdtemp(prefix='acceptance_', dir=parent))
    suite = unittest.TestSuite()
    loader = unittest.defaultTestLoader
    for name in ('test_features', 'test_geometry', 'test_model', 'test_learning', 'test_gdemo',
                 'test_contracts', 'test_p0_intercept', 'test_bc_upgrade', 'test_rollout_modes', 'test_hybrid'):
        suite.addTests(loader.loadTestsFromModule(importlib.import_module('rl_v3.' + name)))
    suite.addTests(loader.loadTestsFromTestCase(RuntimeTests))
    if not UNIT_ONLY:
        suite.addTests(loader.loadTestsFromTestCase(NativeSmokeTests))
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    report = dict(passed=result.wasSuccessful(), tests=result.testsRun, failures=len(result.failures),
                  errors=len(result.errors), skipped=len(result.skipped), native_requested=not UNIT_ONLY,
                  native_games=2 if not UNIT_ONLY and (ARTIFACTS / 'native/smoke_report.json').exists() else 0)
    (ARTIFACTS / 'acceptance.json').write_text(json.dumps(report, indent=2))
    print('ACCEPTANCE ' + json.dumps(report, sort_keys=True), flush=True)
    print('Evidence: ' + str(ARTIFACTS), flush=True)
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
