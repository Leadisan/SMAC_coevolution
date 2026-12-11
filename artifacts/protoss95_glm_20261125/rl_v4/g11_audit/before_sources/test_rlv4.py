"""CPU-only G-7 acceptance and receipt; never runs SC2 or initializes CUDA.

Run: python -m rl_v4.test_rlv4
The receipt is written only after all tests and protected-source checks pass.
"""
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rl_v4.paths import HERE, ROOT, STUDY, TEMP_ROOT, configure_runtime, output_path
configure_runtime()
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import torch
torch.set_num_threads(1)

LOGS = HERE/'test_logs'
MODULES = ('rl_v4.test_model_v4', 'rl_v4.test_rollout_v4',
           'rl_v4.test_exploration_v4', 'rl_v4.test_learning_v4')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class DeliveryTests(unittest.TestCase):
    def test_runtime_paths_restrict_outputs_and_old_import_side_effects(self):
        from rl_v3 import paths, data, ppo_train
        import zerg_rl.data
        self.assertEqual(Path(tempfile.gettempdir()), TEMP_ROOT)
        self.assertEqual(os.environ['PYTHONDONTWRITEBYTECODE'], '1')
        self.assertTrue(sys.dont_write_bytecode)
        self.assertIs(paths.configure_runtime, configure_runtime)
        self.assertTrue(Path(os.environ['XDG_CACHE_HOME']).is_relative_to(HERE))
        for destination in (ROOT/'forbidden.txt', STUDY/'rl_v3/forbidden.pt', Path('/tmp/forbidden.txt')):
            with self.assertRaises(ValueError):
                output_path(destination)

    def test_output_symlink_escape_rejected(self):
        with tempfile.TemporaryDirectory(dir=HERE/'runs') as folder:
            link = Path(folder)/'escape'
            link.symlink_to(STUDY/'rl_v3', target_is_directory=True)
            with self.assertRaises(ValueError):
                output_path(link/'bad.pt')

    def test_cli_help_without_native_or_gpu(self):
        for module in ('rollout', 'ppo_train', 'evaluate', 'diagnostics'):
            result = subprocess.run([sys.executable, '-m', 'rl_v4.'+module, '--help'],
                                    cwd=STUDY, env=os.environ.copy(), capture_output=True, text=True, timeout=45)
            (LOGS/(module+'_help.log')).write_text(result.stdout+result.stderr)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('--race', result.stdout)
        for race in ('protoss', 'zerg'):
            result = subprocess.run([sys.executable, '-m', 'rl_v4.diagnostics', '--race', race, '--dry-run'],
                                    cwd=STUDY, env=os.environ.copy(), capture_output=True, text=True, timeout=30)
            (LOGS/('diagnostics_'+race+'_dry_run.log')).write_text(result.stdout+result.stderr)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)['sc2_games'], 0)

    def test_protected_sources_unchanged(self):
        before = json.loads((LOGS/'readonly_sources_before.json').read_text())
        changed = [path for path, sha in before.items() if not (ROOT/path).is_file() or digest(ROOT/path) != sha]
        self.assertEqual(changed, [])


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    suite = unittest.TestSuite()
    loaded = [importlib.import_module(name) for name in MODULES]
    for module in loaded:
        suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(DeliveryTests))
    output = io.StringIO()
    # A mistaken GPU/native invocation must fail the suite, not spend resources.
    with redirect_stdout(output), redirect_stderr(output), \
            patch('torch.cuda._lazy_init', side_effect=AssertionError('G-7 forbids GPU execution')), \
            patch('rl_v4.rollout._run_protoss', side_effect=AssertionError('G-7 forbids SC2 execution')), \
            patch('rl_v4.rollout._run_zerg', side_effect=AssertionError('G-7 forbids SC2 execution')):
        result = unittest.TextTestRunner(stream=output, verbosity=2).run(suite)
    text = output.getvalue()
    (LOGS/'test_rlv4.log').write_text(text)
    successful = result.wasSuccessful() and not result.skipped and not result.expectedFailures
    summary = dict(tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                   skipped=len(result.skipped), passed=successful, sc2_games=0, gpu_training=0)
    print(json.dumps(summary, sort_keys=True))
    if not successful:
        print(text)
        return 1
    metrics = {module.__name__: getattr(module, 'METRICS', {}) for module in loaded}
    (LOGS/'metrics.json').write_text(json.dumps(metrics, indent=2, sort_keys=True)+'\n')
    before = json.loads((LOGS/'readonly_sources_before.json').read_text())
    changed = [path for path, sha in before.items() if digest(ROOT/path) != sha]
    if changed:
        print('Protected sources changed: '+repr(changed))
        return 1
    files = [path for path in HERE.rglob('*') if path.is_file()
             and 'runs' not in path.relative_to(HERE).parts
             and '__pycache__' not in path.parts and path.name != 'DELIVERY_G7.json']
    receipt = dict(work_order='G-7', passed=True, generated_utc=datetime.now(timezone.utc).isoformat(),
                   directory=str(HERE), tests=summary, numerical_metrics=metrics,
                   runtime=dict(python=sys.version.split()[0], torch=torch.__version__,
                                device='cpu', tmpdir=str(TEMP_ROOT), bytecode_writes=False),
                   protected_sources=dict(checked=len(before), changed=changed),
                   files=[dict(path=str(p.relative_to(HERE)), sha256=digest(p), bytes=p.stat().st_size)
                          for p in sorted(files)],
                   manifest_excludes_self=True,
                   limitations=[
                       'No native SC2 or GPU execution performed; CPU interface validation only.',
                       'K=0 is exactly legacy-compatible per backend; inherited trained-checkpoint cross-backend errors are recorded separately.',
                       'K>0 uses float64 accumulation/carries and float32 trainable weights to meet strict portability; GPU speed is unmeasured.',
                       'Behavior divergence means nonzero initialized logits; greedy actions need not differ before training.',
                       'Router CV is a development diagnostic, not an independent final win-rate confirmation.'
                   ],
                   cli=dict(tests='python -m rl_v4.test_rlv4',
                            initialize='python -m rl_v4.ppo_train --race RACE --init-checkpoint OLD.pt --num-latents 4 --seed 17 --output rl_v4/runs/init/model.pt',
                            collect='python -m rl_v4.rollout --race RACE --weights MODEL.npz --manifest DEV.json --group-size 4 --latent-policy round_robin --output rl_v4/runs/collection --dry-run',
                            optimize='python -m rl_v4.ppo_train --race RACE --checkpoint MODEL.pt --shards COLLECTION --output rl_v4/runs/next/model.pt --device cpu --dry-run',
                            evaluate='python -m rl_v4.evaluate --race RACE --weights MODEL.npz --manifest PANEL.json --all-latents --output rl_v4/runs/evaluation --dry-run',
                            routing='python -m rl_v4.diagnostics --race RACE --input ROUTING.npz --output rl_v4/runs/routing.json --folds 5'))
    (HERE/'DELIVERY_G7.json').write_text(json.dumps(receipt, indent=2, ensure_ascii=False, sort_keys=True)+'\n')
    print('DELIVERY_G7.json: passed=true; SC2=0; GPU=0; protected sources unchanged.')
    print('Logs: '+str(LOGS/'test_rlv4.log'))
    print('Numerical metrics: '+str(LOGS/'metrics.json'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
