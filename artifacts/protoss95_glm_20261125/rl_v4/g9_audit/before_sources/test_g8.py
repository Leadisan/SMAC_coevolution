"""G-8 CPU acceptance: preserve the original 46 tests and historical G-7 receipt."""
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
import unittest
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rl_v4.paths import HERE, ROOT, STUDY, TEMP_ROOT, configure_runtime
configure_runtime()
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import torch
torch.set_num_threads(1)

LOGS = HERE / 'g8_logs'
AUDIT = HERE / 'g8_audit'
NEW_MODULES = ('rl_v4.test_g8_intrinsic', 'rl_v4.test_g8_collect',
               'rl_v4.test_g8_bc', 'rl_v4.test_g8_contracts')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class G8DeliveryTests(unittest.TestCase):
    def test_original_acceptance_sources_and_receipt_preserved(self):
        before = json.loads((AUDIT/'before_v4_sources.json').read_text())
        names = [name for name in before if name.startswith('test_') or name == 'DELIVERY_G7.json']
        self.assertEqual(len(names), 6)
        for name in names:
            self.assertEqual(digest(HERE/name), before[name], name)

    def test_bc_cli_and_documented_new_switches(self):
        for module, switches in (
                ('bc_filtered', ('--race', '--wins-only', '--loss-weight', '--cell-weight-json', '--dry-run')),
                ('ppo_train', ('--rnd-lr', '--rnd-decay', '--rnd-normalizer-mode', '--mi-lr', '--mi-steps', '--replay-tol'))):
            result = subprocess.run([sys.executable, '-m', 'rl_v4.'+module, '--help'],
                                    cwd=STUDY, env=os.environ.copy(), capture_output=True,
                                    text=True, timeout=45)
            (LOGS/(module+'_g8_help.log')).write_text(result.stdout+result.stderr)
            self.assertEqual(result.returncode, 0, result.stderr)
            for switch in switches:
                self.assertIn(switch, result.stdout)

    def test_feature_documentation_covers_every_public_index(self):
        from rl_v4.public_geometry import feature_index
        text = (HERE/'README_G7.md').read_text()
        for race in ('protoss', 'zerg'):
            for spec in feature_index(race):
                row = f"| {race} | {spec['index']} | `{spec['source']}[{spec['column']}]` | {spec['statistic']} |"
                self.assertIn(row, text)
        self.assertIn('latent_z', (HERE/'README_G8.md').read_text())


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    before = json.loads((AUDIT/'protected_sources_before.json').read_text())
    (LOGS/'readonly_sources_before.json').write_text(json.dumps(before, indent=2)+'\n')
    previous = importlib.import_module('rl_v4.test_rlv4')
    # Old test cases are unchanged; redirect their log destination only.
    previous.LOGS = LOGS
    original_modules = [importlib.import_module(name) for name in previous.MODULES]
    new_modules = [importlib.import_module(name) for name in NEW_MODULES]
    suite = unittest.TestSuite()
    original_count = 0
    for module in original_modules:
        cases = unittest.defaultTestLoader.loadTestsFromModule(module)
        original_count += cases.countTestCases()
        suite.addTests(cases)
    cases = unittest.defaultTestLoader.loadTestsFromTestCase(previous.DeliveryTests)
    original_count += cases.countTestCases()
    suite.addTests(cases)
    if original_count != 46:
        raise AssertionError(f'expected all 46 original tests; found {original_count}')
    for module in new_modules:
        suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(G8DeliveryTests))
    capture = io.StringIO()
    with redirect_stdout(capture), redirect_stderr(capture), \
            patch('torch.cuda._lazy_init', side_effect=AssertionError('G-8 forbids GPU execution')), \
            patch('rl_v4.rollout._run_protoss', side_effect=AssertionError('G-8 forbids SC2 execution')), \
            patch('rl_v4.rollout._run_zerg', side_effect=AssertionError('G-8 forbids SC2 execution')):
        result = unittest.TextTestRunner(stream=capture, verbosity=2).run(suite)
    transcript = capture.getvalue()
    (LOGS/'test_g8.log').write_text(transcript)
    successful = result.wasSuccessful() and not result.skipped and not result.expectedFailures
    summary = dict(tests_run=result.testsRun, original_tests=original_count,
                   added_tests=result.testsRun-original_count, failures=len(result.failures),
                   errors=len(result.errors), skipped=len(result.skipped), passed=successful,
                   sc2_games=0, gpu_training=0)
    print(json.dumps(summary, sort_keys=True))
    if not successful:
        print(transcript)
        return 1
    after = {name: digest(ROOT/name) if (ROOT/name).is_file() else None for name in before}
    changed = [name for name in before if after[name] != before[name]]
    proof = dict(checked=len(before), changed=changed, before=before, after=after)
    (LOGS/'protected_sources.json').write_text(json.dumps(proof, indent=2, sort_keys=True)+'\n')
    if changed:
        print('Protected sources changed: '+repr(changed))
        return 1
    metrics = {m.__name__: getattr(m, 'METRICS', {}) for m in original_modules+new_modules}
    (LOGS/'metrics.json').write_text(json.dumps(metrics, indent=2, sort_keys=True)+'\n')
    initial = json.loads((AUDIT/'before_v4_sources.json').read_text())
    files = [p for p in HERE.iterdir() if p.is_file() and p.suffix in ('.py','.md')
             and (p.name not in initial or digest(p) != initial[p.name])]
    files += [p for p in LOGS.iterdir() if p.is_file()]
    receipt = dict(
        work_order='G-8', passed=True, generated_utc=datetime.now(timezone.utc).isoformat(),
        directory=str(HERE), tests=summary, numerical_metrics=metrics,
        runtime=dict(python=sys.version.split()[0], torch=torch.__version__, device='cpu',
                     tmpdir=str(TEMP_ROOT), bytecode_writes=False),
        protected_sources=dict(checked=len(before), changed=changed,
                               proof='g8_logs/protected_sources.json',
                               proof_sha256=digest(LOGS/'protected_sources.json')),
        original_receipt_preserved=dict(path='DELIVERY_G7.json', sha256=digest(HERE/'DELIVERY_G7.json')),
        files=[dict(path=str(p.relative_to(HERE)), sha256=digest(p), bytes=p.stat().st_size,
                    status='modified' if p.name in initial else 'added') for p in sorted(files)],
        manifest_excludes_self=True,
        cli=dict(
            tests='python -m rl_v4.test_g8',
            collect='python -m rl_v4.rollout --race zerg --weights MODEL.npz --manifest DEV.json --start 0 --count 4 --group-size 4 --latent-policy round_robin --purpose training --output rl_v4/runs/g8_collect --dry-run',
            ppo='python -m rl_v4.ppo_train --race zerg --checkpoint MODEL.pt --shards COLLECTION --rnd-coef 0.02 --rnd-lr 0.00005 --rnd-decay 0.8 --rnd-normalizer-mode rms --mi-coef 0.05 --mi-lr 0.001 --mi-steps 8 --epochs 2 --device cpu --output rl_v4/runs/g8_next/model.pt --dry-run',
            legacy_rnd='--rnd-normalizer-mode centered --rnd-decay 0.99 --rnd-lr LR',
            filtered_bc='python -m rl_v4.bc_filtered --race zerg --shards EXPERT_SHARDS --init-checkpoint BC.pt --wins-only --output rl_v4/runs/g8_bc/model.pt --dry-run',
            weighted_bc='python -m rl_v4.bc_filtered --race protoss --gdemo-root data_g_demo/nat --gdemo-root data_g_demo/hard --loss-weight 0.25 --cell-weight-json rl_v4/cells.json --output rl_v4/runs/g8_weighted_bc/model.pt --dry-run'),
        limitations=[
            'CPU acceptance only; SC2 games=0 and GPU training=0. No win-rate improvement claimed.',
            'RMS normalization is this project design, not a claim of exact original RND reproduction.',
            'Wins-only BC is an experimental comparison; validation retains both wins and losses.',
            'A latent with zero hook reward still shares a backbone and optional RND/MI rewards.',
            'K=0 replay tolerance defaults explicitly to 2e-5; K>0 cannot exceed 1e-6.',
            'Changing RND normalization changes the treatment; cross-seed comparisons must match code/config.'
        ])
    (HERE/'DELIVERY_G8.json').write_text(json.dumps(receipt, indent=2, ensure_ascii=False, sort_keys=True)+'\n')
    print(f'DELIVERY_G8.json: passed=true; protected files={len(before)}, changed=0; SC2=0; GPU=0.')
    print('Log: '+str(LOGS/'test_g8.log'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
