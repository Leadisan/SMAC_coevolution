"""G-11 CPU acceptance: original 125 tests plus new training/collection checks.

Never call old receipt writers. All logs, fixtures and receipts stay on the
project data disk; no SC2, GPU or API execution is part of this suite.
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
import unittest
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rl_v4.paths import HERE, ROOT, STUDY, TEMP_ROOT, configure_runtime
configure_runtime()
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'
import torch
torch.set_num_threads(1)

LOGS = HERE / 'g11_logs'
AUDIT = HERE / 'g11_audit'
NEW_MODULES = ('rl_v4.test_g11_ctde', 'rl_v4.test_g11_collect',
               'rl_v4.test_g11_training', 'rl_v4.test_g11_rewards')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class G11DeliveryTests(unittest.TestCase):
    def test_protected_sources_and_original_receipts_unchanged(self):
        before = json.loads((AUDIT / 'sources_before.json').read_text())
        self.assertEqual(len(before['protected']), 66)
        self.assertEqual(before['historical_protected_differences'], [])
        for path, sha in before['protected'].items():
            self.assertEqual(digest(ROOT / path), sha, path)
        for name in ('DELIVERY_G7.json', 'DELIVERY_G8.json', 'DELIVERY_G9.json'):
            self.assertEqual(digest(HERE / name), before['v4'][name], name)

    def test_original_acceptance_sources_unchanged(self):
        before = json.loads((AUDIT / 'sources_before.json').read_text())['v4']
        for name, sha in before.items():
            if name.startswith('test_'):
                self.assertEqual(digest(HERE / name), sha, name)

    def test_help_exposes_training_only_flags_and_data_disk(self):
        commands = {'ppo_train': ('--critic-mode', '--native-reward-coef', '--native-step-only'),
                    'rollout': ('--mode', '--require-ctde-state'),
                    'option_rollout': ('--require-ctde-state',),
                    'evaluate': ('--mode',)}
        for module, flags in commands.items():
            run = subprocess.run([sys.executable, '-m', 'rl_v4.' + module, '--help'],
                cwd=STUDY, env=os.environ.copy(), capture_output=True, text=True, timeout=45)
            (LOGS / (module + '_help.log')).write_text(run.stdout + run.stderr)
            self.assertEqual(run.returncode, 0, run.stderr)
            for flag in flags:
                self.assertIn(flag, run.stdout)
        self.assertEqual(Path(os.environ['TMPDIR']), TEMP_ROOT)
        self.assertTrue(sys.dont_write_bytecode)


def main():
    LOGS.mkdir(exist_ok=True)
    protected = json.loads((AUDIT / 'sources_before.json').read_text())['protected']
    # Legacy G-7 assertion reads this runner-local baseline. Redirecting its
    # logs must also supply the original immutable 66-file baseline here.
    (LOGS / 'readonly_sources_before.json').write_text(json.dumps(protected, indent=2) + '\n')
    modules = [importlib.import_module('rl_v4.' + name) for name in ('test_rlv4', 'test_g8', 'test_g9')]
    g7, g8, g9 = modules
    for module in modules:
        module.LOGS = LOGS
    old = [importlib.import_module(name) for name in (*g7.MODULES, *g8.NEW_MODULES, *g9.NEW_MODULES)]
    new = [importlib.import_module(name) for name in NEW_MODULES]
    suite = unittest.TestSuite()
    for module in old:
        suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
    for cls in (g7.DeliveryTests, g8.G8DeliveryTests, g9.G9DeliveryTests):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
    original = suite.countTestCases()
    if original != 125:
        raise AssertionError(f'expected unchanged original 125 tests, found {original}')
    for module in new:
        suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(G11DeliveryTests))
    captured = io.StringIO()
    with (redirect_stdout(captured), redirect_stderr(captured),
        patch('torch.cuda._lazy_init', side_effect=AssertionError('G-11 forbids GPU')),
        patch('rl_v4.rollout._run_protoss', side_effect=AssertionError('G-11 forbids SC2')),
        patch('rl_v4.rollout._run_zerg', side_effect=AssertionError('G-11 forbids SC2')),
        patch('rl_v4.option_rollout._run_zerg', side_effect=AssertionError('G-11 forbids SC2'))):
        result = unittest.TextTestRunner(stream=captured, verbosity=2).run(suite)
    log = captured.getvalue()
    (LOGS / 'test_g11.log').write_text(log)
    passed = result.wasSuccessful() and not result.skipped and not result.expectedFailures
    summary = dict(tests_run=result.testsRun, original_tests=original, added_tests=result.testsRun-original,
                   failures=len(result.failures), errors=len(result.errors), skipped=len(result.skipped),
                   passed=passed, sc2_games=0, gpu_training=0, llm_api_calls=0)
    print(json.dumps(summary, sort_keys=True))
    if not passed:
        print(log)
        return 1
    before = json.loads((AUDIT / 'sources_before.json').read_text())
    after = {name: digest(ROOT / name) for name in before['protected']}
    changed = [name for name in after if after[name] != before['protected'][name]]
    receipts = {name: dict(before=before['v4'][name], after=digest(HERE / name))
                for name in ('DELIVERY_G7.json', 'DELIVERY_G8.json', 'DELIVERY_G9.json')}
    if changed or any(v['before'] != v['after'] for v in receipts.values()):
        raise AssertionError('protected artifacts changed')
    proof = dict(checked=66, changed=changed, before=before['protected'], after=after, receipts=receipts)
    (LOGS / 'protected_sources.json').write_text(json.dumps(proof, indent=2, sort_keys=True) + '\n')
    metrics = {module.__name__: getattr(module, 'METRICS', {}) for module in old + new}
    (LOGS / 'metrics.json').write_text(json.dumps(metrics, indent=2, sort_keys=True) + '\n')
    files = [p for p in HERE.iterdir() if p.is_file() and p.suffix in ('.py', '.md')
             and (p.name not in before['v4'] or digest(p) != before['v4'][p.name])]
    files += [HERE/'rewards/bane_problem_v2.py', HERE/'schedules/p0_all_live_bane45.json']
    files += [p for p in LOGS.rglob('*') if p.is_file()]
    receipt = dict(work_order='G-11', passed=True, generated_utc=datetime.now(timezone.utc).isoformat(),
        tests=summary, numerical_metrics=metrics, directory=str(HERE),
        protected_sources=dict(checked=66, changed=[], proof='g11_logs/protected_sources.json',
                               proof_sha256=digest(LOGS/'protected_sources.json')),
        original_receipts_preserved=receipts,
        runtime=dict(device='cpu', python=sys.version.split()[0], torch=torch.__version__,
                     tmpdir=str(TEMP_ROOT), bytecode_writes=False),
        files=[dict(path=str(p.relative_to(HERE)), sha256=digest(p), bytes=p.stat().st_size,
                    status='modified' if p.name in before['v4'] else 'added') for p in sorted(files)],
        manifest_excludes_self=True, cli_reference='README_G11.md', research_reference='RESEARCH_PIPELINE_G11.md',
        limitations=['CPU unit and mock collection validation only; no new native matches or GPU/API calls.',
            'Privileged state is training-critic-only; the public actor still uses shared team observations.',
            'Native step-only reward drops the full last transition, including its combat damage.',
            'No claim of improved win rate, new skill admission, generalization or coevolution follows from code tests.'])
    (HERE/'DELIVERY_G11.json').write_text(json.dumps(receipt, indent=2, ensure_ascii=False, sort_keys=True)+'\n')
    print('DELIVERY_G11.json: passed=true; protected=66 unchanged; G7/G8/G9 receipts unchanged.')
    print('SC2=0; GPU=0; API=0. Log: ' + str(LOGS/'test_g11.log'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
