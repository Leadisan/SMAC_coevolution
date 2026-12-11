"""CPU-only G-9 acceptance. Load, never rerun, G7/G8 receipt writers."""
from contextlib import redirect_stdout,redirect_stderr
from datetime import datetime,timezone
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
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from rl_v4.paths import HERE,ROOT,STUDY,TEMP_ROOT,configure_runtime
configure_runtime()
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import torch
torch.set_num_threads(1)

LOGS=HERE/'g9_logs'
AUDIT=HERE/'g9_audit'
NEW_MODULES=('rl_v4.test_g9_shell','rl_v4.test_g9_option_rollout',
             'rl_v4.test_g9_learning','rl_v4.test_g9_reports')


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class G9DeliveryTests(unittest.TestCase):
    def test_old_receipts_and_all_old_test_sources_unchanged(self):
        before=json.loads((AUDIT/'before_v4_sources.json').read_text())
        names=[n for n in before if n.startswith('test_') or n in ('DELIVERY_G7.json','DELIVERY_G8.json')]
        self.assertEqual(len(names),12)
        for name in names:self.assertEqual(digest(HERE/name),before[name],name)

    def test_new_cli_help_is_cpu_only(self):
        for module in ('option_rollout','capability_card','closed_loop_eval','upper_prompt_contract'):
            result=subprocess.run([sys.executable,'-m','rl_v4.'+module,'--help'],cwd=STUDY,
                env=os.environ.copy(),capture_output=True,text=True,timeout=45)
            (LOGS/(module+'_help.log')).write_text(result.stdout+result.stderr)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertIn('--output',result.stdout)

    def test_control_mask_bc_rejects_unannotated_gdemo_at_cli(self):
        from rl_v4.bc_filtered import main
        with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            main(['--race','protoss','--gdemo-root','nonexistent-gdemo',
                  '--control-mask-only','--output',str(HERE/'runs/unused_g9.pt'),'--dry-run'])

    def test_protected_source_count_and_disk_limits(self):
        before=json.loads((AUDIT/'protected_sources_before.json').read_text())
        self.assertEqual(len(before),66)
        for name,sha in before.items():self.assertEqual(digest(ROOT/name),sha,name)
        self.assertEqual(Path(os.environ['TMPDIR']),TEMP_ROOT)
        self.assertTrue(sys.dont_write_bytecode)
        self.assertTrue(TEMP_ROOT.is_relative_to(ROOT))


def main():
    LOGS.mkdir(exist_ok=True)
    before=json.loads((AUDIT/'protected_sources_before.json').read_text())
    (LOGS/'readonly_sources_before.json').write_text(json.dumps(before,indent=2)+'\n')
    g7=importlib.import_module('rl_v4.test_rlv4');g8=importlib.import_module('rl_v4.test_g8')
    g7.LOGS=g8.LOGS=LOGS
    old=[importlib.import_module(n) for n in (*g7.MODULES,*g8.NEW_MODULES)]
    new=[importlib.import_module(n) for n in NEW_MODULES]
    suite=unittest.TestSuite()
    for module in old:suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(g7.DeliveryTests))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(g8.G8DeliveryTests))
    old_count=suite.countTestCases()
    if old_count!=78:raise AssertionError(f'expected 78 original tests, found {old_count}')
    for module in new:suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(G9DeliveryTests))
    capture=io.StringIO()
    with redirect_stdout(capture),redirect_stderr(capture),\
        patch('torch.cuda._lazy_init',side_effect=AssertionError('G-9 forbids GPU execution')),\
        patch('rl_v4.rollout._run_protoss',side_effect=AssertionError('G-9 forbids SC2 execution')),\
        patch('rl_v4.rollout._run_zerg',side_effect=AssertionError('G-9 forbids SC2 execution')),\
        patch('rl_v4.option_rollout._run_zerg',side_effect=AssertionError('G-9 forbids SC2 execution')):
        result=unittest.TextTestRunner(stream=capture,verbosity=2).run(suite)
    log=capture.getvalue();(LOGS/'test_g9.log').write_text(log)
    passed=result.wasSuccessful() and not result.skipped and not result.expectedFailures
    summary=dict(tests_run=result.testsRun,original_tests=old_count,added_tests=result.testsRun-old_count,
        failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),passed=passed,
        sc2_games=0,gpu_training=0,llm_api_calls=0)
    print(json.dumps(summary,sort_keys=True))
    if not passed:
        print(log);return 1
    after={name:digest(ROOT/name) for name in before}
    changed=[name for name in before if before[name]!=after[name]]
    old_files=json.loads((AUDIT/'before_v4_sources.json').read_text())
    old_receipts={name:dict(before=old_files[name],after=digest(HERE/name))
                  for name in ('DELIVERY_G7.json','DELIVERY_G8.json')}
    proof=dict(checked=len(before),changed=changed,before=before,after=after,old_receipts=old_receipts)
    (LOGS/'protected_sources.json').write_text(json.dumps(proof,indent=2,sort_keys=True)+'\n')
    if changed or any(x['before']!=x['after'] for x in old_receipts.values()):
        raise AssertionError('protected files or old receipts changed')
    metrics={m.__name__:getattr(m,'METRICS',{}) for m in old+new}
    (LOGS/'metrics.json').write_text(json.dumps(metrics,indent=2,sort_keys=True)+'\n')
    files=[p for p in HERE.iterdir() if p.is_file() and p.suffix in ('.py','.md')
           and (p.name not in old_files or digest(p)!=old_files[p.name])]
    files += [p for folder in ('schedules','rewards','g9_logs') for p in (HERE/folder).rglob('*') if p.is_file()]
    receipt=dict(work_order='G-9',passed=True,generated_utc=datetime.now(timezone.utc).isoformat(),
        directory=str(HERE),tests=summary,numerical_metrics=metrics,
        runtime=dict(python=sys.version.split()[0],torch=torch.__version__,device='cpu',
                     tmpdir=str(TEMP_ROOT),bytecode_writes=False),
        protected_sources=dict(checked=66,changed=[],proof='g9_logs/protected_sources.json',
                               proof_sha256=digest(LOGS/'protected_sources.json')),
        original_receipts_preserved=old_receipts,manifest_excludes_self=True,
        files=[dict(path=str(p.relative_to(HERE)),sha256=digest(p),bytes=p.stat().st_size,
                    status='modified' if p.name in old_files else 'added') for p in sorted(files)],
        cli=dict(tests='python -m rl_v4.test_g9',
            collect='python -m rl_v4.option_rollout --mode option_train --library K1 --weights MODEL.npz --schedule rl_v4/schedules/p0_legacy_zerg.json --manifest DEV.json --count 10 --training-seed 101 --output rl_v4/runs/g9/train --dry-run',
            ppo='python -m rl_v4.ppo_train --race zerg --checkpoint MODEL.pt --shards COLLECTION --ratio-mode per_agent --epochs 2 --device cpu --output rl_v4/runs/g9/next/model.pt --dry-run',
            window_bc='python -m rl_v4.bc_filtered --race zerg --shards DEMOS --init-checkpoint MODEL.pt --control-mask-only --output rl_v4/runs/g9/bc/model.pt --dry-run',
            reward='--reward-schema unit_relational_v1 --reward-hook rl_v4/rewards/bane_problem_example.py:reward --reward-cap 0.25',
            card='python -m rl_v4.capability_card --k0 K0P0_DIR --k1 K1P0_DIR --output rl_v4/runs/g9/card',
            cross='python -m rl_v4.closed_loop_eval --k0p0 K0P0_DIR --k1p0 K1P0_DIR --k0p1 K0P1_DIR --k1p1 K1P1_DIR --output rl_v4/runs/g9/cross',
            prompt='python -m rl_v4.upper_prompt_contract --mode grounded --gap GAP.json --card CARD.json --p0 rl_v4/schedules/p0_legacy_zerg.json --proposal-budget 3 --output rl_v4/runs/g9/upper'),
        limitations=[
            'CPU unit/synthetic integration and recorded public-state replay only; no native SC2 rollout, GPU training or API call.',
            'No learned S_bane quality, new skill admission, win-rate gain or coevolution claim follows from this receipt.',
            'K0/P0 preserves original FM; default K1 windows disable FM, so replacement effects are not attributable solely to neural weights.',
            'Lost enemy visibility is not a confirmed kill; simultaneous HP loss and cooldown resets are observation proxies.',
            'Learned termination-head inference is evaluation-only; stochastic option training uses public scheduler exits.',
            'Upper adaptation is system context and executable schedule update with a frozen LLM, not weight training.'
        ])
    (HERE/'DELIVERY_G9.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False,sort_keys=True)+'\n')
    print('DELIVERY_G9.json: passed=true; protected sources=66, changed=0; G7/G8 receipts unchanged.')
    print('SC2=0; GPU=0; LLM API=0. Log: '+str(LOGS/'test_g9.log'))
    return 0


if __name__=='__main__':raise SystemExit(main())
