"""Bounded A0 behavior acceptance with frozen existing executors; no learning."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from skill_evolution import pilot as p
from skill_evolution.round3 import runtime as rt
from skill_evolution.round3 import study as previous
from skill_evolution.round3.audit import compare

ARMS = ('base', *rt.CANDIDATES)


def prepare(output):
    output = Path(output).resolve()
    if (output / 'protocol.json').exists():
        raise FileExistsError(output / 'protocol.json')
    cfg = p.load_config(5, 'protoss')
    cfg['unit_balance'] = 'native'
    manifest = p.generate_manifest(cfg, 8, 271000)
    prior = []
    for folder in (ROOT / 'artifacts/skill_evolution').iterdir():
        if folder.is_dir():
            for path in folder.glob('*.json'):
                data = p.read(path)
                if isinstance(data, dict) and data.get('version') == 1 and 'env_args' in data and 'episodes' in data:
                    prior.extend(data['episodes'])
    assert not {e['sha256'] for e in manifest['episodes']} & {e['sha256'] for e in prior}
    assert not {e['sc2_seed'] for e in manifest['episodes']} & {e['sc2_seed'] for e in prior}
    source_hashes = previous.sources()
    source_hashes[str(Path(__file__).resolve().relative_to(ROOT))] = p.sha(__file__)
    protocol = {
        'version': 1, 'name': 'A0_skill_behavior_acceptance_v1',
        'date': '2026-11-09',
        'objective': 'Validate observable execution contracts before H1 timing/H2 collaboration/H3 RSI.',
        'research_goal': 'Test method contributions with controlled comparisons; win rate is an outcome, not the sole explanation.',
        'stage': 'fresh_acceptance', 'generation_seed': 271000,
        'manifest_sha256': manifest['sha256'], 'scenarios': 8, 'arms': ARMS, 'max_games': 32,
        'environment': 'native Protoss 5v5, 8 loops per step, existing team-shared lawful observations',
        'executors': previous.SPECS, 'flags': p.FLAGS,
        'source_hashes': source_hashes,
        'bounds': {'activations_per_episode': 3, 'slots_per_activation': 4, 'baseline_gap': 2},
        'command_contract': ['legal final actions', 'selected equals submitted', 'fixed actor scope',
                             'SC2 response mapping', 'bounded duration and aligned memory'],
        'behavior_contracts': {
            'cooldown_kite': 'Measure actual displacement and progress along planned direction, target availability, and observed exposure; a predicted safe destination is not actual harm reduction.',
            'shot_commit': 'Verify fixed actor/target commands through cooldown restart, timeout or invalidation; restart is a firing proxy, not hit/damage attribution.',
            'precision_volley': 'Verify attack-target reassignment with other roles preserved; estimated damage budgets do not establish actual volley synchronization or reduced overkill.',
        },
        'movement_threshold': {'world_units': 0.05, 'meaning': 'descriptive near-stationary/progress threshold, already explored on historical data'},
        'outcome_handling': 'Retain no-opportunity, aborted, terminal, missing-next-observation and target-invisible cases; unknown is not failure or success.',
        'interpretation': {
            'hard_integrity': 'Any action/state audit violation invalidates the affected evidence; preserve failure logs.',
            'completion': 'Report observed conditions, failures, and proxies separately; command acceptance alone cannot pass a tactical contract.',
            'coverage': 'Small development replication; no minimum population reliability or efficacy claim from eight scenarios.',
            'method_gate': 'Only proceed to a specified H1 experiment after its executor contract, measurable reliability and remaining uncertainty are explicit. No requirement of perfect deterministic combat outcomes.',
            'wins': 'Paired complete-game outcome is descriptive only; no selection, promotion, significance claim or model fitting in A0.',
        },
        'historical_data': 'Prior round3 screen is diagnostic development evidence, analyzed separately from fresh scenarios.',
        'training_started': False, 'default_policy_replaced': False,
    }
    p.write(output / 'protocol.json', protocol)
    p.write(output / 'manifest.json', manifest)
    for rel in source_hashes:
        if rel.endswith('.py'):
            target = output / 'source_snapshot' / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / rel).read_bytes())
    print(json.dumps({'prepared': str(output), 'games': 32, 'source_count': len(source_hashes)}), flush=True)


def verify(study):
    protocol = p.read(study / 'protocol.json')
    for rel, expected in protocol['source_hashes'].items():
        if p.sha(ROOT / rel) != expected:
            raise RuntimeError('Frozen source changed: ' + rel)
    manifest = p.read(study / 'manifest.json')
    p.validate_manifest(manifest)
    assert manifest['sha256'] == protocol['manifest_sha256']
    return protocol, manifest


def run(study, arm):
    study = Path(study).resolve()
    protocol, manifest = verify(study)
    p.skill_runtime.load_manager = lambda version='current': lambda **kwargs: rt.Manager(arm=arm, **kwargs)
    old_write = p.runner.write_json

    def write_with_metadata(path, data):
        if Path(path).name == 'run.json':
            metadata = {'arm': arm, 'candidate_id': arm if arm in rt.CANDIDATES else None,
                        'split': 'fresh_acceptance', 'protocol_sha256': p.sha(study / 'protocol.json'),
                        'source_hashes': protocol['source_hashes']}
            # Reuse the audited round3 event schema, without reclassifying A0 as round3 screening.
            data = {**data, 'round3_experiment': metadata,
                    'behavior_acceptance': {'study': protocol['name'], 'purpose': 'A0_only'}}
        old_write(path, data)

    p.runner.write_json = write_with_metadata
    output = study / 'fresh' / arm
    args = p.runner.parser().parse_args(['run', *p.FLAGS, '--manifest', str(study / 'manifest.json'),
        '--output-dir', str(output), '--sc2-path', str(ROOT / 'StarCraftII')])
    result = asyncio.run(p.runner.evaluate(args, manifest, 'adaptive-skill', output))
    if result['status'] != 'complete':
        raise RuntimeError(result['error'])


def batch(study):
    study = Path(study).resolve()
    verify(study)
    logs = study / 'logs'
    logs.mkdir(exist_ok=True)
    for arm in ARMS:
        check = subprocess.run(['pgrep', '-x', 'SC2_x64'], capture_output=True, text=True)
        if check.returncode != 1:
            raise RuntimeError('Existing SC2 instance or process-check error')
        print('START ' + arm, flush=True)
        start = time.monotonic()
        with (logs / (arm + '.log')).open('x') as log:
            result = subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()),
                'run', '--study', str(study), '--arm', arm], stdout=log, stderr=subprocess.STDOUT)
        print(f'END {arm} exit={result.returncode} seconds={time.monotonic()-start:.1f}', flush=True)
        if result.returncode:
            raise RuntimeError(f'{arm} failed; see {logs / (arm + ".log")}')
    results = {}
    for arm in rt.CANDIDATES:
        result = compare(study / 'fresh/base', study / 'fresh' / arm)
        p.write(study / ('fresh_' + arm + '_comparison.json'), result)
        results[arm] = result['summary']
    p.write(study / 'execution_status.json', {
        'status': 'completed_and_paired_audited', 'games': 32,
        'protocol_sha256': p.sha(study / 'protocol.json'), 'summaries': results,
        'training_started': False, 'default_policy_replaced': False,
        'behavior_acceptance': 'requires separate observable-behavior analysis; command audits alone are insufficient',
    })
    print(json.dumps(results, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    q = sub.add_parser('prepare'); q.add_argument('--output', required=True, type=Path)
    q = sub.add_parser('run'); q.add_argument('--study', required=True, type=Path); q.add_argument('--arm', choices=ARMS, required=True)
    q = sub.add_parser('batch'); q.add_argument('--study', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'prepare': prepare(args.output)
    elif args.command == 'run': run(args.study, args.arm)
    else: batch(args.study)


if __name__ == '__main__':
    main()
