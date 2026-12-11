"""Sequential A0 repair and bounded H1 pilot; previous studies remain frozen."""
from __future__ import annotations
import argparse
import asyncio
import copy
import json
import random
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from skill_evolution import pilot as p
from skill_evolution.round3 import study as r3

A0_ARMS = ('base', 'kite_old', 'kite_repaired')
H1_ARMS = ('skip', 'now', 'd2', 'd4')
EVAL_ARMS = ('skip', 'best_fixed', 'paired_tree', 'random', 'imitation')


def prepare(output, phase):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    cfg = p.load_config(5, 'protoss'); cfg['unit_balance'] = 'native'
    specs = {'fresh': (16, 281000)} if phase == 'a0' else {
        'smoke': (2, 282000), 'development': (32, 283000), 'holdout': (32, 284000)}
    manifests = {s: p.generate_manifest(cfg, n, seed) for s, (n, seed) in specs.items()}
    previous = []
    paths = list((ROOT/'artifacts/skill_evolution').glob('*/*.json'))
    paths += list((ROOT/'artifacts').glob('skill_behavior_acceptance*/manifest.json'))
    paths += list((ROOT/'artifacts/research_sequence_v1_20261109').glob('*/*.json'))
    for path in paths:
        data = p.read(path)
        if isinstance(data, dict) and data.get('version') == 1 and 'env_args' in data and 'episodes' in data:
            previous.extend(data['episodes'])
    new = [e for m in manifests.values() for e in m['episodes']]
    assert len({e['sha256'] for e in new}) == len(new)
    assert len({e['sc2_seed'] for e in new}) == len(new)
    assert not {e['sha256'] for e in new} & {e['sha256'] for e in previous}
    assert not {e['sc2_seed'] for e in new} & {e['sc2_seed'] for e in previous}
    if phase == 'a0':
        known = p.read(ROOT/'artifacts/skill_behavior_acceptance_v1_20261109/manifest.json')
        record = copy.deepcopy(known['episodes'][4]); record['index'] = 0
        body = {'version': 1, 'seed': known['seed'], 'env_args': known['env_args'], 'episodes': [record]}
        manifests['regression'] = {**body, 'sha256': p.digest(body)}
        specs['regression'] = (1, known['seed'])
    sources = r3.sources()
    sources[str(Path(__file__).resolve().relative_to(ROOT))] = p.sha(__file__)
    directory = ROOT/'skill_evolution'/('behavior_repair' if phase == 'a0' else 'timing_study')
    assert (directory/'runtime.py').exists()
    for file in directory.glob('*.py'):
        sources[str(file.relative_to(ROOT))] = p.sha(file)
    protocol = {
        'version': 1, 'phase': phase, 'date': '2026-11-09', 'source_hashes': sources,
        'environment': 'native Protoss 5v5, 8 loops, shared BASE/executor, teacher off',
        'research_goal': 'Test method contribution, with win rate as a key outcome rather than standalone proof.',
        'flags': p.FLAGS,
        'splits': {s: {'count': len(m['episodes']), 'manifest_sha256': m['sha256'],
                       'generation_seed': specs[s][1]} for s, m in manifests.items()},
        'prior_manifest_rows_checked': len(previous),
        'default_policy_replacement': False,
    }
    if phase == 'a0':
        protocol.update(
            arms=A0_ARMS, max_games=51,
            regression='One previously observed failed-movement scene (prior A0 episode 5), used only for mechanism regression; fresh 16 scenes remain disjoint.',
            purpose='Independent replay of a separately versioned actual-progress guard; no invocation learning.',
            metrics=['accepted commands', 'actual displacement and directional progress',
                     'failed-direction guard decisions', 'repeated same-direction stationary steps',
                     'target-range preservation', 'complete paired outcomes descriptive'],
            gate='No action/feedback/prefix audit violation; verify the guard handles failed movement and retains unknown cases. No perfect movement or population efficacy claim.',
            baseline='BASE plus old unchanged cooldown_kite, all same new scenarios',
        )
    else:
        protocol.update(
            arms=H1_ARMS, holdout_arms=EVAL_ARMS, max_games=296,
            skill='Frozen shot_commit: fixed actor/target attack commands until cooldown proxy, physical invalidation or 4 slots.',
            anchor='First BASE-eligible shot_commit proposal; exactly one anchor and at most one experimental call per episode.',
            delays=[None, 0, 2, 4],
            deadline='BASE during delay; at deadline check physical feasibility only; actor/target fixed; failed/dead/invisible cases retained, no rescheduling.',
            continuation='Each branch reacts to its own new observations using frozen BASE after the single call.',
            claim_scope='Local-input trigger on a shared-information BASE/executor, conditioned on an existing heuristic anchor. Not strict decentralized execution or earlier-than-anchor optimization.',
            split_rule='Development episodes 1-24 train, 25-32 validation; all related branches grouped; holdout never used by fit.',
            fit='Depth-at-most-two return tree with minimum four training scene groups per leaf; validation calibrates adopt threshold. Success-only imitation has no paired-return labels.',
            random='Feature-independent seeded assignment matches the validation marginal distribution of skip/0/2/4 selected by paired tree; no matching on future actual start/survival.',
            best_fixed='Selected from skip/0/2/4 on development only; ties prefer skip, then earlier delay.',
            metric='Held-out paired complete-game win differences against BASE and development-selected best fixed; scene-group uncertainty, coverage, aborts and branch frequency.',
            interpretation='Small H1 pilot; positive point estimate is not method validation. No expanding H2/H3 on unidentifiable or unlearned timing effects in this run.',
            upstream_gate='A0 report/decision must describe the finite attack commitment contract and its hit-attribution limit; no dependence on fixing kite for this frozen attack executor.',
            gate='All prefixes and actual execution audited; inspect whether learned timing beats BASE and best fixed without using holdout for retuning. If unsupported, retain negative/inconclusive result and investigate before H2/H3.',
        )
    p.write(output/'protocol.json', protocol)
    for split, manifest in manifests.items(): p.write(output/(split+'.json'), manifest)
    for rel in sources:
        if rel.endswith('.py'):
            target = output/'source_snapshot'/rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT/rel).read_bytes())
    print(json.dumps({'prepared': str(output), 'phase': phase, 'max_games': protocol['max_games']}), flush=True)


def verify(study, split):
    protocol = p.read(study/'protocol.json')
    assert all(p.sha(ROOT/rel) == expected for rel, expected in protocol['source_hashes'].items()), 'Frozen code drift'
    manifest = p.read(study/(split+'.json')); p.validate_manifest(manifest)
    assert manifest['sha256'] == protocol['splits'][split]['manifest_sha256']
    return protocol, manifest


def selector_for(model, arm):
    from skill_evolution.timing_study import learning
    rng = random.Random(285001)
    return lambda features: learning.choose(model, arm, features, rng=rng)


def run(study, split, arm):
    study = Path(study).resolve()
    protocol, manifest = verify(study, split)
    model = None
    if protocol['phase'] == 'a0':
        from skill_evolution.behavior_repair.runtime import Manager
        canonical = 'base' if arm == 'base' else 'cooldown_kite'
        p.skill_runtime.load_manager = lambda version='current': lambda **kwargs: Manager(
            arm=canonical, repair_enabled=arm == 'kite_repaired', **kwargs)
    else:
        from skill_evolution.timing_study.runtime import Manager
        if split == 'holdout':
            model = p.read(study/'model.json')
            assert model['protocol_sha256'] == p.sha(study/'protocol.json')
            selector = selector_for(model, arm) if arm != 'skip' else None
            mode = 'selected' if selector is not None else 'skip'
        else:
            selector, mode = None, arm
        p.skill_runtime.load_manager = lambda version='current': lambda **kwargs: Manager(arm=mode, selector=selector, **kwargs)
    old_write = p.runner.write_json
    def with_provenance(path, data):
        if Path(path).name == 'run.json':
            meta = {'arm': arm, 'split': split, 'protocol_sha256': p.sha(study/'protocol.json'),
                    'source_hashes': protocol['source_hashes'],
                    'model_sha256': p.sha(study/'model.json') if model is not None else None}
            if protocol['phase'] == 'a0':
                data = {**data, 'behavior_repair': meta, 'round3_experiment': {
                    **meta, 'arm': canonical, 'candidate_id': None if canonical == 'base' else canonical}}
            else:
                data = {**data, 'timing_experiment': meta}
        old_write(path, data)
    p.runner.write_json = with_provenance
    output = study/split/arm
    args = p.runner.parser().parse_args(['run', *p.FLAGS, '--manifest', str(study/(split+'.json')),
        '--output-dir', str(output), '--sc2-path', str(ROOT/'StarCraftII')])
    result = asyncio.run(p.runner.evaluate(args, manifest, 'adaptive-skill', output))
    if result['status'] != 'complete': raise RuntimeError(result['error'])


def batch(study, split):
    study = Path(study).resolve(); protocol, _ = verify(study, split)
    arms = A0_ARMS if protocol['phase'] == 'a0' else (EVAL_ARMS if split == 'holdout' else H1_ARMS)
    if protocol['phase'] == 'h1' and split == 'development':
        assert p.read(study/'smoke_audit.json')['status'] == 'complete'
    if protocol['phase'] == 'h1' and split == 'holdout':
        assert (study/'model.json').exists()
    logs = study/'logs'; logs.mkdir(exist_ok=True)
    for arm in arms:
        check = subprocess.run(['pgrep', '-x', 'SC2_x64'], capture_output=True, text=True)
        if check.returncode != 1: raise RuntimeError('SC2 exists or process check failed')
        print('START '+split+' '+arm, flush=True); start = time.monotonic()
        with (logs/(split+'_'+arm+'.log')).open('x') as log:
            result = subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()),
                'run', '--study', str(study), '--split', split, '--arm', arm], stdout=log, stderr=subprocess.STDOUT)
        print(f'END {split} {arm} exit={result.returncode} seconds={time.monotonic()-start:.1f}', flush=True)
        if result.returncode: raise RuntimeError(f'{split}/{arm} failed; inspect log')
    p.write(study/(split+'_execution_status.json'), {'status': 'complete', 'phase': protocol['phase'],
        'split': split, 'arms': arms, 'games': len(arms)*protocol['splits'][split]['count'],
        'protocol_sha256': p.sha(study/'protocol.json'), 'audit_pending': True})


def main():
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest='cmd', required=True)
    q=sub.add_parser('prepare');q.add_argument('--phase',choices=('a0','h1'),required=True);q.add_argument('--output',type=Path,required=True)
    q=sub.add_parser('run');q.add_argument('--study',type=Path,required=True);q.add_argument('--split',required=True);q.add_argument('--arm',required=True)
    q=sub.add_parser('batch');q.add_argument('--study',type=Path,required=True);q.add_argument('--split',required=True)
    a=parser.parse_args()
    if a.cmd=='prepare':prepare(a.output,a.phase)
    elif a.cmd=='run':run(a.study,a.split,a.arm)
    else:batch(a.study,a.split)


if __name__=='__main__':main()
