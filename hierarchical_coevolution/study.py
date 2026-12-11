"""Bounded, serial real-SC2 pilot: frozen skills and LLM feedback revision."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / 'SMAC_skills/sc2_skill_adapter'
sys.path[:0] = [str(ROOT), str(ADAPTER)]
from bridge import runner, skill_runtime
from bridge.config import load_config, public_brief
from bridge.scenarios import generate_manifest, validate_manifest
from hierarchical_coevolution.runtime import PLAN_SCHEMA, FEATURES, CHOICES, PlanManager, validate_plan
from hierarchical_coevolution.llm_bridge import CodexJSONBridge, exploration_schema

FLAGS = ['--method', 'adaptive-skill', '--skill-version', 'current',
         '--adaptive-window-fire', '--adaptive-range-preserving-move',
         '--adaptive-target-scoring', '--pair-mode', 'off', '--native-teacher-control', 'off',
         '--skill-max-steps', '4', '--adaptive-posture', 'balanced']
SPLITS = {'smoke': (2, 411100), 'development': (8, 412100), 'confirmation': (16, 413100)}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def execution_sources():
    paths = list((ADAPTER / 'bridge').glob('*.py')) + skill_runtime.source_files('current')
    paths += [ROOT / 'hierarchical_coevolution' / name for name in
              ('__init__.py', 'runtime.py', 'study.py', 'llm_bridge.py')]
    paths += [ROOT / 'smacv2/smacv2/env/starcraft2' / name for name in
              ('starcraft2.py', 'wrapper.py', 'distributions.py')]
    paths += [ROOT / 'smacv2/smacv2/env/starcraft2/maps/SMAC_Maps/10gen_protoss.SC2Map',
              ROOT / 'StarCraftII/Versions/Base75689/SC2_x64']
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))}


def prepare(study):
    if study.exists():
        raise FileExistsError(study)
    prior_hashes, prior_seeds, history = set(), set(), {}
    names = {'manifest.json', 'smoke.json', 'development.json', 'holdout.json',
             'fresh.json', 'replication.json', 'confirmation.json', 'acceptance.json',
             'screen.json', 'regression.json'}
    for path in (ROOT / 'artifacts').rglob('*.json'):
        if path.name not in names and 'manifest' not in path.name:
            continue
        data = read(path)
        if not isinstance(data, dict) or 'env_args' not in data or 'episodes' not in data:
            continue
        validate_manifest(data)
        history[str(path.relative_to(ROOT))] = sha(path)
        prior_hashes.update(e['sha256'] for e in data['episodes'] if 'sha256' in e)
        prior_seeds.update(e['sc2_seed'] for e in data['episodes'] if 'sc2_seed' in e)
    config = load_config(5, 'protoss')
    config['unit_balance'] = 'native'
    manifests = {}
    for split, (count, seed) in SPLITS.items():
        m = generate_manifest(config, count, seed)
        hs = {e['sha256'] for e in m['episodes']}
        ss = {e['sc2_seed'] for e in m['episodes']}
        if hs & prior_hashes or ss & prior_seeds or len(hs) != count:
            raise ValueError('Scenario overlap: ' + split)
        prior_hashes.update(hs)
        prior_seeds.update(ss)
        manifests[split] = m
    sources = execution_sources()
    study.mkdir(parents=True)
    protocol = {
        'date': '2026-11-16', 'stage': 'frozen_rule_library_upper_feedback_pilot',
        'objective': 'paired full-episode win difference; diagnostic, not superiority proof',
        'environment': 'SC2 4.10 native SMACv2 Protoss 5v5, 8 loops/step',
        'information': 'shared union of legally visible team observations; no hidden state in planner',
        'flags': FLAGS, 'execution_source_hashes': sources,
        'history_manifest_files_checked': len(history), 'new_scenarios_disjoint': True,
        'splits': {k: {'count': len(v['episodes']), 'sha256': v['sha256']} for k,v in manifests.items()},
        'arms': {'plain': 'unmodified rule runner, smoke only', 'A': 'wrapper identity rule baseline',
                 'B': 'initial LLM compiled conditional skill plan',
                 'C': 'same LLM revised plan using development only'},
        'schedule': {'smoke': ['plain', 'A', 'B'], 'development': ['A', 'B'],
                     'confirmation': ['A', 'B', 'C']},
        'maximum_games': 70, 'maximum_llm_requests_including_retries': 6,
        'expected_successful_llm_requests': 3,
        'llm_model': 'gpt-6-astra', 'llm_effort': 'medium',
        'primary_confirmation': 'C minus A', 'secondary_confirmation': ['B minus A', 'C minus B'],
        'confirmation_policy': 'freeze B and C before any confirmation game; no post-test adaptation',
        'lower_executors_trained': False, 'llm_parameters_trained': False,
        'automatic_policy_promotion': False,
        'limitations': ['single map family', 'small diagnostic sample',
                        'compiled LLM conditions, not live step-level LLM reasoning',
                        'temporal whole-team selection, not learned subgroup assignment',
                        'exploration task is proposal only; no new skill checkpoint'],
    }
    write(study / 'protocol.json', protocol)
    write(study / 'historical_manifest_hashes.json', history)
    for split, m in manifests.items():
        write(study / (split + '.json'), m)
    # Freeze executable source text as well as identity, excluding large binaries/maps.
    for name in sources:
        if name.endswith('.py'):
            target = study / 'source_snapshot' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / name).read_bytes())
    print(json.dumps({'prepared': str(study), 'scenarios': 26, 'max_games': 70,
                      'history_manifests': len(history)}), flush=True)


def check_sources(study):
    p = read(study / 'protocol.json')
    if execution_sources() != p['execution_source_hashes']:
        raise ValueError('Executable source changed; preserve this run and prepare a new study')
    return p


def require_audit(study, filename, labels, identity=False):
    audit = read(study / filename)
    if audit.get('status') != 'complete' or audit.get('errors'):
        raise ValueError('Audit failed: ' + filename)
    if set(audit.get('runs', {})) != set(labels):
        raise ValueError('Unexpected audited runs: ' + filename)
    for label, relative in labels.items():
        row = audit['runs'][label]
        if Path(row['path']).resolve() != (study / relative).resolve():
            raise ValueError('Wrong audited run path')
        if row['protocol_sha256'] != sha(study / 'protocol.json'):
            raise ValueError('Audit from different protocol')
        for filename, expected in row['artifact_sha256'].items():
            if sha(study / relative / filename) != expected:
                raise ValueError('Audited artifact changed')
    if identity and (not audit['comparisons'] or not all(c.get('identity_passed') for c in audit['comparisons'].values())):
        raise ValueError('Baseline identity failed')
    return audit


def development_feedback(study):
    rows = []
    for arm in ('A', 'B'):
        directory = study / 'development' / arm
        if read(directory / 'summary.json')['status'] != 'complete':
            raise ValueError('Development is incomplete')
        episodes = read(directory / 'episodes.json')
        boundaries = {}
        with (directory / 'events.jsonl').open() as f:
            for line in f:
                event = json.loads(line)
                c = event.get('coevolution')
                if event['event'] == 'skill_step' and c and c['decision_boundary']:
                    boundaries.setdefault(event['episode'], []).append({
                        'step': event['step'], 'choice': c['choice'], 'features': c['features']})
        rows.append({'arm': arm, 'wins': sum(e['outcome'] == 'win' for e in episodes),
                     'count': len(episodes), 'episodes': [{
                         'episode': e['episode'], 'outcome': e['outcome'], 'steps': e['steps'],
                         'survival': e['allied_survival_fraction'],
                         'last_decisions': boundaries.get(e['episode'], [])[-3:]} for e in episodes]})
    return {'split': 'development_only', 'paired_runs': rows,
            'not_causal_damage_labels': True, 'confirmation_outcomes_accessed': False}


def propose(study, phase, attempt):
    protocol = check_sources(study)
    prior = list((study / 'llm').glob('*/request.json')) if (study / 'llm').exists() else []
    if len(prior) >= protocol['maximum_llm_requests_including_retries']:
        raise ValueError('LLM budget exhausted')
    if phase not in ('initial', 'revised', 'exploration') or attempt not in (1, 2):
        raise ValueError('Invalid proposal phase/attempt')
    if (study / 'confirmation').exists():
        raise ValueError('No model access after confirmation begins')
    final = study / ('exploration_task.json' if phase == 'exploration' else 'plans/' + phase + '.json')
    if final.exists():
        raise FileExistsError(final)
    config = read(study / 'development.json')['env_args']
    payload = {
        'public_environment': public_brief(config), 'feature_ranges': {k: list(v) for k,v in FEATURES.items()},
        'feature_semantics': {
            'visible_hp_ratio': 'sum living ally HP+shields / max(1, currently visible enemy HP+shields), capped 10; not true force ratio',
            'low_ally_fraction': 'fraction living allies below 0.30 HP+shield fraction',
            'available_attack_fraction': 'fraction living allies with a legal attack in current menu',
            'ready_fraction': 'fraction living allies currently weapon-ready',
        },
        'choices': {
            'adaptive_balanced': 'existing focus allocation + brief individual retreat/reentry, balanced posture; baseline',
            'adaptive_aggressive': 'same adaptive executor, aggressive posture',
            'adaptive_defensive': 'same adaptive executor, defensive posture',
            'focus_fire': 'existing damage-budget focus allocator, auto target priority',
            'cover_retreat': 'existing threatened-unit retreat with remaining-unit cover fire',
        },
        'decision_contract': 'First matching rule; max4 rules, each1-2 AND conditions; default otherwise. Reconsider only at original skill termination (<=4 steps). No new executor.',
    }
    if phase != 'initial':
        require_audit(study, 'development_audit.json', {'A': 'development/A', 'B': 'development/B'})
        payload['previous_plan'] = read(study / 'plans/initial.json')
        payload['feedback'] = development_feedback(study)
    if phase == 'exploration':
        schema = exploration_schema(list(CHOICES), ['preserve_output_during_retreat',
                    'reduce_target_switching', 'improve_reengagement_timing'])
        kind = 'exploration_task'
        instructions = ('Propose ONE falsifiable next-stage low-level exploration task grounded in the development failures. '
                        'The goal names describe proposed future tasks, not implemented rewards. '
                        'implementation_status must be proposal_only. Do not claim new skills or outcome gains.')
    else:
        schema = PLAN_SCHEMA
        kind = 'skill_plan' if phase == 'initial' else 'feedback_revision'
        instructions = ('Design a compact conditional temporal selector over the five existing choices. '
                        'Use only supplied observable features, respect their ranges. '
                        'Do not simply return fixed baseline unless evidence genuinely supports it. '
                        'Avoid unnecessary switching. No code, no per-unit groups, no invented skills. '
                        'Explain the tactical hypothesis, not an unobserved performance claim. '
                        + ('Use only development feedback, keep the same plan capacity and skill executors; do not overclaim from 8 pairs.'
                           if phase == 'revised' else 'No rollout outcomes are available yet.'))
    result = CodexJSONBridge(model=protocol['llm_model'], effort=protocol['llm_effort'], timeout=180).request(
        kind=kind, payload=payload, schema=schema,
        output_dir=study / 'llm' / f'{phase}_attempt{attempt}', instructions=instructions, approved=True)
    response = result['response']
    if phase != 'exploration':
        validate_plan(response)
    write(final, response)
    write(final.with_name(final.stem + '_freeze.json'), {
        'sha256': sha(final), 'protocol_sha256': sha(study / 'protocol.json'),
        'llm_result': str(study / 'llm' / f'{phase}_attempt{attempt}' / 'result.json'),
        'source': 'actual_llm_response', 'confirmation_accessed': False})
    print(json.dumps({'phase': phase, 'output': str(final), 'usage': result['metadata']['usage']}, ensure_ascii=False), flush=True)


def run(study, split, arm):
    protocol = check_sources(study)
    if arm not in protocol['schedule'][split]:
        raise ValueError('Arm not declared for split')
    if subprocess.run(['pgrep', '-x', 'SC2_x64'], stdout=subprocess.DEVNULL).returncode == 0:
        raise RuntimeError('An SC2 process already exists; do not run concurrently')
    manifest = read(study / (split + '.json'))
    validate_manifest(manifest)
    if manifest['sha256'] != protocol['splits'][split]['sha256']:
        raise ValueError('Manifest changed')
    if split != 'smoke':
        require_audit(study, 'smoke_identity.json', {'plain': 'smoke/plain', 'A': 'smoke/A'}, identity=True)
        require_audit(study, 'smoke_audit.json', {'A': 'smoke/A', 'B': 'smoke/B'})
    if split == 'confirmation':
        require_audit(study, 'development_audit.json', {'A': 'development/A', 'B': 'development/B'})
        for phase in ('initial', 'revised'):
            path = study / 'plans' / (phase + '.json')
            frozen = read(path.with_name(phase + '_freeze.json'))
            if sha(path) != frozen['sha256'] or frozen['protocol_sha256'] != sha(study / 'protocol.json'):
                raise ValueError('Candidate changed')
    plan_path = (study / 'plans' / ('initial.json' if arm == 'B' else 'revised.json')) if arm in ('B', 'C') else None
    plan = read(plan_path) if plan_path else None
    plan_sha = sha(plan_path) if plan_path else None
    if plan_path:
        frozen = read(plan_path.with_name(plan_path.stem + '_freeze.json'))
        if plan_sha != frozen['sha256'] or frozen['protocol_sha256'] != sha(study / 'protocol.json'):
            raise ValueError('Plan changed')
    base_cls = skill_runtime.load_manager('current')
    if arm != 'plain':
        skill_runtime.load_manager = lambda version='current': lambda **kw: PlanManager(
            base_cls, arm=arm, plan=plan, plan_sha256=plan_sha, **kw)
    original_write = runner.write_json
    def provenance(path, value):
        if Path(path).name == 'run.json':
            value = {**value, 'coevolution': {'arm': arm, 'split': split,
                'protocol_sha256': sha(study / 'protocol.json'), 'plan_sha256': plan_sha,
                'execution_source_hashes': protocol['execution_source_hashes']}}
        original_write(path, value)
    runner.write_json = provenance
    output = study / split / arm
    args = runner.parser().parse_args(['run', *FLAGS, '--manifest', str(study / (split + '.json')),
        '--output-dir', str(output), '--sc2-path', str(ROOT / 'StarCraftII')])
    result = asyncio.run(runner.evaluate(args, manifest, 'adaptive-skill', output))
    if result['status'] != 'complete':
        raise RuntimeError(result['error'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare', 'propose', 'run'])
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--phase', choices=['initial', 'revised', 'exploration'])
    p.add_argument('--attempt', type=int, default=1)
    p.add_argument('--split', choices=list(SPLITS))
    p.add_argument('--arm', choices=['plain', 'A', 'B', 'C'])
    a = p.parse_args()
    study = a.study.resolve()
    if a.command == 'prepare': prepare(study)
    elif a.command == 'propose': propose(study, a.phase, a.attempt)
    else: run(study, a.split, a.arm)


if __name__ == '__main__':
    main()
