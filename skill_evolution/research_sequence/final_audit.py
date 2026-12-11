"""Verify completed research-sequence evidence; this is not an efficacy test.

Only reads existing files and exclusively creates STUDY/final_audit.json. All
split completion markers must exist before any run traces are opened. No SC2,
fitting, retuning, or new statistical model selection is performed.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from skill_evolution.round2 import audit as core

PLAN = {
    'a0': {'regression': ('base', 'kite_old', 'kite_repaired'),
           'fresh': ('base', 'kite_old', 'kite_repaired')},
    'h1': {'smoke': ('skip', 'now', 'd2', 'd4'),
           'development': ('skip', 'now', 'd2', 'd4'),
           'holdout': ('skip', 'best_fixed', 'paired_tree', 'random', 'imitation')},
    'h2': {'smoke': ('skip', 'a', 'b0', 'b2', 'b4', 'ab0', 'ab2', 'ab4'),
           'development': ('skip', 'a', 'b0', 'b2', 'b4', 'ab0', 'ab2', 'ab4')},
}
FILES = ('run.json', 'summary.json', 'manifest.json', 'episodes.json', 'events.jsonl')
METADATA = {'a0': 'behavior_repair', 'h1': 'timing_experiment', 'h2': 'collaboration_experiment'}
require = core.require


def relative(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


class Fingerprints:
    """Hash each input once, detecting file changes throughout this audit."""
    def __init__(self):
        self.files = {}

    @staticmethod
    def stamp(path):
        value = path.stat()
        return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)

    def sha(self, path):
        path = Path(path).resolve()
        before = self.stamp(path)
        if path in self.files:
            signature, digest = self.files[path]
            require(before == signature, 'Input changed during final audit: ' + str(path))
            return digest
        hasher = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                hasher.update(block)
        require(before == self.stamp(path), 'Input changed while hashing: ' + str(path))
        digest = hasher.hexdigest()
        self.files[path] = (before, digest)
        return digest

    def read(self, path):
        self.sha(path)
        result = core.read(path)
        self.sha(path)
        return result

    def verify_unchanged(self):
        for path in self.files:
            self.sha(path)


def protocol_check(study, phase, fingerprints):
    path = study / phase / 'protocol.json'
    protocol = fingerprints.read(path)
    require(protocol['phase'] == phase, 'Protocol phase mismatch: ' + phase)
    require(set(protocol['splits']) == set(PLAN[phase]), 'Unexpected protocol split set')
    require(protocol['arms'] == list(next(iter(PLAN[phase].values()))), 'Protocol arm set/order mismatch')
    if phase == 'h1':
        require(protocol['holdout_arms'] == list(PLAN['h1']['holdout']), 'Protocol holdout arm set/order mismatch')
    require(protocol['default_policy_replacement'] is False, 'Unexpected default-policy replacement')
    require(bool(protocol['source_hashes']), 'Missing frozen source hashes')
    for rel, expected in protocol['source_hashes'].items():
        source = (ROOT / rel).resolve()
        require(source.is_relative_to(ROOT), 'Source escapes repository')
        require(fingerprints.sha(source) == expected, 'Frozen source drift: ' + rel)
        if rel.endswith('.py'):
            snapshot = study / phase / 'source_snapshot' / rel
            require(fingerprints.sha(snapshot) == expected, 'Frozen snapshot drift: ' + str(snapshot))
    expected_games = sum(protocol['splits'][split]['count'] * len(arms)
                         for split, arms in PLAN[phase].items())
    require(expected_games == protocol['max_games'], 'Protocol game budget mismatch')
    return protocol


def audit_document(study, phase, split, fingerprints, model=None, evaluated=None):
    if phase == 'h1' and split == 'development':
        return model['development_audit'], study / 'h1/model.json'
    if phase == 'h1' and split == 'holdout':
        return evaluated['audit'], study / 'h1/holdout_evaluation.json'
    path = study / phase / (split + '_audit.json')
    return fingerprints.read(path), path


def expected_input_hashes(audit, phase, arm, run_path):
    if phase == 'a0':
        behavior = audit['behavior'][arm]
        require(Path(behavior['run_path']).resolve() == run_path, 'A0 audit run-path mismatch')
        return behavior['input_sha256']
    if phase == 'h1':
        require(Path(audit['runs']).resolve() == run_path.parent, 'H1 audit run-path mismatch')
        return audit['provenance'][arm]
    return {name: audit['input_sha256'][str(run_path / name)] for name in FILES}


def event_totals(run):
    grouped = defaultdict(list)
    for event in run['events']:
        if 'episode' in event:
            grouped[event['episode']].append(event)
    total = 0
    for record in run['episodes']:
        events = grouped[record['episode']]
        starts = [e for e in events if e['event'] == 'episode_started']
        ends = [e for e in events if e['event'] == 'episode_completed']
        require(len(starts) == len(ends) == 1, 'Episode event boundaries')
        require(all(ends[0].get(k) == v for k, v in record.items()), 'Terminal event/episode record mismatch')
        require(all(starts[0][k] == record[k] for k in ('scenario_sha256', 'initial_state_sha256')),
                'Initial event/episode record mismatch')
        steps = core.indexed(events, 'step', -1)
        decisions = core.indexed(events, 'skill_step')
        observations = core.indexed(events, 'skill_observation')
        require(steps.keys() == decisions.keys() == observations.keys(), 'Raw event step coverage')
        require(len(steps) == record['steps'] > 0, 'Raw environment-step count mismatch')
        require([i for i, e in steps.items() if e['terminated']] == [len(steps) - 1], 'Terminal step mismatch')
        require(core.close(sum(e['reward'] for e in steps.values()), record['reward']), 'Raw reward sum mismatch')
        interval = run['manifest']['env_args']['step_mul']
        for step, event in steps.items():
            loop = starts[0]['game_loop'] + interval * step
            require(event['game_loop'] == decisions[step]['game_loop'] == observations[step]['payload']['state']['game_loop'] == loop,
                    'Raw environment-loop interval mismatch')
            require(event['feedback']['from_game_loop'] == loop and event['feedback']['to_game_loop'] == loop + interval,
                    'Feedback environment-loop interval mismatch')
        total += len(steps)
    for name in ('total_steps', 'environment_steps'):
        if name in run['summary']:
            require(run['summary'][name] == total, 'Summary/raw environment-step count mismatch')
    return total


def check_split(study, phase, split, protocol, audit, fingerprints, model_sha=None):
    """Read one already completed split; useful for isolated read-only checks."""
    folder = study / phase
    arms = PLAN[phase][split]
    protocol_sha = fingerprints.sha(folder / 'protocol.json')
    status = fingerprints.read(folder / (split + '_execution_status.json'))
    require(status['status'] == 'complete' and status['phase'] == phase and status['split'] == split,
            'Execution incomplete or mislabeled: ' + phase + '/' + split)
    require(status['arms'] == list(arms), 'Execution arm set/order mismatch')
    require(status['protocol_sha256'] == protocol_sha, 'Execution/protocol hash mismatch')
    require(audit['status'] == 'complete' and audit['split'] == split, 'Audit incomplete or wrong split')
    require(audit['protocol_sha256'] == protocol_sha, 'Audit/protocol hash mismatch')
    if phase in ('a0', 'h2'):
        require(audit['phase'] == phase, 'Audit phase mismatch')
        script = ROOT / 'skill_evolution' / ('behavior_repair' if phase == 'a0' else 'collaboration_study') / 'audit.py'
        require(audit['audit_script_sha256'] == fingerprints.sha(script), 'Audit source drift')
    if phase == 'a0':
        require(audit['behavior_analysis_sha256'] == fingerprints.sha(ROOT / 'skill_evolution/behavior_acceptance/analysis.py'),
                'Behavior analysis source drift')
        for comparison in audit['base_comparisons'].values():
            require(comparison['status'] == 'complete' and comparison['protocol_sha256'] == protocol_sha,
                    'Incomplete/stale A0 comparison')
    if phase == 'h1':
        require(audit['arms'] == list(arms), 'H1 audit arm set/order mismatch')
    manifest = fingerprints.read(folder / (split + '.json'))
    count = protocol['splits'][split]['count']
    require(manifest['sha256'] == protocol['splits'][split]['manifest_sha256'], 'Protocol/manifest mismatch')
    require(len(manifest['episodes']) == count, 'Protocol/manifest scenario count')
    require(status['games'] == count * len(arms), 'Execution game count mismatch')
    rows, identity, raw_outcomes = [], None, {}
    for arm in arms:
        run_path = (folder / split / arm).resolve()
        hashes = expected_input_hashes(audit, phase, arm, run_path)
        require(set(hashes) == set(FILES), 'Audit input hash set mismatch')
        for name in FILES:
            require(fingerprints.sha(run_path / name) == hashes[name], 'Audited input drift: ' + str(run_path / name))
        run = core.load_run(run_path)
        require(run['manifest'] == manifest, 'Split/arm manifest mismatch')
        metadata = run['run'][METADATA[phase]]
        require(metadata['arm'] == arm and metadata['split'] == split, 'Run arm/split identity mismatch')
        require(metadata['protocol_sha256'] == protocol_sha, 'Run/protocol hash mismatch')
        require(metadata['source_hashes'] == protocol['source_hashes'], 'Run/protocol frozen-source mismatch')
        expected_model = model_sha if phase == 'h1' and split == 'holdout' else None
        require(metadata.get('model_sha256') == expected_model, 'Run/frozen-model mismatch')
        if phase == 'a0':
            canonical = 'base' if arm == 'base' else 'cooldown_kite'
            round3 = run['run']['round3_experiment']
            require(round3 == {**metadata, 'arm': canonical, 'candidate_id': None if arm == 'base' else canonical},
                    'A0 canonical-arm metadata mismatch')
        require(run['run']['scenario_count'] == count, 'Run scenario count mismatch')
        require(run['run']['env_args'] == manifest['env_args'], 'Run environment/manifest mismatch')
        require(run['run']['native_teacher_control'] == run['summary']['native_teacher_control'] == 'off', 'Teacher unexpectedly enabled')
        for mapping in (run['run']['source_hashes'], run['run']['skill_source_hashes'], run['summary']['skill_source_hashes']):
            for rel, expected in mapping.items():
                key = str((ROOT / 'SMAC_skills' / rel).resolve().relative_to(ROOT))
                require(protocol['source_hashes'].get(key) == expected, 'Native runner/source hash mismatch: ' + key)
        current = {k: run['run'][k] for k in ('source_hashes', 'versions', 'env_args', 'skill_parameters', 'observation_protocol')}
        if identity is None:
            identity = current
        require(identity == current, 'Arm runtime identity mismatch')
        require(run['run']['skill_parameters'] == run['summary']['skill_parameters'], 'Run/summary policy parameters mismatch')
        steps = event_totals(run)
        replay_hashes = {}
        for record in run['episodes']:
            path = run_path / 'replays' / Path(record['replay']).name
            require(Path(record['replay']).resolve() == path, 'Replay reference points outside run')
            replay_hashes[path.name] = fingerprints.sha(path)
        raw_outcomes[arm] = run['episodes']
        rows.append({'phase': phase, 'split': split, 'arm': arm, 'games': len(run['episodes']),
                     'environment_steps': steps, 'replays': len(replay_hashes), 'replay_sha256': replay_hashes,
                     'path': relative(run_path), 'input_sha256': hashes})
        # Large traces are released arm by arm instead of accumulating all games.
        del run
    if phase in ('h1', 'h2'):
        groups = audit['groups']
        require(len(groups) == count and [g['episode'] for g in groups] == list(range(1, count + 1)), 'Audit group count/order')
        for i, group in enumerate(groups):
            require(group['scenario_sha256'] == manifest['episodes'][i]['sha256'], 'Audit group scenario mismatch')
            for arm in arms:
                record = raw_outcomes[arm][i]
                require(group['wins'][arm] == int(record['outcome'] == 'win'), 'Audited win/raw outcome mismatch')
                require(group['arms'][arm]['outcome'] == record['outcome'], 'Audited branch/raw outcome mismatch')
                if phase == 'h1':
                    require(group['arms'][arm]['steps'] == record['steps'], 'Audited branch/raw steps mismatch')
    else:
        for comparison in audit['base_comparisons'].values():
            require(comparison['n_pairs'] == count, 'A0 pair count mismatch')
    games = sum(row['games'] for row in rows)
    require(audit.get('games', games) == games, 'Audit game count mismatch')
    return {'phase': phase, 'split': split, 'games': games,
            'environment_steps': sum(row['environment_steps'] for row in rows),
            'replays': sum(row['replays'] for row in rows), 'scenario_count': count,
            'manifest_sha256': manifest['sha256'], 'arms': rows}, manifest, identity


def check_h3(study, model, fingerprints):
    ready = fingerprints.read(study / 'h3_readiness.json')
    require(ready['status'] == 'data_preparation_only_H3_not_tested', 'H3 status must remain not tested')
    for key in ('timing_cases_are_patch_quality_labels', 'equal_budget_proposer_comparison_completed', 'default_policy_replaced'):
        require(ready[key] is False, 'Unsupported H3 claim: ' + key)
    require(ready['trained_proposer_checkpoint'] is None and ready['win_improving_patch_preference_pairs'] == 0,
            'Unexpected H3 model/preference evidence; update protocol before claiming H3 tested')
    for rel, expected in ready['source_files'].items():
        require(fingerprints.sha(ROOT / rel) == expected, 'H3 source drift: ' + rel)
    index = fingerprints.read(study / 'rsi_cases/h1_development_cases.json')
    require(index['status'] == 'complete' and index['kind'] == 'development_case_retrieval_index_not_patch_training_data', 'H3 index kind')
    require(index['source_model']['sha256'] == fingerprints.sha(study / 'h1/model.json'), 'H3 index/model drift')
    require(index['source_protocol']['sha256'] == fingerprints.sha(study / 'h1/protocol.json'), 'H3 index/protocol drift')
    require(index['builder_sha256'] == fingerprints.sha(ROOT / 'skill_evolution/research_sequence/build_rsi_case_index.py'), 'RSI builder drift')
    require(index['split_policy']['holdout_read'] is False and index['split_policy']['validation_allowed_for_training_or_training_retrieval'] is False,
            'H3 dataset split boundary')
    require(index['summary']['validated_patch_training_examples'] == index['summary']['preference_pairs'] == 0, 'Timing cases mislabeled as patch supervision')
    groups = model['development_audit']['groups']
    require(len(index['cases']) == len(groups) == ready['timing_retrieval_cases'] == 32, 'H3 case count')
    partitions = Counter()
    for case, group in zip(index['cases'], groups):
        require(case['scenario_sha256'] == group['scenario_sha256'] and case['episode'] == group['episode'], 'H3 case identity')
        partition = 'train' if group['scenario_sha256'] in model['training_groups'] else 'validation'
        partitions[partition] += 1
        require(case['partition'] == partition and case['eligible_for_training_case_retrieval'] == (partition == 'train'), 'H3 validation leaked into training retrieval')
        require(case['training_target_available'] is False and case['preference_pair'] is None and case['validated_code_patch'] is None,
                'Timing comparison mislabeled as modification-quality target')
        require(case['features'] == group['features'] and case['anchor'] == group['anchor'], 'H3 case feature drift')
        for arm, branch in case['branches'].items():
            require(branch['outcome'] == group['arms'][arm]['outcome'] and branch['window_slots'] == group['arms'][arm]['window_slots'], 'H3 branch mismatch')
            for name in ('events', 'manifest'):
                source = branch['trace'][name]
                require(fingerprints.sha(ROOT / source['path']) == source['sha256'], 'H3 trajectory provenance mismatch')
    require(partitions == {'train': ready['timing_training_cases'], 'validation': ready['timing_validation_cases']} == {'train': 24, 'validation': 8}, 'H3 partition counts')
    repair = fingerprints.read(study / 'rsi_cases/kite_no_progress_0001.json')
    require(repair['status'] == 'mechanism_validated_case_not_LLM_training_evidence', 'Repair case claim mismatch')
    require(all(repair['H3_boundary'][k] is False for k in ('trained_LLM', 'equal_budget_LLM_comparison', 'preference_pair_eligible')), 'Repair case overclaims H3')
    require(fingerprints.sha(ROOT / repair['proposal']['new_executor']) == repair['proposal']['sha256'], 'Repair proposal source drift')
    return {'status': 'not_tested', 'games': 0, 'data_preparation_complete': True, 'retrieval_cases': 32,
            'training_cases': 24, 'validation_cases': 8, 'validated_patch_training_examples': 0,
            'preference_pairs': 0, 'trained_proposer_checkpoint': None, 'equal_budget_comparison_completed': False}


def build(study):
    study = Path(study).resolve()
    fingerprints = Fingerprints()
    # Gate before opening protocols, models, audits or any possibly active run.
    for phase, splits in PLAN.items():
        for split in splits:
            status = fingerprints.read(study / phase / (split + '_execution_status.json'))
            require(status['status'] == 'complete', 'Refuse incomplete split: ' + phase + '/' + split)
    protocols = {phase: protocol_check(study, phase, fingerprints) for phase in PLAN}
    model_path = study / 'h1/model.json'
    model = fingerprints.read(model_path)
    model_sha = fingerprints.sha(model_path)
    evaluated = fingerprints.read(study / 'h1/holdout_evaluation.json')
    require(model['fit_status'] == 'fitted', 'H1 model not fitted')
    require(model['protocol_sha256'] == fingerprints.sha(study / 'h1/protocol.json'), 'H1 model/protocol mismatch')
    require(model['analysis_source_sha256'] == fingerprints.sha(ROOT / 'skill_evolution/timing_study/learning.py'), 'H1 learning source drift')
    require(evaluated['model_sha256'] == model_sha and evaluated['evaluation']['status'] == 'complete', 'H1 evaluation/model incomplete or stale')
    review_path = study / 'h1/independent_review.json'
    review = fingerprints.read(review_path)
    require(review['status'] == 'complete' and review['frozen_model_sha256'] == model_sha, 'H1 independent review stale/incomplete')
    require(review['frozen_protocol_sha256'] == model['protocol_sha256'], 'H1 independent review protocol drift')
    for rel, expected in review['inputs_sha256'].items():
        require(fingerprints.sha(study / 'h1' / rel) == expected, 'H1 independent review input drift: ' + rel)
    require(len(model['training_groups']) == 24 and len(model['validation_groups']) == 8, 'H1 original partition sizes')
    require(not set(model['training_groups']) & set(model['validation_groups']), 'H1 training/validation overlap')
    require(model['development_groups'] == model['training_groups'] + model['validation_groups'], 'H1 original partition order')
    export = fingerprints.read(study / 'h1/paired_tree.audit.json')
    require(export['model_sha256'] == model_sha and export['all_checked_decisions_equal'] is True, 'H1 export stale or unequal')
    require(export['export_sha256'] == fingerprints.sha(study / 'h1/paired_tree.py'), 'H1 exported tree drift')
    require(export['export_script_sha256'] == fingerprints.sha(ROOT / 'skill_evolution/research_sequence/export_policy.py'), 'H1 exporter drift')
    splits, manifests, identity = [], {}, None
    audit_provenance = {}
    for phase, split_arms in PLAN.items():
        for split in split_arms:
            document, path = audit_document(study, phase, split, fingerprints, model, evaluated)
            row, manifest, current = check_split(study, phase, split, protocols[phase], document, fingerprints, model_sha)
            splits.append(row)
            manifests[phase + '/' + split] = manifest
            audit_provenance[phase + '/' + split] = {'path': relative(path), 'sha256': fingerprints.sha(path)}
            if identity is None:
                identity = current
            require(identity == current, 'Cross-phase runtime identity changed')
    require([e['sha256'] for e in manifests['h1/development']['episodes']] == model['development_groups'], 'Model development split changed')
    holdout_scenarios = {e['sha256'] for e in manifests['h1/holdout']['episodes']}
    require(not holdout_scenarios & set(model['development_groups']), 'H1 holdout contamination')
    for arm in PLAN['h1']['holdout']:
        groups = evaluated['audit']['groups']
        require(evaluated['evaluation']['wins'][arm] == sum(g['wins'][arm] for g in groups), 'H1 evaluated win count mismatch')
    require(evaluated['evaluation']['groups'] == len(holdout_scenarios), 'H1 evaluation group count')
    require(Path(protocols['h2']['upstream_h1_study']).resolve() == study / 'h1', 'H2 upstream study mismatch')
    seen_scenarios, seen_seeds = {}, {}
    for key, manifest in manifests.items():
        if key == 'a0/regression':
            continue
        for episode in manifest['episodes']:
            sid, seed = episode['sha256'], episode['sc2_seed']
            require(sid not in seen_scenarios, 'New-scene reuse: ' + key + ' vs ' + seen_scenarios.get(sid, ''))
            require(seed not in seen_seeds, 'SC2-seed reuse: ' + key + ' vs ' + seen_seeds.get(seed, ''))
            seen_scenarios[sid], seen_seeds[seed] = key, key
    original = fingerprints.read(ROOT / 'artifacts/skill_behavior_acceptance_v1_20261109/manifest.json')['episodes'][4]
    regression = manifests['a0/regression']['episodes']
    require(len(regression) == 1 and all(regression[0][k] == original[k] for k in ('sha256', 'sc2_seed', 'episode_config')),
            'Regression exception is not the known original A0 episode 5')
    h3 = check_h3(study, model, fingerprints)
    phase_totals = {phase: {key: sum(row[key] for row in splits if row['phase'] == phase)
                           for key in ('games', 'environment_steps', 'replays')} for phase in PLAN}
    totals = {key: sum(row[key] for row in splits) for key in ('games', 'environment_steps', 'replays')}
    require(totals['games'] == totals['replays'] == sum(p['max_games'] for p in protocols.values()), 'Final game/replay budget mismatch')
    fingerprint = fingerprints.sha(__file__)
    fingerprints.verify_unchanged()
    return {'version': 1, 'status': 'complete', 'kind': 'evidence_integrity_not_method_effectiveness',
            'study': relative(study), 'audit_script_sha256': fingerprint,
            'protocol_sha256': {phase: fingerprints.sha(study / phase / 'protocol.json') for phase in PLAN},
            'frozen_sources_verified': {phase: len(p['source_hashes']) for phase, p in protocols.items()},
            'python_snapshots_verified': True, 'audit_provenance': audit_provenance,
            'model_sha256': model_sha, 'h2_execution_sources_unchanged': True,
            'h1_independent_review': {'path': relative(review_path), 'sha256': fingerprints.sha(review_path)},
            'totals': totals, 'phase_totals': phase_totals, 'splits': splits,
            'scenario_independence': {'new_unique_scenarios': len(seen_scenarios), 'new_unique_sc2_seeds': len(seen_seeds),
                'new_splits_pairwise_disjoint': True, 'regression_exception': 'Known prior A0 episode 5; three replayed arms excluded from fresh-scenario counts.'},
            'h3': h3, 'method_effectiveness': 'not_decided_by_this_integrity_audit',
            'limits': ['Completion and hash agreement do not establish H1/H2/H3 method superiority.',
                       'This verifies existing semantic audit provenance; it does not rerun all behavior analyses or replay the SC2 engine.',
                       'Matched observed prefixes are not hidden simulator-state cloning.',
                       'Current completion records establish consistency, not an independent proof of historical execution order.',
                       'H3 has retrieval preparation and one mechanism repair case, not a trained proposer or matched-budget validation.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    args = parser.parse_args()
    output = args.study.resolve() / 'final_audit.json'
    if output.exists():
        parser.error('Output exists; refusing overwrite: ' + str(output))
    result = build(args.study)
    with output.open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': result['status'], 'totals': result['totals'], 'h3': result['h3'],
                      'method_effectiveness': result['method_effectiveness'], 'output': str(output)}, indent=2))


if __name__ == '__main__':
    main()
