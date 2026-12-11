"""Replay opened BASE logs and audit fresh candidate coverage without SC2.

Speculative candidates never update the replay manager and are never continued
along observations produced by BASE. Counts measure opportunities, not benefit.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'SMAC_skills/sc2_skill_adapter'))
from bridge import skill_runtime
from skill_evolution.round2.features import extract
from skill_evolution.round3 import executors


INPUTS = (
    ('pilot_v2_development32', ROOT / 'artifacts/skill_evolution/pilot_v2_20261108/development/base'),
    ('round2_screen16', ROOT / 'artifacts/skill_evolution/round2_v1_20261108/screen/base'),
)
PRESET = {'window_fire': True, 'range_preserving_move': True, 'target_scoring': True}
BASE = skill_runtime.load_manager('current')
MODULE = sys.modules[BASE.__module__]
ORIGINAL_ALLOCATOR = MODULE.allocate_adaptive_focus_fire


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                      allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def action_type(action):
    return 'attack' if action >= 6 else 'move' if action in (2, 3, 4, 5) else 'stop' if action == 1 else 'dead_noop'


def legal(actions, payload, n):
    require(isinstance(actions, list) and len(actions) == n, 'candidate action shape')
    for i, action in enumerate(actions):
        question = payload['questions'].get(f'u{i}')
        require(type(action) is int and
                (str(action) in question['criteria'] if question else action == 0),
                f'illegal candidate action for u{i}: {action}')


def fresh_accumulator():
    return {'frame_proposals': {}, 'episodes': {}, 'first_opportunities': [],
            'changed_unit_count': 0, 'transitions': Counter(), 'unit_types': Counter(),
            'action_signatures': Counter(), 'mechanism_signatures': Counter()}


def run_coverage():
    require(MODULE.allocate_adaptive_focus_fire is ORIGINAL_ALLOCATOR, 'allocator already wrapped')
    own_sources = (Path(__file__), Path(executors.__file__),
                   ROOT / 'skill_evolution/round2/features.py', Path(executors.previous.__file__))

    def bound_sources():
        return {**executors.pilot.frozen_sources(),
                **{str(path.relative_to(ROOT)): sha(path) for path in own_sources}}

    start_hashes = bound_sources()
    cids = tuple(executors.CANDIDATES)
    require(len(cids) == len(set(cids)) == 3, 'expected three fixed candidate IDs')
    data = {cid: fresh_accumulator() for cid in cids}
    input_reports, observed_groups = [], set()
    total_frames = total_episodes = total_lost = 0
    source_hashes = dict(start_hashes)
    for label, path in INPUTS:
        metadata, summary = read(path / 'run.json'), read(path / 'summary.json')
        manifest, records = read(path / 'manifest.json'), read(path / 'episodes.json')
        require(summary['status'] == 'complete' and summary['error'] is None, 'incomplete BASE run')
        require(len(records) == summary['completed_episodes'] == len(manifest['episodes']), 'BASE episode counts')
        require(metadata['skill_version'] == 'current' and metadata['native_teacher_control'] == 'off',
                'unsupported BASE source or teacher')
        params = metadata['skill_parameters']
        require(params['max_steps'] == 4 and params['posture'] == 'balanced', 'BASE window or posture')
        require(all(params[k] is True for k in PRESET), 'BASE combat preset')
        require(not any(params.get(k) for k in ('coordinated_approach', 'safe_reentry', 'accurate_damage',
                    'critical_escape', 'planned_reentry', 'engagement_commitment', 'approach_progress_guard')),
                'unsupported BASE enhancements')
        require(params['unit_value_mode'] == 'off' and not params['spatial_params'], 'BASE auxiliary modes')
        for relative, expected in metadata['skill_source_hashes'].items():
            source = ROOT / 'SMAC_skills' / relative
            require(sha(source) == expected, f'upstream source drift: {relative}')
            source_hashes[str(source.relative_to(ROOT))] = expected
        by_episode = {r['episode']: r for r in records}
        scenarios = {i + 1: m for i, m in enumerate(manifest['episodes'])}
        n = manifest['env_args']['capability_config']['n_units']
        require(n == 5 and manifest['env_args']['map_name'] == '10gen_protoss', 'BASE map/roster')
        require(manifest['env_args']['unit_balance'] == 'native', 'BASE balance')
        manager = BASE(max_steps=4, combat_params=dict(PRESET))
        pending = None
        current_episode = None
        episode_steps = Counter()
        started, completed = set(), set()
        input_frames = 0
        with (path / 'events.jsonl').open() as stream:
            for line in stream:
                event = json.loads(line)
                kind = event['event']
                if kind == 'episode_started':
                    require(pending is None, 'unfinished decision before episode start')
                    ep = event['episode']
                    require(ep not in started and ep in by_episode, 'duplicate/unknown episode start')
                    current_episode = ep
                    started.add(ep)
                    manager.reset()
                elif kind == 'skill_observation':
                    require(pending is None, 'next observation before final-action commit')
                    ep, step, payload = event['episode'], event['step'], event['payload']
                    require(ep == current_episode and step == episode_steps[ep], 'observation order')
                    if not manager.active:
                        manager.select('adaptive_focus_fire', posture='balanced')
                    captured = []

                    def intercept(state, n_agents, **kwargs):
                        baseline = ORIGINAL_ALLOCATOR(state, n_agents, **kwargs)
                        original_digest = digest((state, baseline, kwargs))
                        frame = f'{label}:{ep}:{step}'
                        episode_key = f'{label}:{ep}'
                        for cid in cids:
                            proposal = executors.propose(cid, state, baseline, kwargs, plan=None)
                            require(digest((state, baseline, kwargs)) == original_digest,
                                    f'{cid}: mutated BASE state/result/kwargs at {frame}')
                            chosen = proposal['result']['actions']
                            legal(chosen, payload, n_agents)
                            changed = [f'u{i}' for i, (a, b) in enumerate(zip(baseline['actions'], chosen)) if a != b]
                            require(set(changed) == set(proposal['changed_units']), f'{cid}: changed units mismatch')
                            require(bool(proposal['eligible']) == bool(changed), f'{cid}: eligibility/action mismatch')
                            if not changed:
                                continue
                            acc = data[cid]
                            acc['frame_proposals'][frame] = digest(chosen)
                            transitions = [f'{action_type(baseline["actions"][int(a[1:])])}->{action_type(chosen[int(a[1:])])}'
                                           for a in changed]
                            signature = [(a, baseline['actions'][int(a[1:])], chosen[int(a[1:])]) for a in changed]
                            mechanism = sorted((state['allies'][a]['type'], transition)
                                               for a, transition in zip(changed, transitions))
                            acc['changed_unit_count'] += len(changed)
                            acc['transitions'].update(transitions)
                            acc['unit_types'].update(state['allies'][a]['type'] for a in changed)
                            acc['action_signatures'][digest(signature)] += 1
                            acc['mechanism_signatures'][json.dumps(mechanism)] += 1
                            first = episode_key not in acc['episodes']
                            er = acc['episodes'].setdefault(episode_key, {
                                'dataset': label, 'episode': ep,
                                'group_id': by_episode[ep]['scenario_sha256'],
                                'base_outcome': by_episode[ep]['outcome'], 'eligible_steps': []})
                            er['eligible_steps'].append(step)
                            if first:
                                acc['first_opportunities'].append({
                                    'dataset': label, 'episode': ep, 'step': step,
                                    'group_id': by_episode[ep]['scenario_sha256'],
                                    'sc2_seed': scenarios[ep]['sc2_seed'],
                                    'base_outcome': by_episode[ep]['outcome'],
                                    'game_loop': state['game_loop'],
                                    'baseline_actions': baseline['actions'], 'candidate_actions': chosen,
                                    'changed_units': changed, 'transitions': transitions,
                                    'features': extract(payload, baseline['actions'], baseline, chosen, changed, n_agents),
                                    'facts': proposal['facts'], 'plan': proposal['plan'],
                                    'same_snapshot_signature': digest((frame, baseline['actions'], chosen))})
                        captured.append(True)
                        return baseline

                    MODULE.allocate_adaptive_focus_fire = intercept
                    try:
                        actions, _ = manager.step(payload, n)
                    finally:
                        MODULE.allocate_adaptive_focus_fire = ORIGINAL_ALLOCATOR
                    require(len(captured) == 1, 'expected one original adaptive allocation')
                    pending = (ep, step, actions)
                elif kind == 'step':
                    ep, step = event['episode'], event['step'] - 1
                    require(pending is not None and pending[:2] == (ep, step), 'decision/step order')
                    require(pending[2] == event['actions'], f'BASE action replay mismatch at {label}:{ep}:{step}')
                    manager.commit_final_actions(event['actions'])
                    pending = None
                    episode_steps[ep] += 1
                    input_frames += 1
                elif kind == 'episode_completed':
                    ep = event['episode']
                    require(pending is None and ep == current_episode and ep not in completed, 'episode completion order')
                    require(episode_steps[ep] == by_episode[ep]['steps'] == event['steps'], 'episode step coverage')
                    require(event['outcome'] == by_episode[ep]['outcome'], 'episode outcome mismatch')
                    completed.add(ep)
        require(pending is None and started == completed == set(by_episode), 'BASE replay incomplete')
        groups = {r['scenario_sha256'] for r in records}
        require(not observed_groups.intersection(groups), 'duplicate scenario across opened sources')
        observed_groups.update(groups)
        losses = sum(r['outcome'] != 'win' for r in records)
        input_reports.append({'dataset': label, 'path': str(path), 'episodes': len(records),
            'nonwin_episodes': losses, 'replayed_decisions': input_frames, 'all_actions_identical': True,
            'input_sha256': {name: sha(path / name) for name in
                             ('run.json', 'manifest.json', 'episodes.json', 'events.jsonl')}})
        total_frames += input_frames
        total_episodes += len(records)
        total_lost += losses

    pairwise = []
    for a, b in itertools.combinations(cids, 2):
        aa, bb = data[a], data[b]
        common = set(aa['frame_proposals']).intersection(bb['frame_proposals'])
        same = sum(aa['frame_proposals'][k] == bb['frame_proposals'][k] for k in common)
        fa = {(r['dataset'], r['episode']): r for r in aa['first_opportunities']}
        fb = {(r['dataset'], r['episode']): r for r in bb['first_opportunities']}
        shared = fa.keys() & fb.keys()
        onset_same = [k for k in shared if fa[k]['step'] == fb[k]['step']]
        pairwise.append({'left': a, 'right': b, 'common_eligible_frames': len(common),
            'same_actions_on_common_frames': same, 'different_actions_on_common_frames': len(common) - same,
            'left_only_eligible_frames': len(aa['frame_proposals']) - len(common),
            'right_only_eligible_frames': len(bb['frame_proposals']) - len(common),
            'shared_covered_episodes': len(shared), 'same_first_onset_episodes': len(onset_same),
            'same_first_onset_and_actions_episodes': sum(fa[k]['candidate_actions'] == fb[k]['candidate_actions']
                                                        for k in onset_same),
            'behaviorally_distinct_on_observed_frames': (len(common) - same > 0 or
                set(aa['frame_proposals']) != set(bb['frame_proposals']))})
    candidates = {}
    for cid, acc in data.items():
        episodes = list(acc['episodes'].values())
        candidates[cid] = {
            'covered_episodes': len(episodes), 'eligible_decision_frames': len(acc['frame_proposals']),
            'covered_nonwin_episodes': sum(r['base_outcome'] != 'win' for r in episodes),
            'changed_unit_decisions': acc['changed_unit_count'], 'action_type_transitions': dict(acc['transitions']),
            'changed_unit_types': dict(acc['unit_types']), 'unique_action_signatures': len(acc['action_signatures']),
            'mechanism_signature_counts': dict(acc['mechanism_signatures']),
            'per_dataset': {label: {'covered_episodes': sum(r['dataset'] == label for r in episodes),
                'covered_nonwin_episodes': sum(r['dataset'] == label and r['base_outcome'] != 'win' for r in episodes),
                'eligible_decision_frames': sum(len(r['eligible_steps']) for r in episodes if r['dataset'] == label)}
                for label, _ in INPUTS},
            'episode_coverage': episodes, 'first_opportunities': acc['first_opportunities'],
            'coverage_at_least_12_of_48': len(episodes) >= 12}
    require(bound_sources() == start_hashes, 'source changed during coverage audit')
    require(total_episodes == 48 and len(observed_groups) == 48, 'expected 48 distinct opened episodes')
    return {'version': 1, 'status': 'complete', 'kind': 'offline_fresh_plan_coverage_audit',
        'inputs': input_reports, 'source_hashes': source_hashes, 'total_episodes': total_episodes,
        'total_nonwin_episodes': total_lost, 'total_replayed_decisions': total_frames,
        'all_recorded_BASE_actions_identical': True, 'all_proposals_pure_and_legal': True,
        'semantics': {
            'data_access': 'Only the two explicitly opened BASE trajectories; no reserved replication/final manifests.',
            'coverage': 'Fresh plan=None proposals at every original BASE allocator result before memory commit.',
            'history': 'Only original BASE histories advance; no speculative candidate continuation on future BASE observations.',
            'labels': 'BASE outcomes only describe coverage of previous failures; no counterfactual benefit labels.',
            'features': 'Existing round2 legal-observation extractor applied to changed units; explicit missing fractions retained.',
            'correlation': 'Decision-frame counts within an episode are correlated; scenario coverage is the screening unit.',
            'runtime': 'Fresh-opportunity coverage does not simulate the later activation/gap/slot policy or multi-step effects.'},
        'candidates': candidates, 'pairwise_overlap': pairwise,
        'coverage_and_diversity_gate': all(r['coverage_at_least_12_of_48'] for r in candidates.values()) and
                                     all(r['behaviorally_distinct_on_observed_frames'] for r in pairwise)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    report = run_coverage()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'output': str(output), 'frames': report['total_replayed_decisions'],
        'gate': report['coverage_and_diversity_gate'],
        'candidates': {cid: {k: row[k] for k in ('covered_episodes', 'covered_nonwin_episodes',
                       'eligible_decision_frames', 'action_type_transitions')}
                       for cid, row in report['candidates'].items()}}, ensure_ascii=False))


if __name__ == '__main__':
    main()
