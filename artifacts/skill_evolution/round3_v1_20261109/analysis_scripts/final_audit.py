#!/usr/bin/env python3
"""Read completed frozen runs and exclusively publish their final integrity audit.

--smoke-only checks completed smoke artifacts without accessing screening or
confirmation outcomes and never writes final_audit.json. No SC2 is launched.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
DEFAULT_STUDY = Path(__file__).resolve().parents[1]
ROOT = DEFAULT_STUDY.parents[2]
sys.path.insert(0, str(ROOT))
from skill_evolution.round3 import audit


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def source_audit(study, protocol):
    hashes = protocol['source_hashes']
    require(len(hashes) == 65, 'Unexpected frozen source inventory')
    require(all(sha(ROOT / rel) == value for rel, value in hashes.items()), 'Round3 source changed')
    require(all(sha(study / 'source_snapshot' / rel) == value for rel, value in hashes.items()
                if rel.endswith('.py')), 'Round3 Python snapshot mismatch')
    previous = []
    for name in ('pilot_v1_20261108', 'pilot_v2_20261108', 'round2_v1_20261108'):
        folder = study.parent / name
        old = read(folder / 'protocol.json')
        differences = sorted(rel for rel, value in old['source_hashes'].items() if sha(ROOT / rel) != value)
        expected = ['skill_evolution/pilot.py', 'skill_evolution/test_pilot.py'] if name.startswith('pilot_v1_') else []
        require(differences == expected, f'Unexpected prior-source drift: {name}: {differences}')
        require(all(sha(folder / 'source_snapshot' / rel) == value
                    for rel, value in old['source_hashes'].items() if rel.endswith('.py')),
                f'Prior snapshot mismatch: {name}')
        previous.append({'study': name, 'source_count': len(old['source_hashes']),
                         'protocol_sha256': sha(folder / 'protocol.json'),
                         'snapshots_match': True, 'current_source_differences': differences,
                         'interpretation': ('Known pre-fix abandoned smoke snapshot; preserved unchanged.'
                                            if differences else 'Formal frozen sources still unchanged.')})
    return {'source_count': len(hashes), 'current_hashes_match': True,
            'python_snapshots_match': True, 'prior_studies': previous}


def preflight(study, stage, arms, count):
    """Check terminal status before opening any corresponding episode outcomes."""
    for arm in arms:
        path = study / stage / arm / 'summary.json'
        require(path.is_file(), f'{stage}/{arm} has no completed summary yet')
        summary = read(path)
        require(summary['status'] == 'complete' and summary['error'] is None and
                summary['completed_episodes'] == summary['expected_episodes'] == count,
                f'{stage}/{arm} is incomplete; final audit must wait')


def check_log(study, stage, arm, run):
    path = study / 'logs' / f'{stage}_{arm}.log'
    text = path.read_text()
    lines = text.splitlines()
    episodes = run['episodes']
    expected = [f"adaptive-skill: episode {e['episode']}/{len(episodes)}: {e['outcome']} ({e['steps']} steps)"
                for e in episodes]
    observed = [line for line in lines if line.startswith('adaptive-skill: episode ')]
    require(observed == expected, f'{stage}/{arm}: completion log and episode records differ')
    require('Traceback (most recent call last):' not in text, f'{stage}/{arm}: Python traceback')
    quit_count = text.count('RequestQuit command received.')
    close_count = text.count('Closing Application...')
    # Native stdout is not a durable process-exit record: completed runs can
    # omit quit/close strings during websocket teardown. Keep this limitation
    # visible; require terminal/replay integrity, observed stage exit 0 and no
    # live SC2 processes elsewhere in the final audit.
    missing_shutdown_text = []
    for episode, completion in zip(episodes, expected):
        start = lines.index(completion)
        stop = next((i for i in range(start + 1, len(lines)) if lines[i].startswith('Version:')), len(lines))
        segment = '\n'.join(lines[start:stop])
        if 'RequestQuit command received.' not in segment or 'Closing Application...' not in segment:
            missing_shutdown_text.append(episode['episode'])
    return {'path': str(path), 'sha256': sha(path), 'completed_episode_lines': len(observed),
            'request_quit_count': quit_count, 'normal_close_count': close_count,
            'websocket_disconnect_count': text.count('CloseHandler: '),
            'missing_normal_shutdown_log_episodes': missing_shutdown_text,
            'python_traceback': False,
            'note': 'Completed episode lines match all records. Native shutdown text is supplementary; observed stage exit codes and final process absence are checked separately.'}


def inspect_run(study, stage, arm, count, protocol):
    path = study / stage / arm
    run = audit.load_run(path)
    meta = run['run']['round3_experiment']
    require(len(run['episodes']) == count, f'{stage}/{arm}: episode count')
    require(run['manifest'] == read(study / f'{stage}.json'), f'{stage}/{arm}: manifest differs from frozen file')
    require(meta['arm'] == arm and meta['split'] == stage, f'{stage}/{arm}: arm/split metadata')
    require(meta['candidate_id'] == (arm if arm in protocol['candidate_order'] else None), 'candidate metadata')
    require(meta['protocol_sha256'] == sha(study / 'protocol.json') and
            meta['source_hashes'] == protocol['source_hashes'], 'protocol/source metadata')
    require(run['run']['native_teacher_control'] == 'off', 'Teacher unexpectedly enabled')
    counts, duration_counts, gaps, crossed = Counter(), Counter(), [], []
    for episode in run['episodes']:
        trace = audit.episode_trace(run, episode['episode'])
        counts['activations'] += len(trace['activations'])
        counts['window_slots'] += trace['total_window_slots']
        counts['candidate_command_rejections'] += len(trace['execution_failures'])
        native_starts = {e['step'] for e in run['events']
                         if e['event'] == 'skill_started' and e.get('episode') == episode['episode']}
        last = None
        for aid, entries in trace['activations'].items():
            duration_counts[str(len(entries))] += 1
            if last is not None:
                gap = entries[0][0] - last - 1
                require(gap >= 2, 'Insufficient unmodified BASE steps')
                gaps.append(gap)
            last = entries[-1][0]
            for step, window in entries:
                counts['changed_action_steps'] += bool(window['changed_units'])
                counts['changed_commands'] += len(window['changed_units'])
            crossing = sorted(s for s in native_starts if entries[0][0] < s <= entries[-1][0])
            if crossing:
                crossed.append({'episode': episode['episode'], 'activation_id': aid, 'native_start_steps': crossing})
            end = trace['window_ends'].get(aid, {})
            counts['cooldown_restart_proxies'] += bool(end.get('facts', {}).get('shot_proxy'))
    return {'split': stage, 'arm': arm, 'completed': count, 'wins': run['summary']['outcomes']['win'],
            'outcomes': run['summary']['outcomes'], 'win_rate': run['summary']['win_rate'],
            'replays': len(list((path / 'replays').glob('*.SC2Replay'))),
            'run_sha256': sha(path / 'run.json'), 'summary_sha256': sha(path / 'summary.json'),
            'episodes_sha256': sha(path / 'episodes.json'), 'events_sha256': sha(path / 'events.jsonl'),
            'window_audit': dict(counts), 'actual_slots_per_activation': dict(duration_counts),
            'min_actual_base_gap': min(gaps) if gaps else None, 'native_boundaries_crossed': crossed,
            'log': check_log(study, stage, arm, run)}


def stage_audit(study, stage, arms, count, protocol):
    preflight(study, stage, arms, count)
    runs = [inspect_run(study, stage, arm, count, protocol) for arm in arms]
    comparisons = {}
    if stage == 'smoke':
        result = audit.compare(study / stage / 'plain', study / stage / 'base', identity=True)
        require(result == read(study / 'smoke_identity.json'), 'Stored smoke identity does not reproduce')
        comparisons['smoke_identity.json'] = result
    for arm in arms:
        if arm in ('plain', 'base'):
            continue
        result = audit.compare(study / stage / 'base', study / stage / arm)
        name = f'{stage}_{arm}_comparison.json'
        require(result == read(study / name), f'Stored comparison does not reproduce: {name}')
        comparisons[name] = result
    return runs, comparisons


def selection_audit(study, protocol, comparisons):
    selection = read(study / 'selection.json')
    require(selection['protocol_sha256'] == sha(study / 'protocol.json'), 'Selection protocol mismatch')
    require(selection['selection_sha256'] == audit._core.digest(
        {k: v for k, v in selection.items() if k != 'selection_sha256'}), 'Selection self-digest')
    order = protocol['candidate_order']
    summaries = {cid: comparisons[f'screen_{cid}_comparison.json']['summary'] for cid in order}
    require(selection['summaries'] == summaries, 'Selection summaries differ from audited screen')
    for cid in order:
        require(selection['comparison_sha256'][cid] == sha(study / f'screen_{cid}_comparison.json'),
                'Screen comparison changed after selection')
    ranked = sorted((c for c in order if summaries[c]['net_wins'] >= protocol['screen']['net_wins_min']),
                    key=lambda c: (-summaries[c]['net_wins'], summaries[c]['lost_wins'], order.index(c)))
    require(selection['ranking'] == ranked and selection['selected'] == (ranked[0] if ranked else None),
            'Selection does not follow frozen ranking')
    expected = 'selected_for_independent_confirmation' if ranked else 'no_candidate_meets_screen_gate'
    require(selection['status'] == expected, 'Selection status')
    return selection


def confirmation_audit(study, protocol, selection, comparisons):
    cid = selection['selected']
    if cid is None:
        require(not (study / 'confirmation').exists(), 'Confirmation run exists despite failed screen gate')
        require(not list((study / 'logs').glob('confirmation_*')), 'Unexpected confirmation log')
        require(not list(study.glob('confirmation_*_comparison.json')) and
                not (study / 'confirmation_decision.json').exists(), 'Unexpected confirmation outcome artifact')
        return [], {}, {'selected_candidate': None, 'status': 'STOPPED_AT_SCREEN',
                        'reason': 'No candidate reached the predeclared screening net-win threshold of 2.',
                        'confirmation_status': 'NOT_RUN', 'repeated_positive_gate': False,
                        'stronger_confirmed_gain_gate': False}
    runs, added = stage_audit(study, 'confirmation', ['base', cid], 48, protocol)
    screen = comparisons[f'screen_{cid}_comparison.json']['summary']
    confirm = added[f'confirmation_{cid}_comparison.json']['summary']
    good, bad = confirm['gained_wins'], confirm['lost_wins']
    discordant = good + bad
    probability = sum(math.comb(discordant, i) for i in range(good, discordant + 1)) / 2 ** discordant
    require(confirm['net_wins'] == good - bad, 'Confirmation arithmetic')
    require(probability == confirm['exact_mcnemar_one_sided_gain_p'], 'Confirmation exact p mismatch')
    checks = {'screen_net_at_least_2': screen['net_wins'] >= 2,
              'confirmation_net_at_least_2': confirm['net_wins'] >= 2,
              'combined_net_at_least_6': screen['net_wins'] + confirm['net_wins'] >= 6,
              'no_execution_failures': screen['execution_failure_games'] == confirm['execution_failure_games'] == 0}
    repeated, stronger = all(checks.values()), all(checks.values()) and probability <= .05
    expected_status = ('confirmed_positive_on_this_distribution' if stronger else
                       'repeated_positive_exploratory' if repeated else 'not_admitted')
    decision = read(study / 'confirmation_decision.json')
    expected = {'candidate_id': cid, 'checks': checks, 'repeated_positive_gate': repeated,
                'confirmation_one_sided_exact_p': probability, 'stronger_confirmed_gain_gate': stronger,
                'status': expected_status, 'training_started': False, 'default_policy_replaced': False,
                'protocol_sha256': sha(study / 'protocol.json')}
    require(decision == expected, 'Confirmation decision differs from independent recomputation')
    if not repeated:
        reason = 'Independent confirmation did not pass: ' + ', '.join(k for k, v in checks.items() if not v) + '.'
    elif not stronger:
        reason = 'Repeated positive point estimates passed; confirmation-only exact p exceeded .05.'
    else:
        reason = 'Screen and independent confirmation passed all fixed gates, including confirmation-only exact p <= .05.'
    return runs, added, {'selected_candidate': cid, 'status': expected_status, 'reason': reason,
                        'confirmation_status': 'COMPLETE', **expected}


def manifest_audit(study, protocol):
    manifests, current_groups, current_seeds = {}, set(), set()
    for split, info in protocol['splits'].items():
        path = study / f'{split}.json'
        manifest = read(path)
        require(manifest['sha256'] == info['sha256'] and
                audit._core.digest({k: v for k, v in manifest.items() if k != 'sha256'}) == manifest['sha256'],
                f'{split}: frozen manifest hash')
        require(len(manifest['episodes']) == info['count'], f'{split}: manifest count')
        groups = {e['sha256'] for e in manifest['episodes']}
        seeds = {e['sc2_seed'] for e in manifest['episodes']}
        require(len(groups) == len(seeds) == info['count'], f'{split}: duplicate groups/seeds')
        require(not groups & current_groups and not seeds & current_seeds, 'Current split overlap')
        current_groups |= groups
        current_seeds |= seeds
        manifests[split] = {'scenarios': info['count'], 'manifest_sha256': manifest['sha256'], 'file_sha256': sha(path)}
    previous_files, previous_groups, previous_seeds = [], set(), set()
    for name in ('pilot_v1_20261108', 'pilot_v2_20261108', 'round2_v1_20261108'):
        for path in sorted((study.parent / name).glob('*.json')):
            data = read(path)
            if isinstance(data, dict) and data.get('version') == 1 and 'env_args' in data and 'episodes' in data:
                previous_files.append(str(path.relative_to(ROOT)))
                previous_groups.update(e['sha256'] for e in data['episodes'])
                previous_seeds.update(e['sc2_seed'] for e in data['episodes'])
    require(not current_groups & previous_groups and not current_seeds & previous_seeds, 'Overlap with prior/reserved scenes')
    return {'current_manifests': manifests, 'current_split_group_overlap': False, 'current_split_seed_overlap': False,
            'prior_manifest_files_including_reserved': previous_files, 'prior_group_overlap': False,
            'prior_seed_overlap': False, 'reserved_data_use': 'Manifest identities only; no unopened outcomes used.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=DEFAULT_STUDY)
    parser.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args()
    study = args.study.resolve()
    require(study.parents[2] == ROOT, 'Study must belong to this RSI-STAR workspace')
    protocol = read(study / 'protocol.json')
    source_checks = source_audit(study, protocol)
    order = protocol['candidate_order']
    runs, comparisons = stage_audit(study, 'smoke', ['plain', 'base', *order], 2, protocol)
    if args.smoke_only:
        print(json.dumps({'status': 'PASS_SMOKE_ONLY', 'games': sum(r['completed'] for r in runs),
                          'comparisons': len(comparisons), 'source_count': source_checks['source_count'],
                          'wrote_final_audit': False}))
        return
    require(not (study / 'final_audit.json').exists(), 'final_audit.json already exists; refusing to overwrite')
    added_runs, added_comparisons = stage_audit(study, 'screen', ['base', *order], 32, protocol)
    runs += added_runs
    comparisons.update(added_comparisons)
    selection = selection_audit(study, protocol, comparisons)
    confirmation_runs, confirmation_comparisons, gate = confirmation_audit(study, protocol, selection, comparisons)
    runs += confirmation_runs
    comparisons.update(confirmation_comparisons)
    expected_games = 234 if selection['selected'] is not None else 138
    require(sum(r['completed'] for r in runs) == sum(r['replays'] for r in runs) == expected_games,
            'Total actual game/replay count')
    expected_paths = {study / r['split'] / r['arm'] / 'run.json' for r in runs}
    require(set(study.glob('*/*/run.json')) == expected_paths, 'Unexpected experiment runs')
    require(not (study / 'model').exists() and not (study / 'training').exists(), 'Unexpected training/model directory')
    stage_exits = read(study / 'stage_exits.json')
    required_stages = ['smoke', 'screen'] + (['confirmation'] if confirmation_runs else [])
    require(all(stage_exits['stages'][stage]['exit_code'] == 0 for stage in required_stages),
            'Observed stage exit was nonzero or missing')
    if not confirmation_runs:
        require(stage_exits['confirmation']['status'] == 'not_started_screen_gate_failed',
                'Confirmation exit record conflicts with stop gate')
    process = subprocess.run(['pgrep', '-x', 'SC2_x64'], capture_output=True, text=True)
    require(process.returncode == 1, 'SC2 process remains, or pgrep failed; wait before final audit')
    scene_checks = manifest_audit(study, protocol)
    require(all(sha(ROOT / rel) == value for rel, value in protocol['source_hashes'].items()),
            'Sources changed during audit')
    names = ['protocol.json', 'selection.json', 'offline_coverage.json', 'stage_exits.json', *comparisons]
    for name in ('confirmation_decision.json', 'candidate_specs.json', 'rsi_diagnostics.json'):
        if (study / name).exists():
            names.append(name)
    result = {'status': 'PASS_PROTOCOL_STOP' if selection['selected'] is None else 'PASS_COMPLETED_CONFIRMATION',
              'audited_at_utc': datetime.now(timezone.utc).isoformat(), 'study': str(study),
              'audit_script_sha256': sha(Path(__file__)), 'protocol_sha256': sha(study / 'protocol.json'),
              'actual_total_games': expected_games, 'total_nonempty_replays': expected_games,
              'stage_games': {'smoke': 10, 'screen': 128, 'confirmation': 96 if confirmation_runs else 0},
              'runs': runs, 'source_checks': source_checks, 'manifest_checks': scene_checks,
              'plain_base_complete_trace_identity': True, 'stored_comparisons_exactly_reproduced': len(comparisons),
              'comparisons': {name: {'n_pairs': value['n_pairs'], 'summary': value['summary']}
                              for name, value in comparisons.items()},
              'selection': selection, 'candidate_gate': gate, 'candidate_gate_reason': gate['reason'],
              'screen_candidate_decisions': {
                  cid: {'base_wins': comparisons[f'screen_{cid}_comparison.json']['summary']['base_wins'],
                        'candidate_wins': comparisons[f'screen_{cid}_comparison.json']['summary']['other_wins'],
                        'gained_wins': comparisons[f'screen_{cid}_comparison.json']['summary']['gained_wins'],
                        'lost_wins': comparisons[f'screen_{cid}_comparison.json']['summary']['lost_wins'],
                        'net_wins': comparisons[f'screen_{cid}_comparison.json']['summary']['net_wins'],
                        'screen_qualified': comparisons[f'screen_{cid}_comparison.json']['summary']['net_wins'] >= 2}
                  for cid in order},
              'observed_stage_exits': stage_exits,
              'native_shutdown_log_gaps': [
                  {'split': r['split'], 'arm': r['arm'],
                   'episodes': r['log']['missing_normal_shutdown_log_episodes']}
                  for r in runs if r['log']['missing_normal_shutdown_log_episodes']],
              'confirmation': {'status': 'COMPLETE' if confirmation_runs else 'NOT_RUN',
                               'planned_scenarios': 48, 'planned_games': 96,
                               'actual_games': 96 if confirmation_runs else 0},
              'training': {'status': 'NOT_RUN', 'invocation_tree_trained': False, 'model_exists': False},
              'default_policy_replaced': False,
              'default_policy_evidence': 'Original formal frozen policy sources remain unchanged; experiment uses isolated runtime.',
              'sc2_process_residue': False, 'pgrep_exit_code': process.returncode,
              'artifacts_sha256': {name: sha(study / name) for name in names},
              'limitations': [
                  'Candidate comparisons share 32 screening BASE scenes; three arms do not create 96 independent BASE scenes.',
                  'One terminal ITT label per scene measures enabling the whole repeated package, not each invocation separately.',
                  'Only the first-intervention observed prefix is matched; no claim of SC2 hidden-state restoration.',
                  'Subsequent local BASE previews use the candidate arm\'s actual state and committed history.',
                  'Cooldown restart is a firing proxy, not hit/kill/damage attribution; predicted damage budgets are not measured damage.',
                  'Window slots can contain actions identical to the BASE preview; actual slots and changed steps are separate counts.',
                  'Zero win discordance does not prove zero population effect; degenerate paired bootstrap is omitted.',
                  'No calling-tree training, default-policy deployment, or cross-map/race/scale generalization evidence.'
              ]}
    with (study / 'final_audit.json').open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'written': str(study / 'final_audit.json'), 'status': result['status'],
                      'games': expected_games, 'selected': selection['selected'],
                      'candidate_gate': gate['status'], 'training_started': False}))


if __name__ == '__main__':
    main()
