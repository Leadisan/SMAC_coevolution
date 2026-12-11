"""Posthoc description of completed round3 comparisons; never selects a policy.

Only explicitly requested stages with existing comparison artifacts are read.
The root confirmation manifest is never opened. Default output is exclusive.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path


STAGES = ('smoke', 'screen', 'confirmation')
CANDIDATES = ('cooldown_kite', 'shot_commit', 'precision_volley')
DEFAULT_STUDY = Path(__file__).resolve().parents[1]
ROOT = DEFAULT_STUDY.parents[2]


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_auditor(protocol):
    path = ROOT / 'skill_evolution/round3/audit.py'
    for rel in ('skill_evolution/round3/audit.py', 'skill_evolution/round2/audit.py'):
        require(sha(ROOT / rel) == protocol['source_hashes'][rel], f'auditor source mismatch: {rel}')
    spec = importlib.util.spec_from_file_location('_posthoc_round3_audit', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compact_facts(facts):
    result = {key: value for key, value in facts.items() if key != 'damage_model'}
    model = facts.get('damage_model')
    if model:
        pairs = model.get('pairs', {})
        statuses = Counter(row.get('status', 'unknown') for targets in pairs.values() for row in targets.values())
        result['damage_model_summary'] = {
            'version': model.get('version'), 'budget_uses': model.get('budget_uses'),
            'pair_count': sum(len(rows) for rows in pairs.values()), 'status_counts': dict(statuses),
            'selected_target_estimates': {
                actor: pairs.get(actor, {}).get(target)
                for actor, target in facts.get('target_assignments', {}).items()},
            'omission': 'Full unselected attacker-target matrices remain in events.jsonl.'}
    return result


def terminal(record):
    return {key: record.get(key) for key in ('outcome', 'reward', 'steps', 'enemy_elimination_fraction',
                                            'allied_survival_fraction', 'replay')}


def activation_records(trace):
    result = []
    for aid, entries in trace['activations'].items():
        first_step, first = entries[0]
        end = trace['window_ends'].get(aid)
        if end is None:
            end = {'activation_id': aid, 'step': entries[-1][0], 'reason': 'episode_terminal',
                   'marker_source': 'synthesized_from_audited_terminal_slot'}
        else:
            end = {**end, 'marker_source': 'recorded_round3_router.window_end'}
        if 'facts' in end:
            end['facts'] = compact_facts(end['facts'])
        crossings, slots = [], []
        previous_start = None
        for step, window in entries:
            decision = trace['decisions'][step]
            native_start = decision.get('skill_start_step')
            if previous_start is not None and native_start != previous_start:
                crossings.append({'step': step, 'previous_skill_start_loop': previous_start,
                                  'new_skill_start_loop': native_start,
                                  'native_skill_step': decision.get('skill_step')})
            previous_start = native_start
            slots.append({
                'step': step, 'game_loop': decision['game_loop'], 'slot': window['slot'],
                'native_skill_start_loop': native_start, 'native_skill_step': decision.get('skill_step'),
                'native_termination_reason': decision.get('termination_reason'),
                'baseline_actions_on_visited_state': window['baseline_actions'],
                'selected_actions': window['selected_actions'], 'changed_units': window['changed_units'],
                'execution_facts': compact_facts(window['execution_facts'])})
        cid = first['candidate_id']
        proposal = trace['proposals'][first_step][cid]
        result.append({
            'activation_id': aid, 'candidate_id': cid, 'first_step': first_step,
            'last_slot_step': entries[-1][0], 'controlled_units': first['controlled_units'],
            'onset_features': proposal['features'], 'onset_facts': compact_facts(proposal['facts']),
            'window_slots': len(entries), 'changed_slots': sum(bool(w['changed_units']) for _, w in entries),
            'changed_unit_steps': sum(len(w['changed_units']) for _, w in entries),
            'unchanged_active_slots': sum(not w['changed_units'] for _, w in entries),
            'native_boundary_crossings': crossings, 'crosses_native_boundary': bool(crossings),
            'slots': slots, 'end': end,
            'cooldown_restart_proxy_end': end['reason'] == 'observed_cooldown_restart'
                or bool(end.get('facts', {}).get('shot_proxy')),
            'slot_cap_end': end['reason'] == 'round3_slot_cap'})
    return result


def trace_window(trace, onset, controlled):
    result = []
    for relative in range(-1, 5):
        step = onset + relative
        payload = trace['observations'].get(step)
        if payload is None:
            result.append({'relative_step': relative, 'step': step,
                           'status': 'before_episode' if step < 0 else 'after_episode'})
            continue
        state, decision, event = payload['state'], trace['decisions'][step], trace['steps'][step]
        allies = state['allies']
        router = trace['routers'][step]
        window = router['window']
        result.append({
            'relative_step': relative, 'step': step, 'status': 'observed', 'game_loop': state['game_loop'],
            'allied_alive': sum(bool(u['alive']) for u in allies.values()),
            'allied_effective_hp': sum(u['effective_health'] for u in allies.values()),
            'initial_controlled_units': {
                actor: {key: allies[actor].get(key) for key in
                        ('type', 'alive', 'effective_health', 'weapon_cooldown_loops', 'position')}
                for actor in controlled if actor in allies},
            'visible_enemy_hp': {e: u['effective_health'] for e, u in state['visible_enemies'].items()},
            'actions': event['actions'],
            'actual_target_assignments': decision.get('attack_assignments', decision.get('target_assignments', {})),
            'native_skill_start_loop': decision.get('skill_start_step'), 'native_skill_step': decision.get('skill_step'),
            'same_state_baseline_preview_actions': window['baseline_actions'] if window else None,
            'activation_id': window['activation_id'] if window else None,
            'slot': window['slot'] if window else None,
            'changed_units': window['changed_units'] if window else [],
            'submissions': {a: f['submission'] for a, f in event['feedback']['actors'].items()}})
    return result


def summarize_comparison(path, protocol, protocol_sha, auditor, script_sha):
    stored = read(path)
    require(stored['status'] == 'complete' and stored['protocol_sha256'] == protocol_sha,
            f'incomplete or foreign comparison: {path.name}')
    fresh = auditor.compare(stored['base'], stored['other'])
    require(digest(stored) == digest(fresh), f're-audit disagrees with stored comparison: {path.name}')
    base, other = auditor.load_run(stored['base']), auditor.load_run(stored['other'])
    cid, stage = stored['candidate_id'], other['run']['round3_experiment']['split']
    input_paths = [path] + [Path(run['path']) / name for run in (base, other)
                           for name in ('run.json', 'summary.json', 'manifest.json', 'episodes.json', 'events.jsonl')]
    input_hashes = {str(p): sha(p) for p in input_paths}
    provenance = {
        'script_sha256': script_sha, 'protocol_sha256': protocol_sha,
        'frozen_source_hashes_sha256': digest(protocol['source_hashes']),
        'comparison_sha256': input_hashes[str(path)],
        'base_events_sha256': input_hashes[str(Path(base['path']) / 'events.jsonl')],
        'candidate_events_sha256': input_hashes[str(Path(other['path']) / 'events.jsonl')]}
    totals = Counter()
    end_reasons = Counter()
    episodes, cases = [], []
    for pair in stored['pairs']:
        ep = pair['episode']
        bt, ct = auditor.episode_trace(base, ep), auditor.episode_trace(other, ep)
        acts = activation_records(ct)
        dose = {
            'activations': len(acts), 'window_slots': sum(a['window_slots'] for a in acts),
            'changed_slots': sum(a['changed_slots'] for a in acts),
            'changed_unit_steps': sum(a['changed_unit_steps'] for a in acts),
            'unchanged_active_slots': sum(a['unchanged_active_slots'] for a in acts),
            'activations_crossing_native_boundary': sum(a['crosses_native_boundary'] for a in acts),
            'native_boundary_crossings': sum(len(a['native_boundary_crossings']) for a in acts),
            'cooldown_restart_proxy_ends': sum(a['cooldown_restart_proxy_end'] for a in acts),
            'slot_cap_ends': sum(a['slot_cap_end'] for a in acts)}
        totals.update(dose)
        end_reasons.update(a['end']['reason'] for a in acts)
        br, cr = base['episodes'][ep - 1], other['episodes'][ep - 1]
        require(dose['activations'] == pair['activation_count'] and dose['window_slots'] == pair['window_slots'],
                'activation or slot accounting mismatch')
        episodes.append({**pair, **dose, 'end_reasons': [a['end']['reason'] for a in acts],
                         'base_terminal': terminal(br), 'candidate_terminal': terminal(cr)})
        if pair['delta_win']:
            require(acts, 'changed win without activation')
            first = acts[0]
            cases.append({
                'split': stage, 'candidate_id': cid, 'case_kind': 'gained_win' if pair['delta_win'] > 0 else 'lost_win',
                'episode': ep, 'group_id': pair['group_id'],
                'sc2_seed': base['manifest']['episodes'][ep - 1]['sc2_seed'],
                'delta_win': pair['delta_win'], 'delta_reward': pair['delta_reward'],
                'label_scope': 'entire bounded package in one scenario; not an individual activation effect',
                'first_onset_step': first['first_step'], 'provenance': provenance,
                'base_terminal': terminal(br), 'candidate_terminal': terminal(cr),
                'execution_failures': pair['execution_failures'], 'dosage': dose,
                'all_activations': acts,
                'base_trace': trace_window(bt, first['first_step'], first['controlled_units']),
                'candidate_trace': trace_window(ct, first['first_step'], first['controlled_units'])})
    require(totals['activations'] == stored['summary']['total_activations'] and
            totals['window_slots'] == stored['summary']['total_window_slots'], 'comparison dosage mismatch')
    require(all(sha(p) == h for p, h in input_hashes.items()), 'completed artifacts changed during extraction')
    return {'split': stage, 'candidate_id': cid, 'comparison': str(path), 'provenance': provenance,
            'input_sha256': input_hashes, 'comparison_reaudited': True, 'summary': stored['summary'],
            'dosage': dict(totals), 'end_reason_counts': dict(end_reasons),
            'coverage': {'n_pairs': len(episodes), 'episodes_with_activations': sum(e['activations'] > 0 for e in episodes),
                         'no_opportunity_episodes': [e['episode'] for e in episodes if not e['opportunity']],
                         'no_activation_episodes': [e['episode'] for e in episodes if not e['activations']],
                         'whole_episode_noop_identity_audited': True},
            'all_pairs': episodes, 'win_changed_cases': cases}


def build(study, stages):
    study = Path(study).resolve()
    protocol_path = study / 'protocol.json'
    protocol, protocol_sha, script_sha = read(protocol_path), sha(protocol_path), sha(__file__)
    for rel, expected in protocol['source_hashes'].items():
        require(sha(ROOT / rel) == expected, f'frozen source changed: {rel}')
    auditor = load_auditor(protocol)
    sections, availability = [], {}
    for stage in STAGES:
        if stage not in stages:
            availability[stage] = {'status': 'not_requested_not_inspected'}
            continue
        paths = [study / f'{stage}_{cid}_comparison.json' for cid in CANDIDATES]
        existing = [p for p in paths if p.is_file()]
        availability[stage] = {'status': 'completed_comparisons_available' if existing else 'no_completed_comparison',
                               'comparison_files': [p.name for p in existing]}
        # Opening only run manifests named by completed comparison artifacts
        # prevents reading a reserved root confirmation.json or future outcomes.
        for path in existing:
            sections.append(summarize_comparison(path, protocol, protocol_sha, auditor, script_sha))
    require(sha(__file__) == script_sha and sha(protocol_path) == protocol_sha,
            'script/protocol changed during extraction')
    return {
        'version': 1, 'status': 'complete' if sections else 'no_completed_comparisons',
        'analysis_kind': 'posthoc_descriptive_RSI_not_candidate_selection',
        'study': str(study), 'script': str(Path(__file__).resolve()), 'script_sha256': script_sha,
        'protocol_sha256': protocol_sha, 'frozen_source_hashes': protocol['source_hashes'],
        'frozen_sources_verified': True, 'requested_stages': list(stages), 'availability': availability,
        'semantics': {
            'primary_metric': 'Paired complete-game win difference; reward/elimination/steps are descriptive diagnostics.',
            'causal_unit': 'One bounded candidate package per scenario; later activations are not independent randomized labels.',
            'matching': 'Observed/action/memory prefix matched before first intervention; later paths diverge.',
            'preview': 'Later baseline previews use the visited candidate state; they are not the separately executed BASE trajectory.',
            'boundary_crossings': 'Consecutive controlled slots in one activation whose native skill_start_step changes.',
            'shot_proxy': 'Observed cooldown restart only; does not establish a hit or assign damage to one actor.',
            'visibility': 'Missing enemy observations mean unknown, not dead; only supplied team-visible HP is reported.',
            'noops': 'Unchanged active slots are counted separately from no-activation episodes and neutral terminal outcomes.',
            'source': 'This script is posthoc analysis outside the frozen execution source set and cannot alter selection or gates.',
            'confirmation': 'Only completed requested comparisons are opened; the root reserved confirmation manifest is not read.'},
        'comparisons': sections,
        'total_win_changed_case_records': sum(len(s['win_changed_cases']) for s in sections)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=DEFAULT_STUDY)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--splits', nargs='+', choices=STAGES, default=list(STAGES))
    args = parser.parse_args()
    output = args.output.resolve() if args.output else args.study.resolve() / 'rsi_diagnostics.json'
    if output.exists():
        raise FileExistsError(output)
    report = build(args.study, tuple(dict.fromkeys(args.splits)))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'output': str(output), 'comparisons': len(report['comparisons']),
                      'win_changed_cases': report['total_win_changed_case_records']}))


if __name__ == '__main__':
    main()
