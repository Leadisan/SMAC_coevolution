"""Frozen descriptive RSI extraction; no fitting, policy changes or SC2 calls.

Run after the intended comparisons finish. Existing comparisons are re-audited,
and the output is created exclusively so an earlier report is never replaced.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import compare, digest, read, require


SPLITS = ('screen', 'replication', 'final')
BINS = {
    'affected_hp_min': (('<=0.3', .3), ('(0.3,0.6]', .6), ('>0.6', None)),
    'cooldown_windows_mean': (('<=1', 1), ('(1,2]', 2), ('>2', None)),
    'threat_reduction_mean': (('<=0', 0), ('(0,1]', 1), ('>1', None)),
    'is_stalker_fraction': (('all_stalker', None), ('other_composition', None)),
}
CROSS_ARM_CONTRASTS = (
    ('local2', 'local1'), ('global2', 'global1'),
    ('local1', 'global1'), ('local2', 'global2'),
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def count_pairs(pairs):
    n = len(pairs)
    gain = sum(p['delta_win'] > 0 for p in pairs)
    harm = sum(p['delta_win'] < 0 for p in pairs)
    return {'n_pairs': n, 'selected_games': sum(p.get('selected_candidate', True) for p in pairs),
            'gained_wins': gain, 'lost_wins': harm, 'net_wins': gain - harm,
            'paired_win_difference': (gain - harm) / n if n else None}


def classify(features, name):
    if (name not in features or features.get(name + '_missing_fraction', 1) > 0):
        return 'missing'
    value = features[name]
    if name == 'is_stalker_fraction':
        return 'all_stalker' if value == 1 else 'other_composition'
    return next(label for label, upper in BINS[name] if upper is None or value <= upper)


def unit_view(unit):
    maximum = (unit.get('max_health', 0) or 0) + (unit.get('max_shield', 0) or 0)
    health = unit.get('effective_health')
    return {'type': unit.get('type'), 'alive': unit.get('alive'), 'effective_hp': health,
            'max_effective_hp': maximum or None,
            'hp_fraction': health / maximum if health is not None and maximum else None,
            'cooldown_loops': unit.get('weapon_cooldown_loops'),
            'recent_health_loss': unit.get('health_lost_since_previous_decision'),
            'recent_shield_loss': unit.get('shield_lost_since_previous_decision')}


def onset_units(payload, decision, opportunity, candidate_id):
    state = payload['state']
    actions = opportunity['candidates'][candidate_id]['actions']
    assignments = decision.get('attack_assignments', {})
    budget = decision.get('predicted_damage') or {}
    result = {}
    for actor in opportunity['controlled_units']:
        action = actions[int(actor[1:])]
        target = f'e{action - 6}' if action >= 6 else None
        relation = state.get('relations', {}).get(actor, {}).get(target, {})
        enemy = state.get('visible_enemies', {}).get(target, {})
        movement = decision.get('movement_diagnostics', {}).get(actor, {})
        before, after = movement.get('standing_threat_count'), movement.get('selected_threat_count')
        result[actor] = {
            **unit_view(state.get('allies', {}).get(actor, {})),
            'step_mul': state.get('step_mul'), 'candidate_action': action,
            'candidate_target': target, 'candidate_target_distance': relation.get('distance'),
            'candidate_target_in_native_range': relation.get('in_weapon_range'),
            'candidate_target_hp': enemy.get('effective_health'),
            'standing_threat_count': before, 'retreat_endpoint_threat_count': after,
            'raw_threat_reduction': before - after if before is not None and after is not None else None,
            'retreat_proposed_action': movement.get('proposed_action', movement.get('selected_action')),
            'movement_score_improvement': movement.get('improvement'),
            'existing_target_attackers': [a for a, t in assignments.items() if t == target],
            'existing_predicted_damage': budget.get(target),
        }
    return result


def scan_run(path):
    """Keep six compact frames per opportunity, not full observations/logs."""
    path = Path(path)
    episodes = {r['episode']: {'record': r, 'onset': None, 'opportunity': None,
                              'frames': {}, 'windows': [], 'onset_units': {}}
                for r in read(path / 'episodes.json')}
    current = None
    with (path / 'events.jsonl').open() as stream:
        for line in stream:
            event = json.loads(line)
            ep = event.get('episode')
            if ep not in episodes or 'step' not in event:
                continue
            kind, entry = event['event'], episodes[ep]
            step = event['step'] - (1 if kind == 'step' else 0)
            if kind == 'skill_observation':
                payload = event['payload']
                current = (ep, step, payload)
                if entry['onset'] is None:
                    entry['frames'] = {s: f for s, f in entry['frames'].items() if s >= step - 1}
                if entry['onset'] is not None and step > entry['onset'] + 4:
                    continue
                state = payload['state']
                allies = state.get('allies', {})
                entry['frames'][step] = {
                    'step': step, 'game_loop': state.get('game_loop'),
                    'allies': {a: unit_view(u) for a, u in allies.items()},
                    'allied_alive': sum(bool(u.get('alive')) for u in allies.values()) if allies else None,
                    'allied_effective_hp': sum(u.get('effective_health', 0) for u in allies.values())
                    if allies else None,
                }
            elif kind == 'skill_step':
                router = event.get('round2_router') or {}
                opportunity, window = router.get('opportunity'), router.get('window')
                if opportunity is not None:
                    require(entry['onset'] is None, 'diagnostic: duplicate opportunity')
                    require(current is not None and current[:2] == (ep, step), 'diagnostic: observation order')
                    entry['onset'], entry['opportunity'] = step, opportunity
                    entry['onset_units'] = {cid: onset_units(current[2], event, opportunity, cid)
                                             for cid in opportunity['candidates']}
                if window is not None:
                    anchors = set(window['controlled_units'])
                    changed = [f'u{i}' for i, (a, b) in enumerate(zip(
                        window['baseline_actions'], window['selected_actions'])) if a != b]
                    entry['windows'].append({**window, 'step': step, 'actual_changed_units': changed,
                        'changed_outside_anchor_units': sorted(set(changed) - anchors),
                        'termination_reason': event.get('termination_reason')})
                if step in entry['frames']:
                    entry['frames'][step].update(
                        skill=event.get('skill'), termination_reason=event.get('termination_reason'),
                        target_assignments=event.get('attack_assignments', event.get('target_assignments', {})),
                        same_state_preview_actions=window['baseline_actions'] if window else None)
            elif kind == 'step' and step in entry['frames']:
                entry['frames'][step].update(actions=event['actions'], terminated=event['terminated'],
                    submissions={a: f.get('submission') for a, f in event['feedback']['actors'].items()})
    for entry in episodes.values():
        if entry['onset'] is None:
            entry['frames'] = {}
    return episodes


def short_trace(entry, onset):
    frames = []
    anchors = (entry['opportunity'] or {}).get('controlled_units', [])
    for relative in range(-1, 5):
        step = onset + relative
        frame = entry['frames'].get(step)
        if frame is None:
            status = 'before_episode' if step < 0 else 'after_episode' if step >= entry['record']['steps'] else 'missing'
            frames.append({'relative_step': relative, 'status': status})
        else:
            frames.append({'relative_step': relative, 'status': 'observed',
                           **{k: v for k, v in frame.items() if k != 'allies'},
                           'anchor_units': {a: frame['allies'].get(a) for a in anchors}})
    return frames


def bin_tables(comparison, base):
    result = {}
    cid = comparison['candidate_id']
    for name, intervals in BINS.items():
        groups = {label: [] for label, _ in intervals}
        groups.update(missing=[], no_opportunity=[])
        for pair in comparison['pairs']:
            opportunity = base[pair['episode']]['opportunity']
            label = classify(opportunity['candidates'][cid]['features'], name) if opportunity else 'no_opportunity'
            groups[label].append(pair)
        result[name] = {label: count_pairs(rows) for label, rows in groups.items()}
    return result


def case_record(comparison, pair, base, other, spec):
    ep, cid = pair['episode'], comparison['candidate_id']
    b, c = base[ep], other[ep]
    opportunity, onset = b['opportunity'], b['onset']
    require(opportunity is not None and onset is not None, 'diagnostic: outcome change without opportunity')
    windows = c['windows']
    first, last = windows[0], windows[-1]
    if last['termination_reason'] is not None:
        end = last['termination_reason']
    elif c['frames'][last['step']].get('terminated'):
        end = 'episode_terminal'
    else:
        end = 'declared_duration_reached'
    features = opportunity['candidates'][cid]['features']
    return {**pair, 'candidate_id': cid, **spec, 'opportunity_step': onset,
            'opportunity_game_loop': b['frames'][onset]['game_loop'],
            'anchor_units': opportunity['controlled_units'], 'features': features,
            'feature_missing_fields': [k for k, v in features.items() if k.endswith('_missing_fraction') and v > 0],
            'onset_units': b['onset_units'][cid],
            'first_changed_units': first['actual_changed_units'],
            'first_changed_outside_anchor_units': first['changed_outside_anchor_units'],
            'window_slots': len(windows),
            'changed_slots': sum(bool(w['actual_changed_units']) for w in windows),
            'changed_unit_steps': sum(len(w['actual_changed_units']) for w in windows),
            'changed_outside_anchor_unit_steps': sum(len(w['changed_outside_anchor_units']) for w in windows),
            'window_end_reason': end, 'windows': windows,
            'base_replay': b['record']['replay'], 'candidate_replay': c['record']['replay'],
            'base_trace': short_trace(b, onset), 'candidate_trace': short_trace(c, onset)}


def cross_arm(comparisons):
    results = []
    for a, b in CROSS_ARM_CONTRASTS:
        if a not in comparisons or b not in comparisons:
            results.append({'contrast': f'{a}_minus_{b}', 'status': 'missing_comparison'})
            continue
        left = {r['group_id']: r for r in comparisons[a]['pairs']}
        right = {r['group_id']: r for r in comparisons[b]['pairs']}
        require(left.keys() == right.keys(), 'screen cross-arm scenario mismatch')
        rows = [{'group_id': gid, 'episode': l['episode'], 'left_outcome': l['other'],
                 'right_outcome': right[gid]['other'],
                 'delta_win': int(l['other'] == 'win') - int(right[gid]['other'] == 'win')}
                for gid, l in left.items()]
        results.append({'contrast': f'{a}_minus_{b}', 'status': 'complete',
                        'summary': count_pairs(rows), 'discordant_pairs': [r for r in rows if r['delta_win']]})
    return results


def build(study):
    study = Path(study).resolve()
    protocol_path = study / 'protocol.json'
    protocol, protocol_hash = read(protocol_path), sha(protocol_path)
    scans, sections, screen = {}, [], {}
    availability = {s: [] for s in SPLITS}
    for split in SPLITS:
        for path in sorted(study.glob(f'{split}_*_comparison.json')):
            stored = read(path)
            require(stored['status'] == 'complete' and stored['protocol_sha256'] == protocol_hash,
                    f'diagnostic: stale/incomplete comparison {path.name}')
            fresh = compare(stored['base'], stored['other'])
            require(digest(stored) == digest(fresh), f'diagnostic: comparison changed {path.name}')
            arm = path.name[len(split) + 1:-len('_comparison.json')]
            availability[split].append(arm)
            for side in ('base', 'other'):
                source = stored[side]
                if source not in scans:
                    scans[source] = scan_run(source)
            base, other = scans[stored['base']], scans[stored['other']]
            cid = stored['candidate_id']
            spec = protocol['candidates'][cid]
            cases = [case_record(stored, pair, base, other, spec)
                     for pair in stored['pairs'] if pair['delta_win']]
            sections.append({'split': split, 'arm': arm, 'candidate_id': cid, **spec,
                'comparison': str(path), 'comparison_sha256': sha(path),
                'summary': stored['summary'], 'bin_tables': bin_tables(stored, base),
                'pairs': stored['pairs'], 'nonzero_cases': cases,
                'no_opportunity_episodes': [p['episode'] for p in stored['pairs'] if not p['opportunity']],
                'model_or_baseline_rejection_episodes': [p['episode'] for p in stored['pairs']
                    if p['opportunity'] and not p['selected_candidate']]})
            if split == 'screen':
                screen[arm] = stored
    return {'version': 1, 'status': 'complete' if sections else 'no_comparisons_available',
            'study': str(study), 'protocol_sha256': protocol_hash,
            'available_comparisons': availability, 'comparisons_reaudited': True,
            'bins': {k: [{'label': label, 'upper_inclusive': upper} for label, upper in values]
                     for k, values in BINS.items()},
            'semantics': {
                'purpose': 'Descriptive RSI evidence only; no candidate, feature, gate or learned-threshold changes.',
                'matching': 'Matched observed prefix, policy memory and paired complete games; no hidden-state snapshot claim.',
                'anchor_units': 'Initial local retreat anchors; global actual changes may include other units.',
                'duration': 'At most configured slots; unchanged second-slot actions are not an extra intervention.',
                'preview': 'Later baseline_actions are same-state previews under visited candidate history, not the base trajectory.',
                'budgets_and_threats': 'Snapshot heuristic estimates; accepted attack orders do not prove firing or damage.',
                'bins': 'All opportunity pairs, including model rejections; missing and no-opportunity bins remain separate.',
                'cross_arm': 'Whole candidate-package contrasts; scope includes target-allocation and manager-memory differences.',
                'trace': 'Pre-action observations at relative steps -1 through +4; after_episode marks unavailable frames.',
                'validation': 'Final comparisons describe the frozen protocol only; no post-validation adaptation.'},
            'comparisons': sections, 'screen_cross_arm': cross_arm(screen)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    args = parser.parse_args()
    output = args.study.resolve() / 'rsi_diagnostics.json'
    if output.exists():
        raise FileExistsError(output)
    report = build(args.study)
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'output': str(output), 'status': report['status'],
                      'comparisons': len(report['comparisons']),
                      'nonzero_cases': sum(len(c['nonzero_cases']) for c in report['comparisons'])}))


if __name__ == '__main__':
    main()
