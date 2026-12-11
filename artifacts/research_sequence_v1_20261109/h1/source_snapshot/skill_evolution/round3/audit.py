"""Audit complete paired episodes for bounded, repeated behavior packages.

Only the prefix before the first intervention is matched between arms. Later
windows are checked against the baseline preview on the candidate arm's actual
state. A scenario supplies one package-level intention-to-treat label.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import random
import statistics


_spec = importlib.util.spec_from_file_location(
    '_round3_round2_audit_core', Path(__file__).resolve().parents[1] / 'round2/audit.py')
_core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_core)
AuditError = _core.AuditError
require, read, load_run = _core.require, _core.read, _core.load_run
indexed, legal_actions, unit_indices, close = (
    _core.indexed, _core.legal_actions, _core.unit_indices, _core.close)

CANDIDATES = ('cooldown_kite', 'shot_commit', 'precision_volley')
MAX_SLOTS = 4
MAX_ACTIVATIONS = 3
MIN_BASE_GAP = 2


def episode_trace(run, episode):
    events = [e for e in run['events'] if e.get('episode') == episode]
    record = run['episodes'][episode - 1]
    starts = [e for e in events if e['event'] == 'episode_started']
    ends = [e for e in events if e['event'] == 'episode_completed']
    require(len(starts) == len(ends) == 1, 'episode boundary count')
    for key, value in record.items():
        require(ends[0].get(key) == value, f'episode_completed mismatch: {key}')
    for key in ('scenario_sha256', 'initial_state_sha256'):
        require(starts[0][key] == record[key], f'episode_started mismatch: {key}')
    observations = {k: e['payload'] for k, e in indexed(events, 'skill_observation').items()}
    steps, decisions = indexed(events, 'step', -1), indexed(events, 'skill_step')
    require(len(steps) == record['steps'] > 0, 'recorded episode steps')
    require(observations.keys() == steps.keys() == decisions.keys(), 'event step coverage')
    require([s for s, e in steps.items() if e['terminated']] == [len(steps) - 1],
            'terminal step count/location')
    require(close(sum(e['reward'] for e in steps.values()), record['reward']), 'episode reward sum')
    n = run['manifest']['env_args']['capability_config']['n_units']
    step_mul = run['manifest']['env_args']['step_mul']
    metadata = run['run']['round3_experiment']
    arm, cid = metadata['arm'], metadata['candidate_id']
    require(arm in ('plain', 'base', *CANDIDATES), 'unknown arm')
    require(cid == (arm if arm in CANDIDATES else None), 'arm/candidate identity')
    proposals, routers, activations, end_markers, failures = {}, {}, {}, {}, []
    loop = starts[0]['game_loop']
    for s, event in steps.items():
        observation, decision, feedback = observations[s], decisions[s], event['feedback']
        require(event['game_loop'] == observation['state']['game_loop'] == decision['game_loop'] == loop,
                'observation/decision/step game loop')
        require(feedback['response_mapping'] == 'exact', 'feedback response mapping')
        require(feedback['from_game_loop'] == loop and feedback['to_game_loop'] == loop + step_mul,
                'feedback game-loop interval')
        loop += step_mul
        legal_actions(event['actions'], observation, n)
        for i, action in enumerate(event['actions']):
            require(feedback['actors'][f'u{i}']['requested_action_id'] == str(action),
                    'feedback/action correspondence')
        router = decision.get('round3_router')
        require(router is not None or arm == 'plain', 'missing round3_router')
        if router is None:
            continue
        routers[s] = router
        require(isinstance(router['memory_sha256'], str) and router['memory_sha256'],
                'missing manager memory fingerprint')
        current_proposals = router['proposals']
        require(isinstance(current_proposals, dict) and set(current_proposals) <= set(CANDIDATES),
                'unknown proposal candidate')
        proposals[s] = current_proposals
        window = router['window']
        baseline = window['baseline_actions'] if window is not None else event['actions']
        legal_actions(baseline, observation, n)
        for proposed in current_proposals.values():
            legal_actions(proposed['actions'], observation, n)
            units = set(unit_indices(proposed['controlled_units'], n))
            require(units, 'empty proposal controlled set')
            changed = {i for i, (a, z) in enumerate(zip(baseline, proposed['actions'])) if a != z}
            require(changed and changed <= units, 'proposal must change only declared controlled actors')
            require(isinstance(proposed['features'], dict) and proposed['features'] and
                    all(type(v) in (int, float) and math.isfinite(v)
                        for v in proposed['features'].values()), 'nonfinite/empty features')
            require('facts' in proposed, 'missing proposal facts')
        if window is None:
            require(router['selected_now'] == 'BASE', 'selection without window')
        else:
            require(cid is not None and router['selected_now'] == cid == window['candidate_id'],
                    'window candidate mismatch')
            activation_id, slot = window['activation_id'], window['slot']
            require(type(activation_id) is int and 1 <= activation_id <= MAX_ACTIVATIONS,
                    'activation count exceeds bound')
            require(type(slot) is int and 1 <= slot <= MAX_SLOTS, 'window slot exceeds bound')
            require(type(window['max_slots']) is int and window['max_slots'] == MAX_SLOTS,
                    'window max_slots mismatch')
            controlled = set(unit_indices(window['controlled_units'], n))
            require(controlled, 'empty window controlled set')
            if activation_id not in activations:
                require(activation_id == len(activations) + 1 and slot == 1, 'activation IDs/first slot')
                if activations:
                    previous = activations[activation_id - 1]
                    require(s >= previous[-1][0] + MIN_BASE_GAP + 1, 'insufficient BASE gap between windows')
                    require(activation_id - 1 in end_markers, 'new activation before previous window ended')
                require(cid in current_proposals, 'onset has no eligible candidate proposal')
                proposal = current_proposals[cid]
                require(window['selected_actions'] == proposal['actions'], 'onset/proposal actions mismatch')
                require(controlled == set(unit_indices(proposal['controlled_units'], n)),
                        'onset/proposal controlled actors mismatch')
                require(window['selected_actions'] != baseline, 'first slot must change actions')
                activations[activation_id] = []
            entries = activations[activation_id]
            require(activation_id == len(activations), 'returned to an old activation')
            require(activation_id not in end_markers, 'slot after window ended')
            require(slot == len(entries) + 1, 'noncontiguous window slots')
            if entries:
                require(s == entries[-1][0] + 1, 'noncontiguous window timesteps')
                require(controlled == set(unit_indices(entries[0][1]['controlled_units'], n)),
                        'window controlled actor drift')
            legal_actions(window['selected_actions'], observation, n)
            require(event['actions'] == window['selected_actions'], 'window/final actions mismatch')
            changed = {i for i, (a, z) in enumerate(zip(baseline, window['selected_actions'])) if a != z}
            require(changed <= controlled, 'window altered an uncontrolled unit')
            require(set(unit_indices(window['changed_units'], n)) == changed, 'changed_units mismatch')
            for i in sorted(changed):
                actor = feedback['actors'][f'u{i}']
                if actor['submission'] != 'accepted':
                    failures.append({'side': 'candidate', 'step': s, 'actor': f'u{i}',
                                     'activation_id': activation_id, 'slot': slot,
                                     'submission': actor['submission'], 'feedback': actor})
            entries.append((s, window))
        require(type(router['activation_count']) is int and router['activation_count'] == len(activations),
                'activation counter mismatch')
        end = router['window_end']
        if end is not None:
            aid = end['activation_id']
            require(type(aid) is int and aid in activations and aid == len(activations),
                    'end marker for unknown/old activation')
            require(aid not in end_markers, 'duplicate window end')
            require(isinstance(end['reason'], str) and end['reason'], 'missing end reason')
            require(s in (activations[aid][-1][0], activations[aid][-1][0] + 1),
                    'end marker must occur at or immediately after last slot')
            end_markers[aid] = {'step': s, **end}
    total_slots = sum(len(entries) for entries in activations.values())
    require(total_slots <= MAX_ACTIVATIONS * MAX_SLOTS, 'total slot budget exceeded')
    for aid, entries in activations.items():
        require(aid in end_markers or entries[-1][0] == len(steps) - 1,
                'unterminated window before episode end')
    if cid is not None:
        eligible = [s for s, items in proposals.items() if cid in items]
        first = activations[1][0][0] if activations else None
        require(first == (eligible[0] if eligible else None), 'first eligible proposal was not adopted')
    return {'observations': observations, 'steps': steps, 'decisions': decisions, 'routers': routers,
            'proposals': proposals, 'activations': activations, 'window_ends': end_markers,
            'execution_failures': failures, 'total_window_slots': total_slots, 'start': starts[0]}


def compare(base_path, other_path, identity=False):
    base, other = load_run(base_path), load_run(other_path)
    for key in ('manifest_sha256', 'source_hashes', 'versions', 'env_args', 'skill_parameters'):
        require(base['run'][key] == other['run'][key], f'run metadata mismatch: {key}')
    require(base['manifest'] == other['manifest'], 'different manifests')
    bm, om = base['run']['round3_experiment'], other['run']['round3_experiment']
    for key in ('split', 'protocol_sha256', 'source_hashes'):
        require(bm[key] == om[key], f'round3 metadata mismatch: {key}')
    if identity:
        require(bm['arm'] == 'plain' and om['arm'] == 'base', 'identity comparison arms')
    else:
        require(bm['arm'] == 'base' and om['arm'] in CANDIDATES and om['candidate_id'] == om['arm'],
                'comparison requires BASE and a forced package')
    require(len(base['episodes']) == len(other['episodes']), 'paired episode count')
    cid = om['candidate_id']
    rows, pairs = [], []
    for b, c in zip(base['episodes'], other['episodes']):
        ep = b['episode']
        for key in ('episode', 'scenario_sha256', 'initial_state_sha256'):
            require(b[key] == c[key], f'paired episode mismatch: {key}')
        bt, ct = episode_trace(base, ep), episode_trace(other, ep)
        require(bt['start'] == ct['start'], 'episode starts differ')
        dw, dr = int(c['outcome'] == 'win') - int(b['outcome'] == 'win'), c['reward'] - b['reward']
        activations = ct['activations']
        failures = list(ct['execution_failures'])
        eligible_base = [] if identity else [s for s, items in bt['proposals'].items() if cid in items]
        if identity or not activations:
            require(bt['observations'] == ct['observations'] and bt['steps'] == ct['steps'],
                    f'whole-episode identity failure: {ep}')
            require(dw == 0 and dr == 0, 'identity outcome failure')
            if not identity:
                require(not eligible_base, 'candidate failed to act on BASE eligibility')
                require(bt['proposals'] == ct['proposals'], 'no-op proposal identity failure')
                require(all(bt['routers'][s]['memory_sha256'] == ct['routers'][s]['memory_sha256']
                            for s in bt['routers']), 'no-op memory identity failure')
        else:
            t = activations[1][0][0]
            require(eligible_base and t == eligible_base[0], 'BASE/candidate first opportunity mismatch')
            require({s: v for s, v in bt['observations'].items() if s <= t} ==
                    {s: v for s, v in ct['observations'].items() if s <= t}, 'observed prefix mismatch')
            require({s: v for s, v in bt['steps'].items() if s < t} ==
                    {s: v for s, v in ct['steps'].items() if s < t}, 'action/feedback prefix mismatch')
            for s in range(t + 1):
                require(bt['proposals'][s] == ct['proposals'][s], 'prefix proposal/facts mismatch')
                require(bt['routers'][s]['memory_sha256'] == ct['routers'][s]['memory_sha256'],
                        'prefix manager memory mismatch')
            onset = activations[1][0][1]
            require(onset['baseline_actions'] == bt['steps'][t]['actions'],
                    'first onset baseline action mismatch')
            for i, (a, z) in enumerate(zip(bt['steps'][t]['actions'], ct['steps'][t]['actions'])):
                if a != z:
                    actor = bt['steps'][t]['feedback']['actors'][f'u{i}']
                    if actor['submission'] != 'accepted':
                        failures.append({'side': 'base', 'step': t, 'actor': f'u{i}',
                                         'activation_id': 1, 'slot': 1,
                                         'submission': actor['submission'], 'feedback': actor})
            rows.append({'group_id': b['scenario_sha256'], 'episode': ep,
                         'sc2_seed': base['manifest']['episodes'][ep - 1]['sc2_seed'], 'step': t,
                         'candidate_id': cid, 'features': bt['proposals'][t][cid]['features'],
                         'facts': bt['proposals'][t][cid]['facts'], 'delta_win': dw, 'delta_reward': dr,
                         'base_outcome': b['outcome'], 'candidate_outcome': c['outcome'],
                         'activation_count': len(activations), 'window_slots': ct['total_window_slots'],
                         'execution_success': not failures, 'execution_failures': failures,
                         'label_scope': 'enable_whole_bounded_package_once_per_scenario',
                         'evidence_kind': 'matched_observed_prefix_package_intention_to_treat'})
        pairs.append({'episode': ep, 'group_id': b['scenario_sha256'], 'base': b['outcome'],
                      'other': c['outcome'], 'delta_win': dw, 'delta_reward': dr,
                      'base_steps': b['steps'], 'other_steps': c['steps'],
                      'opportunity': bool(eligible_base), 'selected_candidate': bool(activations),
                      'activation_count': len(activations), 'window_slots': ct['total_window_slots'],
                      'execution_failures': failures})
    n = len(pairs)
    good, bad = sum(p['delta_win'] > 0 for p in pairs), sum(p['delta_win'] < 0 for p in pairs)
    discordant = good + bad
    two_sided = min(1., 2 * sum(math.comb(discordant, i) for i in range(min(good, bad) + 1)) /
                    2 ** discordant) if discordant else 1.
    one_sided = sum(math.comb(discordant, i) for i in range(good, discordant + 1)) / 2 ** discordant
    interval = None
    if discordant:
        rng = random.Random(24811)
        boot = sorted(sum(rng.choice(pairs)['delta_win'] for _ in pairs) / n for _ in range(10000))
        interval = [boot[249], boot[9749]]
    summary = {'base_wins': sum(p['base'] == 'win' for p in pairs),
               'other_wins': sum(p['other'] == 'win' for p in pairs), 'net_wins': good - bad,
               'gained_wins': good, 'lost_wins': bad, 'paired_win_difference': (good - bad) / n,
               'paired_bootstrap_95': interval, 'exact_mcnemar_p': two_sided,
               'exact_mcnemar_one_sided_gain_p': one_sided,
               'uncertainty_note': ('No discordant outcomes; degenerate empirical bootstrap omitted. '
                                    'This does not establish zero population effect.' if not discordant else
                                    'Exploratory paired bootstrap; one independent scenario per resampled row.'),
               'mean_reward_difference': statistics.mean(p['delta_reward'] for p in pairs),
               'opportunity_games': sum(p['opportunity'] for p in pairs),
               'no_opportunity_games': sum(not p['opportunity'] for p in pairs),
               'selected_games': sum(p['selected_candidate'] for p in pairs),
               'total_activations': sum(p['activation_count'] for p in pairs),
               'total_window_slots': sum(p['window_slots'] for p in pairs),
               'execution_failure_games': sum(bool(p['execution_failures']) for p in pairs),
               'execution_failure_commands': sum(len(p['execution_failures']) for p in pairs)}
    return {'status': 'complete', 'base': base['path'], 'other': other['path'], 'identity': identity,
            'candidate_id': cid, 'n_pairs': n, 'rows': rows, 'pairs': pairs, 'rejected': [],
            'summary': summary, 'protocol_sha256': bm['protocol_sha256']}
