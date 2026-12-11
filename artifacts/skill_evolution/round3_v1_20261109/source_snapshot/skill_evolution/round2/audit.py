"""Strict paired-game audit. Engine rejections remain intention-to-treat evidence."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import statistics


class AuditError(ValueError):
    """The recorded experiment cannot support its claimed comparison."""


def require(condition, message):
    if not condition:
        raise AuditError(message)


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(',', ':'))
    return hashlib.sha256(data.encode()).hexdigest()


def close(a, b):
    return math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)


def load_run(path):
    path = Path(path).resolve()
    out = {key: read(path / (key + '.json')) for key in ('run', 'summary', 'manifest', 'episodes')}
    manifest, episodes, summary = out['manifest'], out['episodes'], out['summary']
    require(manifest.get('version') == 1, 'manifest version')
    require(digest({k: v for k, v in manifest.items() if k != 'sha256'}) == manifest['sha256'],
            'manifest hash')
    n = len(manifest['episodes'])
    require(n > 0 and len(episodes) == n, 'manifest/episode count')
    require(summary['status'] == 'complete' and summary['error'] is None, 'incomplete run')
    require(summary['completed_episodes'] == summary['expected_episodes'] == n, 'summary episode count')
    require([e['episode'] for e in episodes] == list(range(1, n + 1)), 'episode IDs/order')
    require([e['index'] for e in manifest['episodes']] == list(range(n)), 'manifest indices')
    require(len({e['sha256'] for e in manifest['episodes']}) == n, 'duplicate scenario groups')
    for meta in (out['run'], summary):
        require(meta['manifest_sha256'] == manifest['sha256'], 'metadata manifest hash')
    for episode, scenario in zip(episodes, manifest['episodes']):
        require(digest(scenario['episode_config']) == scenario['sha256'], 'scenario hash')
        require(episode['scenario_sha256'] == scenario['sha256'], 'episode scenario')
        require(episode['outcome'] in ('win', 'loss', 'draw', 'timeout'), 'unknown outcome')
        require(math.isfinite(episode['reward']), 'nonfinite episode reward')
    counts = Counter(e['outcome'] for e in episodes)
    require(summary['outcomes'] == {k: counts[k] for k in ('win', 'loss', 'draw', 'timeout')},
            'summary outcomes')
    require(close(summary['win_rate'], counts['win'] / n), 'summary win rate')
    if 'mean_reward' in summary:
        require(close(summary['mean_reward'], statistics.mean(e['reward'] for e in episodes)),
                'summary mean reward')
    if 'mean_enemy_elimination' in summary:
        require(close(summary['mean_enemy_elimination'],
                      statistics.mean(e['enemy_elimination_fraction'] for e in episodes)),
                'summary enemy elimination')
    replays = list((path / 'replays').glob('*.SC2Replay'))
    require(len(replays) == n, 'replay count')
    for episode in episodes:
        replay = path / 'replays' / Path(episode['replay']).name
        require(replay.is_file() and replay.stat().st_size > 0, 'missing/empty episode replay')
    require(len({Path(e['replay']).name for e in episodes}) == n, 'duplicate replay references')
    with (path / 'events.jsonl').open() as stream:
        out['events'] = [json.loads(line) for line in stream]
    require(all('episode' not in e or e['episode'] in range(1, n + 1) for e in out['events']),
            'out-of-range event episode')
    out['path'] = str(path)
    return out


def indexed(events, kind, shift=0):
    selected = [e for e in events if e['event'] == kind]
    keys = [e['step'] + shift for e in selected]
    require(all(type(k) is int for k in keys), f'{kind}: noninteger step')
    require(len(keys) == len(set(keys)), f'{kind}: duplicate step')
    require(keys == list(range(len(keys))), f'{kind}: noncontiguous/unordered steps')
    return dict(zip(keys, selected))


def unit_indices(units, n):
    result = []
    for unit in units:
        if isinstance(unit, str) and unit.startswith('u') and unit[1:].isdigit():
            unit = int(unit[1:])
        require(type(unit) is int and 0 <= unit < n, 'invalid controlled unit')
        result.append(unit)
    require(len(result) == len(set(result)), 'duplicate controlled unit')
    return result


def legal_actions(actions, observation, n):
    require(isinstance(actions, list) and len(actions) == n, 'incomplete action list')
    for i, action in enumerate(actions):
        require(type(action) is int and action >= 0, 'noninteger/negative action')
        question = observation['questions'].get(f'u{i}')
        require(str(action) in question['criteria'] if question else action == 0,
                f'illegal action for u{i}: {action}')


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
    steps = indexed(events, 'step', -1)
    decisions = indexed(events, 'skill_step')
    require(len(steps) == record['steps'] > 0, 'recorded episode steps')
    require(observations.keys() == steps.keys() == decisions.keys(), 'event step coverage')
    require([s for s, e in steps.items() if e['terminated']] == [len(steps) - 1],
            'terminal step count/location')
    require(close(sum(e['reward'] for e in steps.values()), record['reward']), 'episode reward sum')
    n = run['manifest']['env_args']['capability_config']['n_units']
    step_mul = run['manifest']['env_args']['step_mul']
    arm = run['run']['round2_experiment']['arm']
    opportunities, windows, failures = [], [], []
    loop = starts[0]['game_loop']
    for s, event in steps.items():
        observation, decision = observations[s], decisions[s]
        feedback = event['feedback']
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
        router = decision.get('round2_router')
        require(router is not None or arm == 'plain', 'missing round2_router')
        if router is None:
            continue
        opportunity = router.get('opportunity')
        if opportunity is not None:
            require(opportunity['memory_sha256'] and opportunity['candidates'], 'empty opportunity')
            require(unit_indices(opportunity['controlled_units'], n), 'empty controlled units')
            for candidate in opportunity['candidates'].values():
                legal_actions(candidate['actions'], observation, n)
                require(candidate['features'] and all(type(v) in (int, float) and math.isfinite(v)
                        for v in candidate['features'].values()), 'nonfinite/empty features')
            selected = opportunity['selected']
            require(selected == 'BASE' or selected in opportunity['candidates'], 'unknown selection')
            if selected != 'BASE':
                require(event['actions'] == opportunity['candidates'][selected]['actions'],
                        'first candidate actions')
            opportunities.append((s, opportunity))
        window = router.get('window')
        if window is not None:
            require(window['scope'] in ('local', 'global'), 'window scope')
            require(type(window['duration']) is int and window['duration'] in (1, 2), 'window duration')
            units = unit_indices(window['controlled_units'], n)
            legal_actions(window['baseline_actions'], observation, n)
            legal_actions(window['selected_actions'], observation, n)
            require(event['actions'] == window['selected_actions'], 'window actions')
            for i, (base, chosen) in enumerate(zip(window['baseline_actions'], window['selected_actions'])):
                if window['scope'] == 'local' and i not in units:
                    require(base == chosen, 'local window altered an uncontrolled unit')
                if base != chosen:
                    actor = feedback['actors'][f'u{i}']
                    if actor['submission'] != 'accepted':
                        failures.append({'side': 'candidate', 'step': s, 'actor': f'u{i}',
                                         'submission': actor['submission'], 'feedback': actor})
            windows.append((s, window))
    require(len(opportunities) <= 1, 'multiple opportunities')
    selected = opportunities[0][1]['selected'] if opportunities else 'BASE'
    if selected == 'BASE':
        require(not windows, 'window without selected opportunity')
    else:
        require(windows, 'selected opportunity without window')
        onset, opportunity = opportunities[0]
        first = windows[0][1]
        require([s for s, _ in windows] == list(range(onset, onset + len(windows))),
                'noncontiguous window')
        require([w['step_index'] for _, w in windows] == list(range(1, len(windows) + 1)),
                'window step indices')
        require(len(windows) <= first['duration'], 'window exceeds duration')
        for _, window in windows:
            require(window['candidate_id'] == selected, 'window candidate mismatch')
            require(window['controlled_units'] == opportunity['controlled_units'], 'window unit drift')
            for key in ('scope', 'duration', 'controlled_units'):
                require(window[key] == first[key], f'window {key} drift')
    return {'observations': observations, 'steps': steps, 'decisions': decisions,
            'opportunities': opportunities, 'windows': windows, 'execution_failures': failures,
            'start': starts[0]}


def compare(base_path, other_path, identity=False):
    base, other = load_run(base_path), load_run(other_path)
    for key in ('manifest_sha256', 'source_hashes', 'versions', 'env_args', 'skill_parameters'):
        require(base['run'][key] == other['run'][key], f'run metadata mismatch: {key}')
    require(base['manifest'] == other['manifest'], 'different manifests')
    bm, om = base['run']['round2_experiment'], other['run']['round2_experiment']
    for key in ('split', 'protocol_sha256', 'source_hashes'):
        require(bm[key] == om[key], f'round2 metadata mismatch: {key}')
    if identity:
        require(bm['arm'] == 'plain' and om['arm'] == 'base', 'identity comparison arms')
    else:
        require(bm['arm'] == 'base', 'comparison requires BASE')
        require(om['candidate_id'] is not None, 'missing candidate identity')
        require(om['arm'] in ('model', om['candidate_id']), 'invalid other arm')
    require(len(base['episodes']) == len(other['episodes']), 'paired episode count')
    rows, pairs = [], []
    for b, c in zip(base['episodes'], other['episodes']):
        ep = b['episode']
        for key in ('episode', 'scenario_sha256', 'initial_state_sha256'):
            require(b[key] == c[key], f'paired episode mismatch: {key}')
        bt, ct = episode_trace(base, ep), episode_trace(other, ep)
        require(bt['start'] == ct['start'], 'episode starts differ')
        bx, cx = bt['opportunities'], ct['opportunities']
        dw, dr = int(c['outcome'] == 'win') - int(b['outcome'] == 'win'), c['reward'] - b['reward']
        selected = cx[0][1]['selected'] if cx else 'BASE'
        failures = list(ct['execution_failures'])
        if identity or not bx:
            require(bt['observations'] == ct['observations'] and bt['steps'] == ct['steps'],
                    f'whole-episode identity failure: {ep}')
            require(dw == 0 and dr == 0, 'identity outcome failure')
            if not identity:
                require(not cx, 'one-sided opportunity')
        else:
            require(len(bx) == len(cx) == 1, 'one-sided opportunity')
            t, be = bx[0]
            u, ce = cx[0]
            require(t == u, 'opportunity time mismatch')
            for key in ('candidates', 'controlled_units', 'memory_sha256'):
                require(be[key] == ce[key], f'opportunity mismatch: {key}')
            require(be['selected'] == 'BASE', 'BASE selected candidate')
            require({s: v for s, v in bt['observations'].items() if s <= t} ==
                    {s: v for s, v in ct['observations'].items() if s <= t}, 'observed prefix mismatch')
            require({s: v for s, v in bt['steps'].items() if s < t} ==
                    {s: v for s, v in ct['steps'].items() if s < t}, 'action/feedback prefix mismatch')
            cid = om['candidate_id']
            require(cid in be['candidates'], 'candidate absent at opportunity')
            require(selected in ('BASE', cid), 'wrong candidate selected')
            if om['arm'] != 'model':
                require(selected == cid, 'forced candidate not selected')
            if selected == 'BASE':
                require(bt['observations'] == ct['observations'] and bt['steps'] == ct['steps'],
                        'model BASE whole-episode identity failure')
                require(dw == 0 and dr == 0, 'model BASE outcome failure')
            else:
                require(ct['windows'][0][1]['baseline_actions'] == bt['steps'][t]['actions'],
                        'window baseline action mismatch at common onset')
                for i, (a, z) in enumerate(zip(bt['steps'][t]['actions'], ct['steps'][t]['actions'])):
                    if a != z:
                        actor = bt['steps'][t]['feedback']['actors'][f'u{i}']
                        if actor['submission'] != 'accepted':
                            failures.append({'side': 'base', 'step': t, 'actor': f'u{i}',
                                             'submission': actor['submission'], 'feedback': actor})
                rows.append({'group_id': b['scenario_sha256'], 'episode': ep,
                             'sc2_seed': base['manifest']['episodes'][ep - 1]['sc2_seed'], 'step': t,
                             'candidate_id': cid, 'features': be['candidates'][cid]['features'],
                             'delta_win': dw, 'delta_reward': dr, 'base_outcome': b['outcome'],
                             'candidate_outcome': c['outcome'], 'execution_success': not failures,
                             'execution_failures': failures, 'actual_window_steps': len(ct['windows']),
                             'evidence_kind': 'matched_observed_prefix_intention_to_treat'})
        pairs.append({'episode': ep, 'group_id': b['scenario_sha256'], 'base': b['outcome'],
                      'other': c['outcome'], 'delta_win': dw, 'delta_reward': dr,
                      'base_steps': b['steps'], 'other_steps': c['steps'], 'opportunity': bool(bx),
                      'selected_candidate': selected != 'BASE', 'selected': selected,
                      'actual_window_steps': len(ct['windows']), 'execution_failures': failures})
    n = len(pairs)
    good = sum(p['delta_win'] > 0 for p in pairs)
    bad = sum(p['delta_win'] < 0 for p in pairs)
    discordant = good + bad
    pval = min(1., 2 * sum(math.comb(discordant, i) for i in range(min(good, bad) + 1)) /
               2 ** discordant) if discordant else 1.
    interval = None
    if discordant:
        rng = random.Random(24811)
        boot = sorted(sum(rng.choice(pairs)['delta_win'] for _ in pairs) / n for _ in range(10000))
        interval = [boot[249], boot[9749]]
    summary = {'base_wins': sum(p['base'] == 'win' for p in pairs),
               'other_wins': sum(p['other'] == 'win' for p in pairs), 'net_wins': good - bad,
               'gained_wins': good, 'lost_wins': bad, 'paired_win_difference': (good - bad) / n,
               'paired_bootstrap_95': interval, 'exact_mcnemar_p': pval,
               'uncertainty_note': ('No discordant outcomes; empirical bootstrap is degenerate and omitted. '
                                    'This does not establish zero population effect.' if not discordant else
                                    'Exploratory paired bootstrap; small-sample uncertainty remains.'),
               'mean_reward_difference': statistics.mean(p['delta_reward'] for p in pairs),
               'opportunity_games': sum(p['opportunity'] for p in pairs),
               'no_opportunity_games': sum(not p['opportunity'] for p in pairs),
               'selected_games': sum(p['selected_candidate'] for p in pairs),
               'execution_failure_games': sum(bool(p['execution_failures']) for p in pairs),
               'execution_failure_commands': sum(len(p['execution_failures']) for p in pairs)}
    return {'status': 'complete', 'base': base['path'], 'other': other['path'], 'identity': identity,
            'candidate_id': om['candidate_id'], 'n_pairs': n, 'rows': rows, 'pairs': pairs,
            'rejected': [], 'summary': summary, 'protocol_sha256': bm['protocol_sha256']}
