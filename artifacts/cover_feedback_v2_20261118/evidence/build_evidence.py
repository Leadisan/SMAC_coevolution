"""Read only the two original development traces and build the source-indexed case file."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
SOURCE = ROOT / 'artifacts/coevolution_start_v2_20261116/development'
ARMS = ('A', 'B')


def read_trace(path):
    episodes = defaultdict(lambda: defaultdict(dict))
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for line_no, line in enumerate(handle, 1):
            digest.update(line)
            event = json.loads(line)
            if 'episode' not in event:
                continue
            kind = event['event']
            decision = event.get('step', 0) - (kind == 'step')
            event['line'] = line_no
            events = episodes[event['episode']][kind]
            assert decision not in events
            events[decision] = event
    return episodes, {'path': str(path.relative_to(ROOT)), 'sha256': digest.hexdigest()}


def digest_obj(x):
    data = json.dumps(x, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def first_difference(a, b, kind, key):
    keys = sorted(set(a[kind]) | set(b[kind]))
    return next((k for k in keys if a[kind].get(k, {}).get(key) != b[kind].get(k, {}).get(key)), None)


def matched_prefix(summary, t):
    obs = summary['first_different_payload_step']
    action = summary['first_different_joint_action_step']
    return (obs is None or obs > t) and (action is None or action >= t)


def exposure(state, u):
    if not state['allies'][u]['alive']:
        return None
    statuses = [r.get('in_enemy_weapon_range') for r in state['relations'].get(u, {}).values()]
    return sum(s is True for s in statuses) if all(s is not None for s in statuses) else None


def snapshot(ep, t):
    obs = ep['skill_observation'][t]
    state = obs['payload']['state']
    return {
        'step': t, 'observation_line': obs['line'], 'game_loop': state['game_loop'],
        'allies': {u: {'alive': d['alive'], 'health_plus_shield': d['effective_health'],
                       'visible_exposure': exposure(state, u)} for u, d in state['allies'].items()},
        'visible_enemies_health_plus_shield': {u: d['effective_health'] for u, d in state['visible_enemies'].items()},
    }


def decision(ep, t):
    obs = ep['skill_observation'][t]
    state = obs['payload']['state']
    skill = ep['skill_step'][t]
    submit = ep['step'][t]
    assert t + 1 == submit['step'] and state['game_loop'] == submit['game_loop'] == skill['game_loop']
    obs_roles = dict(skill.get('roles', {}))
    for group, role in [('retreat_units', 'retreat'), ('cover_units', 'cover'), ('other_units', 'other')]:
        if skill['skill'] == 'cover_retreat':
            obs_roles.update(dict.fromkeys(skill[group], role))
    actors = {}
    for u, ally in state['allies'].items():
        submitted = submit['feedback']['actors'][u]
        action = submit['actions'][int(u[1:])]
        assert int(submitted['requested_action_id']) == action
        legal = sorted(int(a) for a in obs['payload']['questions'].get(u, {}).get('criteria', {}))
        if ally['alive']:
            assert action in legal
        else:
            assert action == 0 and submitted['submission'] == 'dead_noop'
        m = skill.get('retreat_actions', {}).get(u)
        movement = None
        if isinstance(m, dict):
            movement = {k: m.get(k) for k in (
                'movement_mode', 'reason', 'standing_score', 'best_move_action', 'best_move_score', 'improvement',
                'standing_threat_count', 'selected_threat_count', 'selected_action', 'rejected_candidates',
            )}
        actors[u] = {
            'role': obs_roles.get(u, 'dead' if not ally['alive'] else None),
            'legal_choice_ids': legal, 'submitted_id': action, 'submission': submitted['submission'],
            'submitted_command': submitted['command'], 'interval_observation_errors': submitted['observation_errors'],
            'allied_weapon_cooldown_loops': ally.get('weapon_cooldown_loops'),
            'risk_estimate_record': skill.get('risks', {}).get(u),
            'retreat_move_estimate': movement,
        }
    co = skill['coevolution']
    return {
        'pre_action': snapshot(ep, t), 'pre_action_payload_sha256': digest_obj(obs['payload']),
        'event_lines': {'skill_step': skill['line'], 'step': submit['line']},
        'plan_choice': co['choice'], 'executed_skill': co['selected_skill'],
        'skill_step_field': skill['skill'], 'decision_boundary': co['decision_boundary'],
        'joint_action_ids': submit['actions'], 'actors': actors,
        'assignments': skill.get('cover_assignments', skill.get('attack_assignments')),
    }


def termination_records(ep, start, stop):
    return [{'last_decision': t, 'reason': r['reason'], 'event_line': r['line']}
            for t, r in sorted(ep['skill_terminated'].items()) if start <= t < stop]


def main():
    raw, sources = {}, {}
    for arm in ARMS:
        raw[arm], sources[arm] = read_trace(SOURCE / arm / 'events.jsonl')
        assert set(raw[arm]) == set(range(1, 9))
    pairings = {}
    counts = Counter(cover_steps=0, cover_steps_without_retreat_role=0, retreat_role_unit_steps=0,
                     retreat_role_without_legal_move=0, scored_move=0, keep_attack_position=0)
    segments = []
    for episode in sorted(raw['A']):
        a, b = (raw[arm][episode] for arm in ARMS)
        starts = [ep['episode_started'][0] for ep in (a, b)]
        for key in ('initial_state_sha256', 'scenario_sha256'):
            assert starts[0][key] == starts[1][key]
        summary = {
            'scenario_sha256': starts[0]['scenario_sha256'], 'initial_state_sha256': starts[0]['initial_state_sha256'],
            'first_different_payload_step': first_difference(a, b, 'skill_observation', 'payload'),
            'first_different_joint_action_step': first_difference(a, b, 'step', 'actions'),
            'terminal': {},
        }
        for arm, ep in zip(ARMS, (a, b)):
            term = ep['episode_completed'][0]
            assert term['outcome'] in ('win', 'loss') and ep['step'][term['steps'] - 1]['terminated']
            assert term['info']['battle_won'] == (term['outcome'] == 'win')
            summary['terminal'][arm] = {key: term[key] for key in (
                'outcome', 'steps', 'allied_survival_fraction', 'enemy_elimination_fraction', 'info', 'line')}
        pairings[episode] = summary
        for t, s in sorted(b['skill_step'].items()):
            if s['coevolution']['selected_skill'] != 'cover_retreat':
                continue
            counts['cover_steps'] += 1
            if not s['retreat_units']:
                counts['cover_steps_without_retreat_role'] += 1
            for u in s['retreat_units']:
                counts['retreat_role_unit_steps'] += 1
                p = b['skill_observation'][t]['payload']
                legal_moves = set(p['questions'][u]['criteria']) & set('2345')
                assert legal_moves == set(p['state']['movement_candidates'].get(u, {}))
                counts['retreat_role_without_legal_move'] += not legal_moves
                counts[s['retreat_actions'][u]['reason']] += 1
            if s['coevolution']['decision_boundary']:
                end = next(i for i in range(t+1, len(b['step'])) if b['skill_step'][i]['coevolution']['decision_boundary'])
                same = [i for i in range(t, end) if a['step'].get(i, {}).get('actions') == b['step'][i]['actions']]
                segments.append({
                    'episode': episode, 'start': t, 'next_decision_boundary': end,
                    'same_observed_prefix_at_start': matched_prefix(summary, t),
                    'identical_joint_action_steps_in_window': same,
                    'entire_segment_actions_equal': len(same) == end - t,
                    'initial_retreat_roles': s['retreat_units'], 'initial_cover_roles': s['cover_units'],
                    'next_selected_skill': b['skill_step'][end]['coevolution']['selected_skill'],
                })
    cases = []
    # Use observed entry and successor windows, including aborted protection and next-step attacks.
    specs = [
        (6, 20, 24, 25, 'Shared observed prefix. Different joint actions at entry. A survives to win, B loses.'),
        (1, 20, 32, 33, 'Shared observed prefix. B u3 survives the first four-step segment, dies before the eventual switch. Both teams win their games.'),
        (4, 40, 48, 50, 'Within B, both entry retreaters survive through the switch, observed exposure falls and both attack e4 by s49. A/B had already diverged.'),
        (2, 40, 44, 45, 'Shared observed prefix. Equal entry actions across skills, different actions on the next step. Both games end in wins.'),
    ]
    for episode, start, handoff, stop, note in specs:
        pair = pairings[episode]
        qr = {'id': f'D{episode}-S{start}', 'episode': episode, 'scenario_sha256': pair['scenario_sha256'],
              'start': start, 'b_handoff': handoff, 'last_included_decision': stop-1,
              'same_observed_prefix_at_start': matched_prefix(pair, start), 'local_interpretation': note,
              'full_game_outcome': {arm: pair['terminal'][arm]['outcome'] for arm in ARMS}, 'arms': {}}
        for arm in ARMS:
            ep = raw[arm][episode]
            qr['arms'][arm] = {
                'decisions': [decision(ep, t) for t in range(start, stop)],
                'recorded_manager_terminations': termination_records(ep, start, stop),
                'next_observation_after_last_included_action': snapshot(ep, stop),
            }
        cases.append(qr)
    assert dict(counts) == {'cover_steps':60, 'cover_steps_without_retreat_role':9, 'retreat_role_unit_steps':75,
                            'retreat_role_without_legal_move':0, 'scored_move':53, 'keep_attack_position':22}
    assert len(segments) == 15 and not any(s['entire_segment_actions_equal'] for s in segments)
    prompt = OUT / 'prompt_evidence.txt'
    assert prompt.stat().st_size <= 2400 and all(q['id'] in prompt.read_text() for q in cases)
    packet = {
        'schema': 'smacv2_development_cover_evidence_v1', 'source_events': sources,
        'model_packet_sha256': hashlib.sha256(prompt.read_bytes()).hexdigest(),
        'arm_names': {'A': 'original fixed adaptive_balanced', 'B': 'original development plan'},
        'indexing': 'Zero-based decision t pairs skill_observation/skill_step t with step t+1 at identical game_loop. Event file lines are one-based.',
        'comparability': 'Same observed prefix requires matching scenario and initial hash, every full request through t, and submitted joint actions before t. Controller memory and a native savestate are unavailable.',
        'semantics': {
            'successor': 'Executed selection is skill_step.coevolution.selected_skill, checked against skill_step.skill. Start/termination events describe the enclosing skill manager. max_steps is its logged exit reason. Successor attack orders and legal choices can be checked directly.',
            'actions': 'Native Protoss 5v5 choice IDs: 0 dead no-op, 1 stop, 2/3/4/5 north/south/east/west, 6+i attack ei. Dead actors lack questions. Acceptance does not identify hits or damage dealer.',
            'exposure': 'visible_exposure counts True relations.in_enemy_weapon_range in the corresponding pre-action state; null if dead or any range relation unknown. Hidden enemies excluded. Scorer standing/selected_threat_count are predictions and may use a different geometric convention.',
            'observation': 'Entry/exit HP is health plus shield. Missing enemy entries mean unavailable, not dead. Null risk/movement telemetry means unreported. No legal movement and no favorable scored movement are distinct.',
            'inference_limits': 'Observed full games, local protection, score, selection and submissions do not identify causal effects of an individual action. Counterfactual continue versus switch, hidden enemies, per-actor realized damage and internal-memory equality remain unknown.',
        },
        'all_matched_episodes': pairings, 'all_b_cover_segments': segments,
        'opportunity_counts_across_all_original_b_steps': dict(counts),
        'no_legal_move_case': {'observed': False, 'denominator_retreat_role_unit_steps': counts['retreat_role_unit_steps']},
        'cases': cases,
    }
    for case in cases:
        for arm in ARMS:
            assert all(r['executed_skill'] == r['skill_step_field'] for r in case['arms'][arm]['decisions'])
    (OUT / 'evidence.json').write_text(json.dumps(packet, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
