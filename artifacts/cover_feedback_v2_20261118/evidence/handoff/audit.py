"""Validate observed prefixes, full controller state and native intervention semantics."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent))
from build_evidence import decision, read_trace, snapshot

ROOT = HERE.parents[3]
ENTRY = {1: 20, 2: 40, 4: 40, 6: 20}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_skill(row):
    return {k: v for k, v in row.items() if k not in ('line', 'episode', 'handoff_probe')}


def local(ep, t):
    row = decision(ep, t)
    return {'step': t, 'skill': row['executed_skill'], 'choice': row['plan_choice'],
            'joint_actions': row['joint_action_ids'], 'roles': {u: d['role'] for u, d in row['actors'].items()},
            'accepted_attacks': {u: d['submitted_command']['target_unit'] for u, d in row['actors'].items()
                                 if d['submission'] == 'accepted' and d['submitted_command']['kind'] == 'attack'},
            'skill_elapsed_steps': ep['skill_step'][t]['skill_step'],
            'termination': ep['skill_terminated'].get(t, {}).get('reason')}


def endpoints(ep, t, protected):
    snap = snapshot(ep, t)
    return {'decision_step': t, 'protected_at_previous_cover_entry': {u: snap['allies'][u] for u in protected},
            'living_allies': sum(d['alive'] for d in snap['allies'].values()),
            'ally_hp_shield_sum': round(sum(d['health_plus_shield'] for d in snap['allies'].values()), 6),
            'visible_enemy_hp_shield': snap['visible_enemies_health_plus_shield']}


def audit():
    contract = read(HERE/'contract.json')
    assert sha(HERE/'probe.py') == contract['probe_py_sha256']
    original, _ = read_trace(ROOT/'artifacts/coevolution_start_v2_20261116/development/B/events.jsonl')
    summary = []
    for idx, case in contract['cases'].items():
        e, t = int(idx), case['handoff']
        base = original[e]
        roles = base['skill_step'][ENTRY[e]]['retreat_units']
        events, arms, files = {}, {}, {}
        for name in ('switch', 'continue'):
            path = HERE/f'D{e}-S{t}'/name
            meta = read(path/'summary.json')
            assert meta['status'] == 'complete' and meta['completed_episodes'] == 1 and meta['jev_requests'] == 0
            evs, _ = read_trace(path/'events.jsonl')
            ep = evs[1]
            events[name] = ep
            orig_start, new_start = (x['episode_started'][0] for x in (base, ep))
            for key in ('initial_state_sha256', 'scenario_sha256', 'game_version'):
                assert new_start[key] == orig_start[key]
            assert new_start['scenario_sha256'] == case['scenario_sha256']
            identity = read(path/'probe_identity.json')
            assert identity['contract_file_sha256'] == sha(HERE/'contract.json')
            assert identity['probe_py_sha256'] == sha(HERE/'probe.py')
            assert identity['summary_file_sha256'] == sha(path/'summary.json')
            end = ep['episode_completed'][0]
            assert end['steps'] == len(ep['step']) and ep['step'][end['steps']-1]['terminated']
            assert end['info']['battle_won'] == (end['outcome'] == 'win')
            replay = path/'replays/episode-0001.SC2Replay'
            assert replay.stat().st_size > 0
            stop = end['steps'] if name == 'switch' else t
            assert all(ep['skill_observation'][i]['payload'] == base['skill_observation'][i]['payload']
                       for i in range(stop + (name == 'continue')))
            assert all(ep['step'][i]['actions'] == base['step'][i]['actions'] for i in range(stop))
            assert all(exact_skill(ep['skill_step'][i]) == exact_skill(base['skill_step'][i]) for i in range(stop))
            if name == 'switch':
                assert end['steps'] == len(base['step']) and end['outcome'] == base['episode_completed'][0]['outcome']
            assert ep['skill_step'][t]['handoff_probe']['requested_choice'] == case['original_choice']
            assert ep['skill_step'][t]['handoff_probe']['condition'] == name
            # Historical unit tags, skill_start_step, previous decisions and actual command ack remain in raw events.
            arms[name] = {'from': endpoints(ep, t, roles), 'after_four_steps': endpoints(ep, t+4, roles),
                          'first_four_decisions': [local(ep, i) for i in range(t, t+4)],
                          'decision_after_four_steps': local(ep, t+4), 'outcome': end['outcome'],
                          'episode_steps': end['steps'], 'terminal_info': end['info'],
                          'replay': str(replay.relative_to(HERE)), 'replay_sha256': sha(replay)}
            files[name] = {k: sha(path/k) for k in ('summary.json', 'manifest.json', 'events.jsonl',
                                                    'controller_at_branch.json', 'probe_identity.json')}
        a, b = events['switch'], events['continue']
        assert files['switch']['controller_at_branch.json'] == files['continue']['controller_at_branch.json']
        hashes = [r['handoff_probe']['controller_before_sha256'] for i, r in sorted(a['skill_step'].items()) if i <= t]
        assert hashes == [r['handoff_probe']['controller_before_sha256'] for i, r in sorted(b['skill_step'].items()) if i <= t]
        assert len(hashes) == t+1
        assert arms['switch']['first_four_decisions'][0]['skill'] == 'adaptive_focus_fire'
        exit_step = next(i for i in range(t, t+4) if 'extension_exit_reason' in b['skill_step'][i]['handoff_probe'])
        for i in range(t, exit_step+1):
            assert b['skill_step'][i]['skill'] == 'cover_retreat' and b['skill_step'][i]['skill_step'] == 5+i-t
        assert b['skill_step'][exit_step+1]['coevolution']['decision_boundary']
        assert b['skill_step'][exit_step+1]['skill_step'] == 1
        changes = [i for i in range(t, t+4) if a['step'][i]['actions'] != b['step'][i]['actions']]
        first_diff = next((i for i in range(min(len(a['step']),len(b['step']))) if a['step'][i]['actions'] != b['step'][i]['actions']), None)
        summary.append({'case_id': f'D{e}-S{t}', 'entry_evidence_id':f'D{e}-S{ENTRY[e]}',
                        'scenario_sha256': case['scenario_sha256'], 'original_handoff_choice': case['original_choice'],
                        'observations_equal_through_decision': t,'actions_equal_before_decision':t,
                        'matched_controller_predecision_count':len(hashes), 'branch_controller_state_digest':hashes[-1],
                        'switch_exactly_matched_original_complete_observations_actions_skill_telemetry_and_outcome':True,
                        'continued_cover_steps':exit_step-t+1,'continued_cover_exit_reason':b['skill_step'][exit_step]['handoff_probe']['extension_exit_reason'],
                        'post_extension_next_choice':b['skill_step'][exit_step+1]['coevolution']['choice'],
                        'different_joint_action_steps_in_window':changes, 'first_different_action_in_game':first_diff,
                        'arms':arms, 'evidence_file_sha256':files})
    totals = {'n_matched_games_per_condition':len(summary),
              'switch_wins':sum(r['arms']['switch']['outcome']=='win' for r in summary),
              'continue_wins':sum(r['arms']['continue']['outcome']=='win' for r in summary),
              'win_to_loss':sum(r['arms']['switch']['outcome']=='win' and r['arms']['continue']['outcome']=='loss' for r in summary),
              'loss_to_win':sum(r['arms']['switch']['outcome']=='loss' and r['arms']['continue']['outcome']=='win' for r in summary),
              'local_joint_action_changed_games':sum(bool(r['different_joint_action_steps_in_window']) for r in summary)}
    result = {'status':'complete', 'scope':contract['scope'], 'contract_file_sha256':sha(HERE/'contract.json'),
              'causal_scope':'Paired deterministic reruns on these specific historical development paths. No savestate was loaded. Only expiry and duration were changed in the preserved cover; local and terminal differences are conditional on that intervention and subsequent original B decisions.',
              'counters':totals,'cases':summary}
    (HERE/'results.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    print(totals)
    for r in summary:
        t=r['case_id']
        print(t,r['continued_cover_steps'],r['continued_cover_exit_reason'],r['post_extension_next_choice'],
              r['different_joint_action_steps_in_window'], [(n,a['outcome'],a['after_four_steps']['protected_at_previous_cover_entry'],
              a['after_four_steps']['ally_hp_shield_sum']) for n,a in r['arms'].items()])


if __name__ == '__main__':
    audit()
