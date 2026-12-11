"""Audit existing round3-format runs without SC2, learning or policy changes.

Command acceptance, observed behavior, and tactical benefit are separate layers.
This module never interprets a missing target as dead or an absent terminal
observation as failure. Output is exclusively created and includes provenance.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from skill_evolution.round3 import audit as integrity

ARMS = ('base', 'cooldown_kite', 'shot_commit', 'precision_volley')


def sha(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def hp(unit):
    return unit.get('health', 0) + unit.get('shield', 0)


def observed_attack(before, after, actor, target):
    """Observation proxies only: never infer hit/kill or actor damage credit."""
    result = {'observation_status': 'unknown_missing_next_observation',
              'target_state': 'unknown', 'damage_attribution': 'not_identified'}
    if after is None:
        return result
    own = after.get('allies', {}).get(actor)
    if own is None:
        result['observation_status'] = 'unknown_actor_missing'
        return result
    if not own.get('alive'):
        result['observation_status'] = 'actor_dead'
    else:
        result['observation_status'] = 'actor_observed_alive'
        result['next_observed_orders'] = own.get('orders', [])
        result['requested_target'] = target
        result['requested_target_tag'] = before.get('visible_enemies', {}).get(target, {}).get('tag')
        cooldown0 = before['allies'][actor].get('weapon_cooldown_loops')
        cooldown1 = own.get('weapon_cooldown_loops')
        elapsed = after['game_loop'] - before['game_loop']
        if isinstance(cooldown0, (int, float)) and isinstance(cooldown1, (int, float)):
            result['cooldown_restart_proxy'] = cooldown1 > max(0., cooldown0 - elapsed) + .5
        orders = [o for o in own.get('orders', []) if o.get('kind') == 'attack']
        target_tag = before.get('visible_enemies', {}).get(target, {}).get('tag')
        if any(o.get('target_unit') == target or (
                target_tag is not None and str(o.get('target_tag')) == str(target_tag)) for o in orders):
            result['observed_attack_order'] = 'requested_target'
        elif any(o.get('target_unit') is not None for o in orders):
            result['observed_attack_order'] = 'different_resolved_target'
        elif orders:
            result['observed_attack_order'] = 'unknown_unresolved_target'
        else:
            result['observed_attack_order'] = 'no_active_attack_order'
    enemy0 = before.get('visible_enemies', {}).get(target)
    enemy1 = after.get('visible_enemies', {}).get(target)
    if enemy1 is None:
        result['target_state'] = 'unknown_not_visible'
    else:
        result['target_state'] = 'visible'
        relation = after.get('relations', {}).get(actor, {}).get(target, {})
        result['target_legal_in_range_next'] = (
            relation.get('smac_attack_available') is True
            and relation.get('in_weapon_range') is True)
        if enemy0 is not None:
            result['target_net_hp_change'] = hp(enemy1) - hp(enemy0)
    return result


def observed_move(before, after, actor, facts, epsilon=.05):
    result = {'observation_status': 'unknown_missing_next_observation',
              'target_state': 'unknown', 'safety_benefit': 'not_identified'}
    if after is None:
        return result
    own = after.get('allies', {}).get(actor)
    if own is None:
        result['observation_status'] = 'unknown_actor_missing'
        return result
    if not own.get('alive'):
        result['observation_status'] = 'actor_dead'
        return result
    start = before['allies'][actor]['position']
    end, predicted = own['position'], facts['predicted_destination']
    vector = [p - s for p, s in zip(predicted, start)]
    length = math.hypot(*vector)
    integrity.require(length > 0, 'zero predicted movement vector')
    projection = sum((e-s)*v for e,s,v in zip(end,start,vector)) / length
    distance = math.dist(start, end)
    result.update(observation_status='actor_observed_alive', start=start, end=end,
                  predicted_destination=predicted, displacement=distance,
                  forward_projection=projection, prediction_error=math.dist(end, predicted),
                  near_stationary=distance <= epsilon,
                  forward_progress=projection > epsilon,
                  next_observed_orders=own.get('orders', []),
                  own_net_hp_change=hp(own)-hp(before['allies'][actor]))
    target = facts['target']
    result['target_state'] = 'visible' if target in after.get('visible_enemies', {}) else 'unknown_not_visible'
    if result['target_state'] == 'visible':
        relation = after.get('relations', {}).get(actor, {}).get(target, {})
        result['target_legal_in_range_next'] = (
            relation.get('smac_attack_available') is True
            and relation.get('in_weapon_range') is True)
    return result


def behavior_summary(rows, arm):
    states = Counter(r['observed']['observation_status'] for r in rows)
    targets = Counter(r['observed']['target_state'] for r in rows)
    result = {'unit_steps': len(rows), 'next_observation_states': dict(states),
              'next_target_states': dict(targets)}
    measurable = [r['observed'] for r in rows if r['observed']['observation_status']=='actor_observed_alive']
    if arm == 'cooldown_kite':
        result.update(measurable_unit_steps=len(measurable),
                      near_stationary_steps=sum(r['near_stationary'] for r in measurable),
                      forward_progress_steps=sum(r['forward_progress'] for r in measurable),
                      nonpositive_forward_steps=sum(r['forward_projection'] <= 0 for r in measurable),
                      prediction_error_median=statistics.median(r['prediction_error'] for r in measurable) if measurable else None)
    else:
        result.update(cooldown_restart_proxy_steps=sum(r.get('cooldown_restart_proxy',False) for r in measurable),
                      observed_attack_orders=dict(Counter(r.get('observed_attack_order','unknown') for r in measurable)),
                      target_hp_decrease_steps=sum(r.get('target_net_hp_change',0)<0 for r in measurable))
    result['target_legal_in_range_next_steps'] = sum(r.get('target_legal_in_range_next',False) for r in measurable)
    return result


def stationary_sequences(rows):
    """Consecutive same-action near-stationary windows, preserving episode grouping."""
    chains, active = [], {}
    for row in sorted(rows, key=lambda r:(r['episode'], r['actor'], r['step'])):
        key = (row['episode'], row['actor'])
        previous = active.get(key, [])
        eligible = row['observed'].get('near_stationary') is True
        if previous and (not eligible or row['step'] != previous[-1]['step']+1
                         or row['action'] != previous[-1]['action']):
            if len(previous) >= 2:
                chains.append(previous)
            previous = []
        active[key] = previous+[row] if eligible else []
    chains.extend(chain for chain in active.values() if len(chain) >= 2)
    return [{'episode':chain[0]['episode'], 'actor':chain[0]['actor'],
             'action':chain[0]['action'], 'start_step':chain[0]['step'],
             'end_step':chain[-1]['step'], 'unit_steps':len(chain),
             'activation_ids':sorted({r['activation_id'] for r in chain})} for chain in chains]


def call_record(ep, aid, entries, end, behavior):
    """Preserve the online end reason; later observations only add evidence."""
    return {'episode':ep, 'activation_id':aid, 'slots':len(entries),
            'controlled_units':entries[0][1]['controlled_units'],
            'end_reason':end['reason'] if end else 'episode_terminal_without_end_marker',
            'observed_cooldown_restart_proxy':any(r['observed'].get('cooldown_restart_proxy',False) for r in behavior),
            'last_action_observation_by_actor':{r['actor']:r['observed'] for r in behavior},
            'behavior_rows':len(behavior)}


def analyze_run(path, epsilon=.05):
    path = Path(path).resolve()
    run = integrity.load_run(path)
    arm = run['run']['round3_experiment']['arm']
    integrity.require(arm in ARMS, 'unsupported run arm')
    command_rows, behavior_rows, calls, episode_rows = [], [], [], []
    for episode in run['episodes']:
        ep = episode['episode']
        trace = integrity.episode_trace(run, ep)
        eligible = sum(arm in proposals for proposals in trace['proposals'].values())
        episode_rows.append({'episode': ep, 'scenario_sha256': episode['scenario_sha256'],
                             'outcome': episode['outcome'], 'opportunity_steps': eligible,
                             'activations': len(trace['activations'])})
        for aid, entries in trace['activations'].items():
            call_behavior = []
            for step, window in entries:
                before = trace['observations'][step]['state']
                after_payload = trace['observations'].get(step+1)
                after = after_payload['state'] if after_payload is not None else None
                transition = trace['steps'][step]
                if after is not None:
                    integrity.require(after['game_loop'] == transition['feedback']['to_game_loop'], 'next observation interval')
                facts = window['execution_facts']
                for actor in window['controlled_units']:
                    action = transition['actions'][int(actor[1:])]
                    feedback = transition['feedback']['actors'][actor]
                    command = feedback.get('command')
                    common = {'episode': ep, 'step': step, 'activation_id': aid,
                              'slot': window['slot'], 'actor': actor,
                              'changed': actor in window['changed_units']}
                    command_rows.append({**common, 'action': action,
                        'submission': feedback['submission'],
                        'command_kind': command.get('kind') if command else None,
                        'command_target': command.get('target_unit') if command else None,
                        'command_target_tag':command.get('target_tag') if command else None,
                        'command_position':command.get('target_position') if command else None,
                        'observation_errors': feedback.get('observation_errors', [])})
                if arm == 'cooldown_kite':
                    participants = facts.get('moves', {})
                elif arm == 'shot_commit':
                    participants = {facts['actor']: {'target': facts['target']}}
                else:
                    participants = {actor: {'target': facts['target_assignments'][actor]}
                                    for actor in window['changed_units']}
                for actor, detail in participants.items():
                    feedback = transition['feedback']['actors'][actor]
                    command = feedback.get('command')
                    if arm != 'cooldown_kite' and command is not None:
                        # Feedback resolves names using post-step visibility. Tags
                        # remain comparable to the observed pre-command target.
                        target_tag = before['visible_enemies'][detail['target']]['tag']
                        integrity.require(command['kind'] == 'attack' and str(command['target_tag']) == str(target_tag),
                                          'attack command does not match proposed target')
                    if arm == 'cooldown_kite' and command is not None:
                        integrity.require(command['kind'] == 'move', 'kite did not submit move')
                    observed = (observed_move(before, after, actor, detail, epsilon)
                                if arm == 'cooldown_kite' else observed_attack(before, after, actor, detail['target']))
                    row = {'episode': ep, 'step': step, 'activation_id': aid,
                           'slot': window['slot'], 'actor': actor, 'target': detail['target'],
                           'action':transition['actions'][int(actor[1:])],
                           'changed': actor in window['changed_units'],
                           'transition_terminated': transition['terminated'], 'observed': observed}
                    if arm == 'precision_volley':
                        row['predicted_damage'] = facts.get('damage_model',{}).get('pairs',{}).get(actor,{}).get(detail['target'], {})
                    call_behavior.append(row)
                    behavior_rows.append(row)
            end = trace['window_ends'].get(aid)
            calls.append(call_record(ep, aid, entries, end, call_behavior))
    commands = Counter(r['submission'] for r in command_rows)
    changed_commands = Counter(r['submission'] for r in command_rows if r['changed'])
    return {
        'arm': arm, 'run_path': str(path),
        'input_sha256': {name: sha(path/name) for name in ['run.json','summary.json','manifest.json','episodes.json','events.jsonl']},
        'integrity': {'completed_run_and_round3_episode_audit': 'passed',
                      'scope': 'Recorded structure, command correspondence and package bounds; not source-state cloning'},
        'coverage': {'episodes': len(episode_rows), 'episodes_with_calls': sum(r['activations']>0 for r in episode_rows),
                     'no_call_episodes': [r['episode'] for r in episode_rows if not r['activations']],
                     'calls': len(calls), 'window_slots': sum(r['slots'] for r in calls)},
        'layer1_commands': {'controlled_unit_steps': len(command_rows),
                            'submission_counts': dict(commands), 'changed_submission_counts': dict(changed_commands),
                            'observed_error_unit_steps': sum(bool(r['observation_errors']) for r in command_rows)},
        'layer2_behavior': behavior_summary(behavior_rows, arm),
        'repeated_same_action_near_stationary_sequences': stationary_sequences(behavior_rows) if arm=='cooldown_kite' else [],
        'call_end_reasons': dict(Counter(r['end_reason'] for r in calls)),
        'calls_with_observed_cooldown_restart_proxy': sum(r['observed_cooldown_restart_proxy'] for r in calls),
        'end_reason_by_observed_proxy':{
            reason:dict(Counter('proxy_observed' if r['observed_cooldown_restart_proxy'] else 'proxy_not_observed'
                                for r in calls if r['end_reason']==reason))
            for reason in sorted({r['end_reason'] for r in calls})},
        'layer3_tactical_effect': {'status':'not_identified_by_this_analysis',
                                  'reason':'No isolated damage attribution or randomized per-call counterfactual; terminal wins are descriptive'},
        'terminal_outcomes':dict(Counter(r['outcome'] for r in episode_rows)),
        'episodes': episode_rows, 'calls': calls, 'command_rows':command_rows, 'behavior_rows':behavior_rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True, help='Directory containing base and candidate run directories')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--label', default='behavior_acceptance')
    parser.add_argument('--movement-epsilon', type=float, default=.05)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a new report path')
    if not math.isfinite(args.movement_epsilon) or args.movement_epsilon < 0:
        parser.error('movement epsilon must be finite and nonnegative')
    report = {'version':1, 'label':args.label, 'status':'complete',
              'analysis_script_sha256':sha(__file__),
              'semantics': {'movement_epsilon':args.movement_epsilon,
                'sample_unit':'Unit steps and calls are correlated within episode; descriptive counts, not independent sample success rates',
                'firing':'Cooldown restart is a firing proxy; observed orders are not hit confirmation',
                'target':'Not visible means unknown, not killed; HP changes are net team effects, not actor damage credit',
                'terminal':'Absent next observation on a terminal transition remains unknown',
                'end_reasons':'Online end reasons remain unchanged; later post-action evidence never retrospectively changes the stopping decision',
                'precision_scope':'Behavior rows cover changed-target attackers; command rows cover the full controlled set',
                'claim':'No promotion, method-effectiveness or win-rate improvement claim from behavior counts'},
              'runs':{}}
    for arm in ARMS:
        report['runs'][arm] = analyze_run(args.runs/arm, args.movement_epsilon)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({arm: {key: run[key] for key in ['coverage','layer1_commands','layer2_behavior','call_end_reasons']}
                      for arm,run in report['runs'].items()}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
