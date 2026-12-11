"""Independent A0 old/repaired execution and progress-feedback audit.

All metrics are descriptive. This does not certify collision-free pathing,
damage avoidance, population reliability, or a method-level win improvement.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from skill_evolution.round3 import audit as integrity
from skill_evolution.behavior_acceptance import analysis

ARMS = ('base', 'kite_old', 'kite_repaired')
EPSILON, BLOCK_STEPS = .05, 4
require = integrity.require


def check_old_repaired_prefix(old, repaired):
    require(old['manifest'] == repaired['manifest'], 'old/repaired manifest mismatch')
    rows = []
    for before, after in zip(old['episodes'], repaired['episodes']):
        ep = before['episode']
        for key in ('episode', 'scenario_sha256', 'initial_state_sha256'):
            require(before[key] == after[key], 'old/repaired episode identity: ' + key)
        ot, nt = integrity.episode_trace(old, ep), integrity.episode_trace(repaired, ep)
        require(ot['start'] == nt['start'], 'old/repaired start mismatch')
        limit = min(len(ot['steps']), len(nt['steps']))
        differences = [s for s in range(limit) if ot['steps'][s]['actions'] != nt['steps'][s]['actions']]
        first = differences[0] if differences else None
        if first is None:
            require(len(ot['steps']) == len(nt['steps']), 'length differs without actual action divergence')
            require(ot['observations'] == nt['observations'] and ot['steps'] == nt['steps'],
                    'whole execution differs without actual action divergence')
            require(before['outcome'] == after['outcome'], 'no-action-divergence outcome mismatch')
        else:
            for s in range(first + 1):
                require(ot['observations'][s] == nt['observations'][s],
                        f'old/repaired observation prefix mismatch ep={ep},step={s}')
                if s < first:
                    require(ot['steps'][s] == nt['steps'][s],
                            f'old/repaired transition prefix mismatch ep={ep},step={s}')
        rows.append({'episode': ep, 'scenario_sha256': before['scenario_sha256'],
                     'first_actual_action_difference_step': first,
                     'observed_prefix_through_divergence_passed': True,
                     'old_outcome': before['outcome'], 'repaired_outcome': after['outcome'],
                     'delta_win': int(after['outcome'] == 'win') - int(before['outcome'] == 'win'),
                     'meaning': 'Observed execution prefix, not hidden engine-state cloning'})
    return {'status': 'passed', 'episodes': rows,
            'episodes_with_action_changes': sum(r['first_actual_action_difference_step'] is not None for r in rows),
            'descriptive_net_wins': sum(r['delta_win'] for r in rows)}


def expected_outcomes(trace, step):
    """Derive expected feedback from the previous actual selected kite moves."""
    if step == 0:
        return {}
    prior_window = trace['routers'][step-1]['window']
    prior_moves = prior_window['execution_facts'].get('moves', {}) if prior_window else {}
    before = trace['observations'][step-1]['state']
    current = trace['observations'][step]['state']
    feedback = current.get('last_action_result') or {}
    require(feedback == trace['steps'][step-1]['feedback'], 'last_action_result/actual transition mismatch')
    result = {}
    for actor, move in prior_moves.items():
        action = trace['steps'][step-1]['actions'][int(actor[1:])]
        item = {'actor': actor, 'action': action,
                'from_loop': before['game_loop'], 'to_loop': current['game_loop']}
        own = current['allies'].get(actor)
        if own is None or not own.get('alive'):
            item['status'] = 'unknown_actor_missing_or_dead'
        elif current['game_loop'] - before['game_loop'] != before['step_mul'] or current['step_mul'] != before['step_mul']:
            item['status'] = 'unknown_nonadjacent_observation'
        else:
            response = feedback.get('actors', {}).get(actor, {})
            matched = (feedback.get('from_game_loop') == before['game_loop']
                       and feedback.get('to_game_loop') == current['game_loop']
                       and feedback.get('response_mapping') == 'exact'
                       and response.get('requested_action_id') == str(action)
                       and response.get('submission') == 'accepted'
                       and (response.get('command') or {}).get('kind') == 'move')
            if not matched:
                item['status'] = 'unknown_unconfirmed_command'
            else:
                measured = analysis.observed_move(before, current, actor, move, EPSILON)
                projection = measured['forward_projection']
                item.update(displacement=measured['displacement'], forward_projection=projection)
                if projection <= EPSILON:
                    item.update(status='observed_no_progress',
                                blocked_until_loop=current['game_loop'] + BLOCK_STEPS*current['step_mul'])
                else:
                    item['status'] = 'observed_progress'
        result[actor] = item
    return result


def check_guard(repaired):
    rows, outcome_counts = [], Counter()
    filtered_steps, filtered_calls, fallback_same_direction = [], set(), []
    for episode in repaired['episodes']:
        ep = episode['episode']
        trace = integrity.episode_trace(repaired, ep)
        blocked = {}
        for step, decision in trace['decisions'].items():
            state = trace['observations'][step]['state']
            loop = state['game_loop']
            diagnostic = decision.get('behavior_repair')
            require(diagnostic is not None and diagnostic.get('repair_enabled') is True,
                    'missing enabled repair telemetry')
            require(diagnostic['version'] == 'kite-observed-progress-v1'
                    and diagnostic['progress_epsilon'] == EPSILON
                    and diagnostic['block_steps'] == BLOCK_STEPS, 'repair contract drift')
            live = {a for a,u in state['allies'].items() if u.get('alive')}
            blocked = {a: {move: end for move,end in moves.items() if end > loop}
                       for a,moves in blocked.items() if a in live}
            blocked = {a:moves for a,moves in blocked.items() if moves}
            expected = expected_outcomes(trace, step)
            observed = diagnostic['outcomes']
            require(len(observed) == len(expected), 'guard outcome coverage mismatch')
            require(len({x['actor'] for x in observed}) == len(observed), 'duplicate guard actor')
            for event in observed:
                target = expected.get(event['actor'])
                require(target is not None, 'guard learned from an unexecuted proposal')
                for key,value in target.items():
                    require(math.isclose(event.get(key, float('inf')), value, rel_tol=1e-10, abs_tol=1e-10)
                            if isinstance(value, float) else event.get(key) == value,
                            'guard observed outcome mismatch: ' + key)
                outcome_counts[event['status']] += 1
                if event['status'] == 'observed_no_progress':
                    blocked.setdefault(event['actor'], {})[str(event['action'])] = event['blocked_until_loop']
                    rows.append({'episode': ep, 'step': step, **event})
            require(blocked == diagnostic['blocked_until'], 'guard block memory/expiry mismatch')
            menu = state.get('movement_candidates', {})
            exclusions = {a: sorted([x for x in menu.get(a,{}) if x in directions], key=int)
                          for a,directions in blocked.items()}
            exclusions = {a: moves for a,moves in exclusions.items() if moves}
            for attempt in diagnostic['proposal_filtering']:
                require(attempt['excluded_directions'] == exclusions, 'proposal filtering missed blocked direction')
            window = trace['routers'][step]['window']
            moves = window['execution_facts'].get('moves', {}) if window else {}
            for actor in moves:
                action = str(trace['steps'][step]['actions'][int(actor[1:])])
                require(action not in blocked.get(actor, {}), 'active kite executed a blocked direction')
            if exclusions:
                current_call = window['activation_id'] if window else None
                ending = trace['routers'][step]['window_end']
                ended_call = ending['activation_id'] if ending else None
                for aid in (current_call, ended_call):
                    if aid is not None:
                        filtered_calls.add((ep,aid))
                filtered_steps.append({'episode': ep, 'step': step, 'excluded_directions': exclusions,
                                       'current_activation': current_call, 'ending_activation': ended_call,
                                       'selected_kite_moves': {a: trace['steps'][step]['actions'][int(a[1:])] for a in moves}})
            for actor, directions in blocked.items():
                action = str(trace['steps'][step]['actions'][int(actor[1:])])
                if action in directions and actor not in moves:
                    if window:
                        require(int(action) == window['baseline_actions'][int(actor[1:])],
                                'non-kite blocked-direction action is not BASE')
                    fallback_same_direction.append({'episode':ep,'step':step,'actor':actor,'action':int(action),
                                                    'meaning':'BASE action is explicitly outside guard control'})
    return {'status': 'passed', 'outcome_counts': dict(outcome_counts),
            'no_progress_events': rows,
            'steps_with_menu_exclusions': len(filtered_steps),
            'calls_with_menu_exclusions_while_active_or_ending': len(filtered_calls),
            'filtered_steps': filtered_steps, 'baseline_same_blocked_direction_steps': fallback_same_direction,
            'blocked_kite_direction_violations': 0,
            'contract': 'Guard filters kite proposals only; a BASE action in the same direction is not a violation.'}


def audit(study, split):
    study = Path(study).resolve()
    protocol = integrity.read(study/'protocol.json')
    execution = integrity.read(study/(split+'_execution_status.json'))
    require(protocol['phase'] == 'a0', 'not an A0 study')
    require(execution['status'] == 'complete', 'split execution incomplete')
    require(execution['protocol_sha256'] == analysis.sha(study/'protocol.json'), 'execution/protocol hash mismatch')
    require(all(analysis.sha(ROOT/rel) == value for rel,value in protocol['source_hashes'].items()),
            'frozen execution source drift')
    runs = {arm:integrity.load_run(study/split/arm) for arm in ARMS}
    for arm,run in runs.items():
        require(run['run']['behavior_repair']['arm'] == arm, 'variant metadata mismatch')
        require(run['run']['behavior_repair']['protocol_sha256'] == analysis.sha(study/'protocol.json'),
                'run/protocol mismatch')
        require(run['manifest']['sha256'] == protocol['splits'][split]['manifest_sha256'], 'split manifest mismatch')
    comparisons = {arm:integrity.compare(study/split/'base', study/split/arm)
                   for arm in ('kite_old','kite_repaired')}
    behavior = {arm:analysis.analyze_run(study/split/arm) for arm in ARMS}
    prefix = check_old_repaired_prefix(runs['kite_old'], runs['kite_repaired'])
    guard = check_guard(runs['kite_repaired'])
    return {'version':1, 'status':'complete', 'phase':'a0', 'split':split,
            'audit_script_sha256':analysis.sha(__file__),
            'behavior_analysis_sha256':analysis.sha(analysis.__file__),
            'protocol_sha256':analysis.sha(study/'protocol.json'),
            'all_frozen_sources_verified':True,
            'games':sum(len(run['episodes']) for run in runs.values()),
            'old_repaired_prefix':prefix, 'guard':guard, 'behavior':behavior,
            'base_comparisons':comparisons,
            'limitations':['Unit steps and calls are correlated within scenarios.',
                'Regression scene is previously observed and is not a held-out efficacy test.',
                'First-attempt blocking and all BASE behavior remain outside the feedback repair guarantee.',
                'Observed-prefix agreement is not hidden engine-state cloning.',
                'Damage avoidance and population reliability are not identified here.',
                'Complete-game wins, intervals and p values from the reused comparison are descriptive; no selection or promotion.'],
            'training_started':False, 'default_policy_replaced':False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--split', choices=('regression','fresh'), required=True)
    args = parser.parse_args()
    output = args.study/(args.split+'_audit.json')
    if output.exists():
        parser.error('Audit output already exists; refusing overwrite')
    report = audit(args.study,args.split)
    with output.open('x') as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status':report['status'],'split':args.split,'games':report['games'],
        'guard':{key:report['guard'][key] for key in ['outcome_counts','steps_with_menu_exclusions',
          'calls_with_menu_exclusions_while_active_or_ending','blocked_kite_direction_violations']},
        'old_repaired_prefix':{key:report['old_repaired_prefix'][key] for key in
          ['status','episodes_with_action_changes','descriptive_net_wins']},
        'behavior':{arm:{key:r[key] for key in ['coverage','layer2_behavior','repeated_same_action_near_stationary_sequences']}
                    for arm,r in report['behavior'].items()}},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
