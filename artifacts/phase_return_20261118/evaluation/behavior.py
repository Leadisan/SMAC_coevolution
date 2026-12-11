"""Count decisions strictly after the bound owner's first cooldown move, within one invocation."""
from collections import Counter


def choice(action, target):
    if action == 1:
        return 'stop'
    if 2 <= action <= 5:
        return 'move'
    if action == 6 + target:
        return 'bound_attack'
    if action >= 6:
        return 'other_attack'
    return 'noop'


def record_choice(counts, prefix, row):
    action = choice(row['owner_action'], row['target'])
    counts[prefix + '_steps'] += 1
    counts[prefix + '_' + action] += 1
    counts[prefix + '_bound_reset'] += row['bound_attack_reset']
    counts[prefix + '_any_attack_reset'] += row['ready_attack_reset']
    counts[prefix + '_reset_without_attack'] += bool(row['cooldown_reset'] and row['owner_action'] < 6)
    counts[prefix + '_censored_by_death'] += row['cooldown_reset'] is None
    counts[prefix + '_accepted_commands'] += row['native_submissions'][row['owner']] == 'accepted'


def summarize(rows, windows):
    counts = Counter()
    for window in windows.values():
        for row in window:
            counts['owner_choice_' + choice(row['owner_action'], row['target'])] += 1
            counts['owner_action_' + str(row['owner_action'])] += 1
        cold = [i for i,r in enumerate(window) if 2 <= r['owner_action'] <= 5 and r['owner_cd'] > 8 and r['native_submissions'][r['owner']]=='accepted']
        if not cold:
            counts['invocations_without_cooldown_move'] += 1
            continue
        m = cold[0]
        first_move = window[m]
        counts['move_windows'] += 1
        counts['first_cooldown_move_accepted'] += first_move['native_submissions'][first_move['owner']]=='accepted'
        after = window[m+1:]
        eligible = [r for r in after if r['owner_cd'] <= 8 and r['masks'][r['owner']][6+r['target']]]
        for row in eligible:
            record_choice(counts, 'eligible', row)
            record_choice(counts, 'eligible_exit' if row['option_end'] else 'eligible_pre_exit', row)
        if eligible and first_move['route'] is not None:
            motion=first_move['route']['displaced']
            if motion is not None:
                counts['eligible_first_move_displaced' if motion else 'eligible_first_move_stationary'] += 1
                if any(r['bound_attack_reset'] for r in eligible):
                    counts['success_first_move_displaced' if motion else 'success_first_move_stationary'] += 1
        if eligible:
            counts['eligible_windows'] += 1
            record_choice(counts, 'first_eligible', eligible[0])
            counts['successful_windows'] += any(r['bound_attack_reset'] for r in eligible)
            counts['accepted_successful_windows'] += any(r['bound_attack_reset'] and r['native_submissions'][r['owner']]=='accepted' for r in eligible)
            counts['eligible_windows_without_bound_reset'] += not any(r['bound_attack_reset'] for r in eligible)
            counts['eligible_windows_no_bound_selection'] += not any(r['owner_action']==6+r['target'] for r in eligible)
        else:
            counts['move_windows_without_eligible'] += 1
            counts['no_eligible_end_' + window[-1]['option_end']] += 1
            counts['move_at_exit'] += not after
            counts['no_eligible_any_ready_bound_illegal'] += any(r['owner_cd']<=8 for r in after)
        counts['all_invocations_later_bound_reset'] += any(r['bound_attack_reset'] for r in after)
        final = window[-1]
        # Following joint action of the former owner is measurable even when the next
        # row describes another unit. Its cooldown then is unobserved.
        following = rows[final['step']:final['step']+1]
        if following:
            r = following[0]
            owner = final['owner']
            source = 'reinvoked' if r['owner']==owner else 'rule'
            counts['post_exit_first_'+source+'_steps'] += 1
            counts['post_exit_first_'+source+'_'+choice(r['actions'][owner], final['target'])] += 1
        else:
            counts['post_exit_terminal'] += 1
    counts['games_without_postmove_bound_opportunity'] = int(counts['eligible_windows'] == 0)
    return counts
