"""Directly assign the completed four-step window's scalar to its first choice."""
from collections import Counter


def label(rows, loss_weight):
    # rows contains only transitions of active options in a single rollout batch.
    hist = Counter()
    for i, first in enumerate(rows):
        first['joint_signal'] = 0.
        if not first['first_competition']:
            continue
        hist['first_decisions'] += 1
        key = (first['episode'], first['invocation'])
        window = []
        for current in rows[i:i + 4]:
            if (current['episode'], current['invocation']) != key:
                break
            window.append(current)
            if current['window_end']:
                break
        if not window[-1]['window_end'] or window[-1]['window_end'] == 'time_limit':
            hist['censored_batch_or_time_limit'] += 1
            continue
        end = window[-1]
        # Health values have one fixed denominator: the bound owner's maximum HP+shield.
        loss = min(1., max(0., first['hp_ratio_before'] - end['hp_ratio_after'])) if end['alive_after'] else 1.
        joined = bool(first['physical_drop'] and end['alive_after'] and any(x['explicit_return'] for x in window[1:]))
        first['joint_outcome'] = dict(completed=True, J=int(joined), L=loss, end_step=end['env_step'],
                                      reason=end['window_end'])
        first['joint_signal'] = float(joined) - loss_weight * loss
        hist['labeled_windows'] += 1
        hist['first_physical_drop'] += first['physical_drop']
        hist['joint_success'] += joined
        hist['completed_owner_dead'] += not end['alive_after']
        hist['positive_signal'] += first['joint_signal'] > 0
        hist['negative_signal'] += first['joint_signal'] < 0
    return hist
