"""Fit a public, first-opportunity decision tree from paired development games.

Each training row contains six whole-game outcomes for the same opening and
pre-decision history. Only the features logged before the first possible
assignment are inputs to the tree. No trainable parameters survive across fits.
"""
from collections import Counter
from math import isfinite

from paper_coev.protocol import assert_paired
from .evidence import _alignment
from .routing import FEATURES, MODES, choose, validate

MIN_LEAF = 16
MIN_GAIN = 2
FOLDS = 4


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _entry(trace, k, mode):
    events = [(t, frame['meta']['routing'][k]) for t, frame in enumerate(trace)
              if k in frame.get('meta', {}).get('routing', {})]
    _check(len(events) <= 1, 'duplicate first routing decision')
    roles = [t for t, frame in enumerate(trace) if k in frame.get('roles', ())]
    if not events:
        _check(not roles, 'assigned without routing decision')
        return None
    t, event = events[0]
    _check(t < len(trace)-1 and event['at'] == t and event['mode'] == mode,
           'wrong intervention or decision time')
    if mode == 'skip':
        _check(not roles, 'skipped skill acted')
    elif mode in ('delay', 'delay_single'):
        _check(not roles or roles[0] >= t+3, 'early delayed role')
    elif 'roles' in trace[t]:
        _check(roles and roles[0] == t, 'first assignment mismatch')
    x = event['features']
    _check(set(x) == set(FEATURES) and all(type(v) in (int, float) and isfinite(v) for v in x.values()),
           'invalid public feature vector')
    return t, x


def _paired_rows(records, k):
    _check(k in ('2', '3') and set(records) == set(MODES), 'incomplete intervention matrix')
    ref = records['direct']
    n = len(ref['episodes'])
    for mode in MODES:
        rec = records[mode]
        assert_paired(ref, rec)
        outcomes = [e['won'] for e in rec['episodes']]
        _check(all(w in (0, 1) for w in outcomes) and rec.get('n', n) == n
               and rec.get('outcomes', outcomes) == outcomes and rec.get('wins', sum(outcomes)) == sum(outcomes)
               and rec.get('panel_sha256') == ref.get('panel_sha256')
               and rec.get('steps', {}).get('test_eval', 0) == 0, 'wrong development panel or outcomes')
    # The same case is always in the same fold across modes and candidate depths.
    order = sorted(range(n), key=lambda i: ref['episodes'][i]['case_id'])
    excluded = Counter()
    rows = []
    idle = idle_wins = 0
    for rank, i in enumerate(order):
        games = [records[m]['episodes'][i] for m in MODES]
        outcomes = tuple(int(e['won']) for e in games)
        traces = [e['planner_telemetry']['trace'] for e in games]
        entries = [_entry(trace, k, mode) for trace, mode in zip(traces, MODES, strict=True)]
        if all(e is None for e in entries):
            # With no trigger, there is no intervention to learn from.
            if len(set(outcomes)) != 1:
                excluded['inactive_outcome'] += 1
            else:
                idle += 1
                idle_wins += outcomes[0]
            continue
        if None in entries or len({e[0] for e in entries}) != 1:
            excluded['entry_mismatch'] += 1
            continue
        at, features = entries[0]
        reason = next((err for trace in traces[1:] if (err := _alignment(traces[0], trace, at))), None)
        if reason:
            excluded[reason] += 1
        elif any(e[1] != features for e in entries[1:]):
            excluded['feature_mismatch'] += 1
        else:
            rows.append((features, outcomes, rank % FOLDS))
    _check(sum(excluded.values())*50 <= n, f'too many unmatched pre-decision histories: {dict(excluded)}')
    return rows, idle, idle_wins, dict(excluded)


def _counts(rows):
    return [sum(y[j] for _, y, _ in rows) for j in range(len(MODES))]


def _constant(counts):
    # Ties favor direct use, then the protocol's fixed mode order.
    return dict(mode=MODES[counts.index(max(counts))])


def _grow(rows, depth):
    """Greedy splits score complete paired wins, with stable feature and cut order."""
    totals = _counts(rows)
    if not depth or len(rows) < 2*MIN_LEAF:
        return _constant(totals)
    best_score = (max(totals)+MIN_GAIN, 0)
    split = None
    for name in FEATURES:
        ordered = sorted(rows, key=lambda r: r[0][name])
        left, right = [0]*len(MODES), totals.copy()
        for i, (x, y, _) in enumerate(ordered, start=1):
            if len(rows)-i < MIN_LEAF:
                break
            for j, w in enumerate(y):
                left[j] += w
                right[j] -= w
            a, b = x[name], ordered[i][0][name]
            if i < MIN_LEAF or a == b:
                continue
            score = (max(left)+max(right), min(i,len(rows)-i))
            if score > best_score:
                mid = .5*a + .5*b
                split = name, mid if a <= mid < b else a, ordered, i
                best_score = score
    if split is None:
        return _constant(totals)
    name, cut, ordered, i = split
    return dict(feature=name, cut=cut, left=_grow(ordered[:i], depth-1),
                right=_grow(ordered[i:], depth-1))


def _wins(tree, rows):
    return sum(y[MODES.index(choose(tree, x))] for x,y,_ in rows)


def _select(rows):
    score = [0, 0, 0]
    for fold in range(FOLDS):
        train = [row for row in rows if row[2] != fold]
        held = [row for row in rows if row[2] == fold]
        for d in range(3):
            score[d] += _wins(_grow(train,d), held)
    # Require a margin over both the cross-fitted constant and the strongest
    # hindsight constant. A second split level must justify its extra complexity.
    depth = 0
    threshold = max(score[0], max(_counts(rows)))
    for d in (1,2):
        if score[d] >= threshold + MIN_GAIN:
            depth, threshold = d, score[d]
    return depth, score


def _leaves(tree, rows, prefix=''):
    if 'mode' in tree:
        return [dict(path=prefix, mode=tree['mode'], n=len(rows), wins_by_mode=dict(zip(MODES,_counts(rows))))]
    left, right = [], []
    for row in rows:
        (left if row[0][tree['feature']] <= tree['cut'] else right).append(row)
    return _leaves(tree['left'],left,prefix+'L') + _leaves(tree['right'],right,prefix+'R')


def fit(records, k):
    """Return an executable tree, the strongest fixed intervention and fit diagnostics."""
    rows, idle, idle_wins, excluded = _paired_rows(records, k)
    totals = [sum(int(e['won']) for e in records[m]['episodes']) for m in MODES]
    # The constant comparator is selected on all starts. Only strictly matched
    # histories can teach the tree to vary the intervention with observed context.
    best = _constant(totals)
    depth, scores = _select(rows)
    tree = _grow(rows, depth) if depth else best
    validate(tree)
    fixed = MODES.index(best['mode'])
    deltas = [y[MODES.index(choose(tree,x))]-y[fixed] for x,y,_ in rows]
    evidence = dict(
        n=len(records['direct']['episodes']), eligible=len(rows), inactive=idle, excluded=excluded,
        fixed_wins=dict(zip(MODES,totals)), matched_tree_wins=idle_wins+_wins(tree,rows),
        matched_best_wins=idle_wins+_counts(rows)[fixed], saved=deltas.count(1), lost=deltas.count(-1),
        eligible_oof_wins_by_depth=scores, depth_cap=depth, leaves=_leaves(tree,rows),
        note='Development only. OOF model selection uses eligible starts in four folds. '
             'Matched totals include unchanged inactive games. Fixed totals cover all starts. '
             'Blind games are required to assess generalization after team changes.')
    return dict(tree=tree, best=best, evidence=evidence)
