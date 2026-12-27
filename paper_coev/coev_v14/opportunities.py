"""Descriptive evidence from paired public decision histories and archived PPO episodes."""
from collections import Counter, defaultdict
from math import ceil

from paper_coev.protocol import assert_paired
from paper_coev.coev_v13.archive import read_episode, validate_archive
from paper_coev.coev_v13.evidence import _alignment, tel


_OUTCOMES = ('WW', 'LL', 'LW', 'WL')
_SKILLS = ('1', '2', '3')


def _check_source(record, skill):
    if skill not in _SKILLS or record.get('steps', {}).get('test_eval', 0):
        raise ValueError('expected a development or training record and a valid skill')


def _decisions(e):
    frames = tel(e)['trace']
    if (len(frames) != e['ep_len'] + 1 or not e['ep_len'] or frames[-1]['commands']
            or any(f['step'] != i for i, f in enumerate(frames))
            or any(len(f['commands']) != 5 or len(f['roles']) != 5 for f in frames[:-1])):
        raise ValueError('invalid public decision clock')
    return frames


def _visits(frames):
    """Coarsen only public physical conditions. No policies, future events or outcome labels."""
    visits = defaultdict(list)
    for f in frames[:-1]:
        key = (f['alive'], ceil(sum(f['hp'])), int(f['radius']//3),
               sum(x >= 0 for x in f['enemy']), f['ready'], f['joint'])
        visits[key].append(f['step'])
    return visits


def _longest(times):
    previous, current, best = -2, 0, 0
    for t in times:
        current = current + 1 if t == previous+1 else 1
        best = max(best, current)
        previous = t
    return best


def _collect(bucket, present, absent, index, outcome, divergence, horizon):
    """One observation per state and opening, even after many revisits."""
    shared = tail = 0
    for key in present.keys() - absent.keys():
        times = present[key]
        if times[0] <= divergence:
            raise ValueError('state difference before first command change')
        inside = [t for t in times if t < horizon]
        shared += bool(inside)
        tail += not inside
        row = bucket[key]
        row[outcome] += 1
        row['shared'] += bool(inside)
        row['frames'] += len(inside)
        run = _longest(inside)
        row['sustained'] += run >= 2
        # Earliest example among equal sustained runs. Include the first changed
        # command and first visit so the model can inspect both complete paths.
        if 'example' not in row or run > row['example'][-1]:
            row['example'] = [index, divergence, times[0], run]
    return shared, tail


def _ranked(bucket, before, after, absent):
    # Separate panel-wide absence from an opening-specific reach difference.
    order = sorted(bucket, key=lambda k: (-bucket[k]['shared'], -bucket[k]['sustained'],
                                         -sum(bucket[k][a] for a in _OUTCOMES), k))
    unseen = [k for k in order if not absent[k]]
    rows = []
    for key in dict.fromkeys([*order[:5], *unseen[:2]]):
        v = bucket[key]
        rows.append([list(key), before[key], after[key], [v[a] for a in _OUTCOMES],
                     v['shared'], v['frames'], v['sustained'], v['example']])
    return dict(distinct=len(order), absent_across_opposite_panel=len(unseen), rows=rows)


def _common_target(frame, j):
    return any(i != j and mask & frame['legal'][j] for i, mask in enumerate(frame['legal']))


def _peer_changes(a, b, skill, at, horizon, releases):
    """Match identities by slot and compare only non-focal live peers on the shared clock."""
    events = {}
    initial = {j for j in range(5) if skill in (a[at]['roles'][j], b[at]['roles'][j])}
    released = set()
    for t in range(at+1, horizon):
        x, y = a[t], b[t]
        for j, role in enumerate(y['roles']):
            if y['hp'][j] <= 0:
                continue
            if b[t-1]['roles'][j] == skill and role != skill:
                events.setdefault('to_base' if role == 'base' else 'to_other', [t, j])
                # A whole-team intervention can leave no independent peer at entry.
                # Keep its released members separate from the peer comparison.
                if j not in released:
                    released.add(j)
                    unit = ('stalker','zealot','colossus')[b[0]['types'][j]]
                    row = releases[unit]
                    row['slots'] += 1
                    row['to_option'] += role != 'base'
                    if x['hp'][j] > 0:
                        row['both_alive'] += 1
                        old_joint, new_joint = _common_target(x, j), _common_target(y, j)
                        row['gain'] += new_joint and not old_joint
                        row['loss'] += old_joint and not new_joint
                        row['different_command'] += x['commands'][j] != y['commands'][j]
            if j in initial or skill in (role, x['roles'][j]) or x['hp'][j] <= 0:
                continue
            events.setdefault('peer', [t, j])
            if role != x['roles'][j]:
                events.setdefault('owner', [t, j])
            if x['commands'][j] != y['commands'][j]:
                events.setdefault('command', [t, j])
                if t-at <= 8:
                    events.setdefault('command_by8', [t, j])
            if y['legal'][j] & ~x['legal'][j]:
                events.setdefault('added_target', [t, j])
            if x['legal'][j] & ~y['legal'][j]:
                events.setdefault('lost_target', [t, j])
    return events


def summarize(old, new, skill):
    """Compare matched full-game development episodes, with chronology checked per opening."""
    for source in (old, new):
        _check_source(source, skill)
    assert_paired(old, new)
    before, after = Counter(), Counter()
    gains, losses = defaultdict(Counter), defaultdict(Counter)
    counts = {o: Counter() for o in _OUTCOMES}
    examples = {}
    releases = defaultdict(Counter)
    for i, (left, right) in enumerate(zip(old['episodes'], new['episodes'], strict=True)):
        a, b = _decisions(left), _decisions(right)
        u, v = _visits(a), _visits(b)
        before.update(u.keys())
        after.update(v.keys())
        outcome = ''.join('W' if e['won'] else 'L' for e in (left, right))
        c = counts[outcome]
        c['n'] += 1
        c['active'] += any(skill in f['roles'] for f in b[:-1])
        horizon = min(len(a), len(b))-1
        d = next((t for t in range(horizon) if a[t]['commands'] != b[t]['commands']), None)
        if _alignment(a, b, horizon-1 if d is None else d):
            c['unaligned'] += 1
            continue
        if d is None:
            c['same' if len(a) == len(b) else 'unaligned'] += 1
            continue
        changed = [j for j in range(5) if a[d]['commands'][j] != b[d]['commands'][j]]
        owners = {b[d]['roles'][j] for j in changed}
        if owners != {skill}:
            c['mixed' if skill in owners else 'other'] += 1
            continue
        c['focal'] += 1
        gained, later = _collect(gains, v, u, i, outcome, d, horizon)
        lost, earlier = _collect(losses, u, v, i, outcome, d, horizon)
        c.update(gained=int(gained > 0), lost=int(lost > 0),
                 new_tail=int(later > 0), old_tail=int(earlier > 0))
        events = _peer_changes(a, b, skill, d, horizon, releases)
        c.update(events.keys())
        if outcome not in examples:
            examples[outcome] = dict(index=i, first_command=d, slots=changed,
                                     first_event_step_slot=events)
    fields = ('n', 'active', 'same', 'unaligned', 'other', 'mixed', 'focal',
              'gained', 'lost', 'new_tail', 'old_tail', 'peer', 'owner', 'command',
              'command_by8', 'added_target', 'lost_target', 'to_base', 'to_other')
    return dict(
        skill=skill, columns=list(fields),
        games={o:[c[k] for k in fields] for o,c in counts.items()},
        first_examples=examples,
        release_by_type=dict(releases),
        new_only=_ranked(gains, before, after, before),
        old_only=_ranked(losses, before, after, after),
        legend=(
            'Old to new outcome order WW LL LW WL. Counts are games. active means new uses skill. '
            'same = identical commands, unaligned = no comparable prefix. At first differing command '
            'the new owners of changed slots are other, mixed, or focal skill alone. Only focal cases '
            'contribute subsequent effects, after that command, without attributing causality. '
            'gained/lost = a coarse state seen only on one path in that pair while both still act. '
            'Tail = any exclusive state first visited after the shorter path stops. '
            'Peer = same live slot outside focal control on both paths at divergence and at that time. '
            'Owner, command, command_by8 (within 8 steps of divergence), '
            'added/lost legal target compare such slots. to_base/other = new-path adjacent live '
            'handoff from skill to base/another option. Peer and handoff observations use shared clocks. '
            'release_by_type counts each released slot once per game at its first live exit. '
            'Of those alive on both paths, gain/loss compares having any common legal target '
            'with a teammate at that step. '
            'Rows = [[alive,ceil summed vitality,floor radius/3,visible enemy count,legal attackers,'
            'max common attackers],old and new whole-panel games,exclusive games by outcome incl tail,'
            'exclusive games before shorter end,frames there,games sustaining >=2 consecutive such frames,'
            '[zero-based paired index,first command difference,first visit,longest shared-clock run]]. '
            'Top five by shared coverage plus two most frequent absent from opposite panel. '
            'Absence in this sample does not establish impossibility. Visibility and legal attacks '
            'do not reveal kills or hits. Changes may reflect shifted timing or match length.'
        ))


def _stream(e):
    if e['reset'] == 0:
        return 'common_start'
    return 'counts_layout' if e['env'] < 4 else ('layout' if e['env'] < 6 else 'natural')


def _contact(frames, skill, older, entries):
    """Validate the index and distinguish overlap, ordering and live slot transfers."""
    first = {}
    result = {k:Counter() for k in older}
    previous = None
    for t, f in enumerate(frames[:-1]):
        if f['step'] != t or len(f['roles']) != 5 or len(f['commands']) != 5:
            raise ValueError('bad training clock')
        roles = f['roles']
        owners = set(roles) - {'base'}
        for k in owners:
            first.setdefault(k, t)
        if skill in owners:
            for k in owners.intersection(older):
                result[k]['parallel_frames'] += 1
        if previous is not None:
            for j, (old, new) in enumerate(zip(previous, roles, strict=True)):
                if f['hp'][j] <= 0:
                    continue
                if old in result and new == skill:
                    result[old]['into'] += 1
                if old == skill and new in result:
                    result[new]['back'] += 1
        previous = roles
    if first != entries:
        raise ValueError('training entry index mismatch')
    return result


def training_summary(receipt, skill):
    """Contacts by earlier partner and reset stream. Do not classify cuts as losses."""
    _check_source(receipt, skill)
    validate_archive(receipt)
    older = _SKILLS[:_SKILLS.index(skill)]
    counts = defaultdict(Counter)
    examples = {}
    for e in receipt['archive']['episodes']:
        stream = _stream(e)
        status = 'cut' if e['win'] is None else 'complete'
        entry = e['entries']
        active = skill in entry
        co = set(older).intersection(entry)
        detail = {}
        if active and co:
            frames = read_episode(receipt, e['i'])
            detail = _contact(frames, skill, older, entry)
        c = counts[(stream, status)]
        c.update(episodes=1, wins=int(e['win'] is True), active=int(active),
                 with_any_old=int(active and bool(co)))
        for partner in older:
            both = active and partner in co
            events = detail.get(partner, Counter())
            facts = dict(old=int(partner in co), both=int(both),
                         before=int(both and entry[partner] < entry[skill]),
                         parallel=int(bool(events['parallel_frames'])),
                         into=int(bool(events['into'])), back=int(bool(events['back'])),
                         separate=int(both and not events), parallel_frames=events['parallel_frames'])
            for label, value in facts.items():
                c[partner+'_'+label] += value
            if both and status == 'complete':
                for label in ('into', 'back', 'parallel', 'separate'):
                    if facts[label]:
                        examples.setdefault(partner+'_'+label, e['i'])
    fields = ['episodes', 'wins', 'active', 'with_any_old']
    for k in older:
        fields.extend(k+'_'+x for x in ('old','both','before','parallel','into','back',
                                         'separate','parallel_frames'))
    rows = {s:{} for s in ('complete','cut')}
    for (stream,status), c in sorted(counts.items()):
        rows[status][stream] = [None if k == 'wins' and status == 'cut' else c[k] for k in fields]
    return dict(
        skill=skill, columns=fields, **rows, first_complete_index=examples,
        fallback_resets=receipt['stats'].get('fallback_resets'),
        legend=(
            'PPO episodes by reset stream. Each worker starts with a common reset. Then 0-3 target '
            'counts and layout, 4-5 layout, 6-7 natural. Targets can be unrestricted or fall back. '
            'Cut rows are incomplete. active = learner used, with_any_old = learner plus any older '
            'option. For partner k, old = k used, both = same episode, before = k entered first, '
            'parallel = same step on different slots, into/back = adjacent live slot transfer '
            'k to learner/reverse, separate = both without overlap or adjacent transfer. '
            'Columns overlap. Counts are episodes except parallel_frames. Examples are zero-based '
            'archive indices. Evidence of exposure alone cannot establish cooperation or benefit.'
        ))
