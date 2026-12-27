"""Paired public observations for development decisions.

Role checks are anchored at the first intervention in the candidate. Both arms
use that absolute clock. The primary task readout is at +8. The +4 readout and
first exit +4 (a treatment-dependent clock) diagnose transients and handoffs.
Terminal frames before a horizon are counted as early, never carried forward.
Coverage, early endings and full-game outcomes should accompany local effects.
No command counts are interpreted as shots fired, damage dealt or kills.
"""
import re
from collections import Counter

from paper_coev.protocol import assert_paired

METRIC_NOTE = {
    'cohesion': 'Smaller live formation radius, no credit for losing extra allies.',
    'survival': 'Higher summed vitality of the exact members controlled at first entry.',
    'protection': 'Higher summed vitality of other allies alive at entry.',
    'readiness': 'More allies with a legal attack.',
    'focus': 'More allies able to attack the same target.',
    'spacing': 'Fewer exposed ranged allies, no credit for extra ranged deaths.',
    'trade': 'Team vitality retained plus opposing vitality lost on enemies continuously visible in both arms. Team proxy.',
}
METRICS = tuple(METRIC_NOTE)
_IDS = ('1', '2', '3')
_HASH = re.compile('[a-f0-9]{16}')


def tel(e):
    return e['planner_telemetry']


def _by(t):
    cell = t['opening_cell']
    yield 'all'
    yield cell
    yield cell.split('_', 1)[0]
    if t['roster'] in ('2s3z', '3s2z'):
        yield t['roster']


def _identity(e):
    t = tel(e)
    return dict(case=e['case_id'], seed=e['seed'], cell=t['opening_cell'], roster=t['roster'])


def _point(f):
    return dict(t=f['step'], hp=f['hp'], ready=f['ready'], joint=f['joint'],
                exposed=f['exposed'], radius=f['radius'])


def _example(e, at):
    t = tel(e)
    frames = t['trace']
    out = dict(won=int(e['won']), end=len(frames)-1, first_loss=t['first_loss'])
    if at < len(frames):
        f = frames[at]
        out['at'] = dict(_point(f), roles=f['roles'], commands=f['commands'])
        if at+8 < len(frames):
            out['plus8'] = _point(frames[at+8])
    return out


def _mean(value, n):
    return round(float(value)/n, 4) if n else None


def diagnosis(data):
    """Profiles and first observed victory and defeat by opening geometry in panel order."""
    rows, losses, victories = {}, {}, {}
    for e in data['episodes']:
        t = tel(e)
        frames = t['trace']
        loss = 1-int(e['won'])
        first = t['first_loss']
        entry = t['entries']
        early = first is not None and first <= 16
        item = dict(n=1, wins=int(e['won']), losses=loss,
                    lost_ally_by16=int(early), defeats_with_early_casualty=loss*int(early),
                    no_contact=int(t['contact'] is None),
                    parallel=int(t['parallel_steps'] > 0),
                    observed16=int(len(frames) > 16))
        for k in _IDS:
            item['used_'+k] = int(k in entry)
        if len(frames) > 16:
            f = frames[16]
            item.update(hp16=sum(f['hp']), ready16=f['ready'], exposed16=f['exposed'])
        for key in _by(t):
            rows.setdefault(key, Counter()).update(item)
        geom = t['opening_cell'].split('_', 1)[0]
        examples = losses if loss else victories
        if geom not in examples:
            if loss:
                at = max(0, (first if first is not None else len(frames)-1)-8)
            else:
                at = t['contact'] if t['contact'] is not None else 0
            examples[geom] = dict(_identity(e), contact=t['contact'], entries=entry,
                                  **_example(e, at))
    for row in rows.values():
        for name in ('hp16', 'ready16', 'exposed16'):
            row['mean_'+name] = _mean(row.pop(name, 0), row['observed16'])
    return dict(groups=rows, first_loss_examples=losses, first_win_examples=victories)


def _alignment(left, right, at):
    """Verify prior commands and observations up through the shared entry state."""
    if at < 0 or at >= len(left)-1 or at >= len(right)-1:
        return 'early_before_entry'
    for i in range(at+1):
        f, g = left[i], right[i]
        if f['step'] != i or g['step'] != i:
            return 'clock_mismatch'
        if (not _HASH.fullmatch(f.get('prefix', '')) or f['prefix'] != g.get('prefix')
                or i < at and f['commands'] != g['commands']):
            return 'prefix_mismatch'
        if not _HASH.fullmatch(f.get('obs', '')) or f['obs'] != g.get('obs'):
            return 'obs_mismatch'
    return None


def _sum(f, indices):
    return sum(f['hp'][j] for j in indices)


def _task(metric, a, b, start, end, own, other):
    """Return favorable signed effect and a guard flag. Missing tasks have no score."""
    u, v = a[end], b[end]
    if metric == 'survival':
        return _sum(u, own)-_sum(v, own), False
    if metric == 'protection':
        return (_sum(u, other)-_sum(v, other) if other else None), False
    if metric == 'readiness':
        return u['ready']-v['ready'], False
    if metric == 'focus':
        return u['joint']-v['joint'], False
    if metric == 'trade':
        watched = [j for j in range(len(a[start]['enemy']))
                   if all(a[t]['enemy'][j] >= 0 and b[t]['enemy'][j] >= 0
                          for t in range(start, end+1))]
        if not watched:
            return None, False
        delta = sum(u['hp'])-sum(v['hp'])
        delta += sum(v['enemy'][j]-u['enemy'][j] for j in watched)
        return delta, False
    if metric == 'spacing':
        ranged = [j for j in own+other if a[start]['types'][j] != 1]
        if not ranged:
            return None, False
        live_diff = sum((u['hp'][j] > 0)-(v['hp'][j] > 0) for j in ranged)
        delta = v['exposed']-u['exposed']
    else:
        live_diff = u['alive']-v['alive']
        delta = v['radius']-u['radius']
    # Symmetric guard: fewer survivors must never win a spacing or radius comparison.
    guard = live_diff*delta < 0
    return (0 if guard else delta), guard


_DELTAS = ('role_hp', 'other_hp', 'alive', 'ready', 'joint', 'exposed', 'radius')


def _window(counter, metric, a, b, at, end, own, other):
    if end >= len(a) or end >= len(b):
        counter['early'] += 1
        return
    u, v = a[end], b[end]
    if u['step'] != end or v['step'] != end:
        raise ValueError('incomplete evidence clock')
    counter['observed'] += 1
    counter['role_hp'] += _sum(u, own)-_sum(v, own)
    counter['other_hp'] += _sum(u, other)-_sum(v, other)
    for key in _DELTAS[2:]:
        counter[key] += u[key]-v[key]
    delta, guard = _task(metric, a, b, at, end, own, other)
    if delta is None:
        counter['unmeasurable'] += 1
        return
    counter['n'] += 1
    counter['guarded'] += int(guard)
    counter['score'] += delta
    counter['better' if delta > 1e-6 else 'worse' if delta < -1e-6 else 'tie'] += 1


def _summary(c):
    values = {name: c[name] for name in ('observed', 'n', 'better', 'worse', 'tie',
                                         'guarded', 'early', 'unmeasurable')}
    values['mean'] = _mean(c['score'], c['n'])
    values.update({'d_'+k: _mean(c[k], c['observed']) for k in _DELTAS})
    return values


def _unit(t, p, skill, changed, dn, metric, counts, windows):
    a, b = t['trace'], p['trace']
    if skill in p['entries']:
        raise ValueError('unit reference already uses candidate skill')
    at = t['entries'].get(skill)
    opportunity = any(skill in f['meta'].get('opportunities', ()) for f in a[:-1])
    counts['opportunity'] += int(opportunity)
    if at is None:
        counts['blocked' if opportunity else 'no_trigger'] += 1
        counts['changed_without_entry'] += int(changed)
        return None, 'no_entry'
    if not (0 <= at < len(a)-1) or skill not in a[at]['roles']:
        raise ValueError('missing first intervention')
    if any(skill in f['roles'] for f in a[:at]):
        raise ValueError('entry after first intervention')
    counts.update(active=1, changed=int(changed), saved=int(dn > 0), lost=int(dn < 0),
                  steps=t['skill_step_counts'][skill],
                  attack_commands=t['attacks'].get(skill, 0))
    reason = _alignment(a, b, at)
    if reason:
        counts['ambiguous'] += 1
        counts[reason] += 1
        return at, reason
    counts['aligned'] += 1
    counts['aligned_changed'] += int(changed)
    own = [j for j, role in enumerate(a[at]['roles']) if role == skill]
    other = [j for j, hp in enumerate(a[at]['hp']) if hp > 0 and j not in own]
    if any(a[at]['hp'][j] <= 0 for j in own):
        raise ValueError('dead member at first intervention')
    for j in own:
        counts['displaced_'+b[at]['roles'][j]] += 1
    counts['changed_entry_command'] += int(any(
        a[at]['commands'][j] != b[at]['commands'][j] for j in own))
    exit_at = next((j for j in range(at+1, len(a)-1) if skill not in a[j]['roles']), len(a)-1)
    counts['terminal_before_handoff'] += int(exit_at == len(a)-1)
    counts['reentry_by_exit4'] += int(any(skill in f['roles'] for f in a[exit_at:exit_at+5]))
    # A skill may remain active as the actual subjects are rotated.
    counts['entry_group_rotated_by8'] += int(any(
        any((role == skill) != (j in own) for j, role in enumerate(f['roles']))
        for f in a[at+1:min(exit_at,at+9)]))
    for name, end in [('at4', at+4), ('at8', at+8), ('exit4', exit_at+4)]:
        _window(windows[name], metric, a, b, at, end, own, other)
    return at, 'aligned'


def pairs(a, b, skill=None, brief=False, metric=None):
    """Compare candidate a vs earlier b. Unit checks require a one-skill overlay.

    Each group uses the entire matched panel within its stratum. Local checks
    use aligned activations only. Signed d_* values are candidate minus earlier,
    whereas a positive task mean always favors the candidate. Roster groups
    outside the two focus compositions are compacted separately for prompts.
    """
    assert_paired(a, b)
    if skill is not None:
        metric = 'survival' if metric is None else metric
        if skill not in _IDS or metric not in METRICS:
            raise ValueError('unknown candidate or metric')
    groups, rosters, examples = {}, {}, {}
    counts = Counter(active=0, changed=0, aligned=0, aligned_changed=0, ambiguous=0,
                     no_trigger=0, blocked=0, opportunity=0, changed_without_entry=0,
                     steps=0, attack_commands=0, saved=0, lost=0)
    windows = {k: Counter() for k in ('at4', 'at8', 'exit4')}
    for u, v in zip(a['episodes'], b['episodes'], strict=True):
        t, p = tel(u), tel(v)
        if (t['opening_cell'], t['roster']) != (p['opening_cell'], p['roster']):
            raise ValueError('different opening domains')
        dn = int(u['won'])-int(v['won'])
        changed = t['actions_sha256'] != p['actions_sha256']
        item = dict(n=1, wins=int(u['won']), saved=int(dn > 0), lost=int(dn < 0), net=dn)
        if not brief:
            item['changed'] = int(changed)
            rosters.setdefault(t['roster'], Counter()).update(item)
        for key in _by(t):
            groups.setdefault(key, Counter()).update(item)
        at, check = None, 'plan'
        if skill is not None:
            at, check = _unit(t, p, skill, changed, dn, metric, counts, windows)
        label = 'save' if dn > 0 else 'loss'
        if not brief and dn and label not in examples:
            if at is None:
                at = next((i for i, (f, g) in enumerate(zip(t['trace'], p['trace']))
                           if f['commands'] != g['commands']), 0)
            examples[label] = dict(_identity(u), check=check, new=_example(u, at), old=_example(v, at))
    out = dict(groups=groups)
    if not brief:
        columns = ('n', 'wins', 'saved', 'lost', 'net')
        out.update(examples=examples, roster_columns=list(columns),
                   rosters={k: [r[x] for x in columns] for k, r in rosters.items()})
    if skill is not None:
        out['active_unit'] = dict(counts, metric=metric, primary='at8', meaning=METRIC_NOTE[metric],
                                  **{key: _summary(c) for key, c in windows.items()})
    return out
