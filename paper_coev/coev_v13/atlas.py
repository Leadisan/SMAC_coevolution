"""Development trajectory index. Inputs are the caller's allowed sources only.

No discovery by filename, environment access or model-provided filters. Training
records are trusted caller receipts. Only their explicitly chosen episode is
decompressed, after validating the entire batch of (source, index) requests.
"""
import re
from collections import defaultdict

from paper_coev.protocol import assert_paired
from .evidence import tel


def lengths(datasets, training):
    """The API exposes opaque names and zero-based offsets, never storage paths."""
    sizes = {}
    for mapping, train in ((datasets, False), (training, True)):
        for src, record in mapping.items():
            if (not isinstance(src, str) or not re.fullmatch(r'[A-Za-z0-9_][A-Za-z0-9_.:-]*', src)
                    or src in sizes):
                raise ValueError('invalid or duplicate trajectory label')
            episodes = (record['archive'] if train else record)['episodes']
            if not episodes:
                raise ValueError('empty trajectory source')
            sizes[src] = len(episodes)
    return sizes


def _clock(t):
    if t is None:
        return '999'
    if not 0 <= t < 999:
        raise ValueError('time out of range')
    return f'{t:03d}'


def _signature(e, ref):
    """Fixed-width shape, interaction and paired action change for EVERY game."""
    t = tel(e)
    frames = t['trace']
    at16 = '9999'
    if len(frames) > 16:
        f = frames[16]
        at16 = ''.join(str(f[k]) for k in ('alive', 'ready', 'joint', 'exposed'))
    used = sum(1 << (int(skill)-1) for skill in t['entries'])
    handoff = 0
    if used:
        for prev, now in zip(frames, frames[1:-1]):
            for old, new, hp in zip(prev['roles'], now['roles'], now['hp'], strict=True):
                if old != 'base' and old != new and hp > 0:
                    handoff |= 1 if new == 'base' else 2
    if t['parallel_steps']:
        handoff |= 4
    diff = None
    if t['actions_sha256'] != ref['actions_sha256']:
        diff = next(i for i, (a, b) in enumerate(zip(frames, ref['trace']))
                    if a['commands'] != b['commands'])
    return (('W' if e['won'] else 'L') + _clock(len(frames)-1) + _clock(t['contact'])
            + _clock(t['first_loss']) + at16 + str(used) + str(handoff) + _clock(diff))


def _panels(datasets):
    groups = defaultdict(list)
    for source, data in datasets.items():
        groups[tuple(e['case_id'] for e in data['episodes'])].append(source)
    result = []
    for names in groups.values():
        sources = [datasets[k] for k in names]
        for data in sources:
            assert_paired(data, sources[0])
        rows = []
        for i, episodes in enumerate(zip(*(d['episodes'] for d in sources), strict=True)):
            ref = tel(episodes[0])
            if any((tel(e)['opening_cell'], tel(e)['roster']) !=
                   (ref['opening_cell'], ref['roster']) for e in episodes):
                raise ValueError('different opening domains')
            marks = [_signature(e, ref) for e in episodes]
            geometry, style = ref['opening_cell'].split('_')
            start = f"{i} {geometry[0]}{style[0]} {ref['roster']}"
            rows.append(' '.join([start, marks[0], *(
                '=' if m == marks[0] else m for m in marks[1:])]))
        result.append(dict(sources=names, rows=rows))
    return result


def _training(receipt):
    eps = receipt['archive']['episodes']
    chunks = []
    examples = {}
    for start in range(0, len(eps), 256):
        block = eps[start:start+256]
        wins = losses = partial = active = parallel = early = no_contact = steps = 0
        for i, e in enumerate(block, start):
            if e['i'] != i:
                raise ValueError('training index mismatch')
            if e['win'] is None:
                partial += 1
                code = '?'
            elif e['win']:
                wins += 1
                code = 'W'
            else:
                losses += 1
                code = 'L'
            active += bool(e['entries'])
            parallel += e['parallel_steps'] > 0
            early += e['first_loss'] is not None and e['first_loss'] <= 16
            no_contact += e['contact'] is None
            steps += e['steps']
            group = e['opening_cell'] + '/' + code
            examples.setdefault(group, [i, e['roster'], e['steps']])
        chunks.append([start, start+len(block), wins, losses, partial, active, parallel,
                       early, no_contact, round(steps/len(block), 1)])
    runs = []
    for i in range(0,len(eps),64):
        rows = eps[i:i+64]
        outcomes = ''.join('?' if e['win'] is None else 'W' if e['win'] else 'L' for e in rows)
        codes = ''.join(str(sum(1 << (int(k)-1) for k in e['entries'])) for e in rows)
        transfer = ''.join(str(int(bool(e['parallel_steps']))+2*int(e.get('transfer',False))) for e in rows)
        runs.append([i,outcomes,codes,transfer])
    return dict(chunks=chunks, first_by_cell_result=examples, indexed=runs)


_INDEX = (
    'Each eval panel row: zero-based index, cell (w/t wide/tight then m/r/g melee/ranged/giant), '
    'roster, one signature per source in listed order for this same start. Compare any two W/L '
    'letters for saves, reversals and unchanged outcomes. = repeats first source signature '
    '(same commands and summary, detailed observations or assignments may differ). '
    'Signature W or L then TTTCCCLLLARJEKHDDD. TTT duration, CCC first contact, LLL first allied '
    'death, DDD first differing command step versus first source incl early end; 999 means absent. '
    'ARJE counts at step 16 of allies alive, legal attackers, most able to attack one target, '
    'exposed ranged (9999 unavailable). K sum of unique skills used (1/2/3 worth 1/2/4). '
    'H add 1 for live transfer from skill to base, 2 skill to different skill, 4 simultaneous '
    'different skills, once per property. Training unpaired, indexed by receipt order. Chunks '
    '[start,endExclusive,wins,losses,unfinished,anySkill,parallel,allyDeathBy16,noContact,meanSteps] '
    'include every episode. ? unfinished. First examples [index,roster,steps]. Any index from 0 '
    'to lengths[source]-1 available. Indexed rows cover up to 64 consecutive training episodes each. '
    '[start, W/L/? per episode, skill mask K per episode, coordination per episode: 1 parallel + 2 live handoff].'
)


def catalog(datasets, training):
    return dict(lengths=lengths(datasets, training), legend=_INDEX, eval=_panels(datasets),
                training={k: _training(v) for k, v in training.items()})


def _digits(values, scale, width):
    result = ''.join(f'{round(x*scale):0{width}d}' for x in values)
    if not result.isdigit() or len(result) != width*len(values):
        raise ValueError('trajectory scalar out of range')
    return result


def _frame(f):
    meta = f['meta']
    roles = ''.join('0' if k == 'base' else k for k in f['roles']) or '-'
    commands = ''.join(f'{a:x}' for a in f['commands']) or '-'
    opportunities = ''.join(meta.get('opportunities', [])) or '-'
    targets = ''.join(str(j+1) for j in meta.get('targets', [])) or '-'
    stats = ''.join(str(f[k]) for k in ('alive', 'ready', 'joint', 'exposed'))
    values = [str(f['step']), roles, commands, opportunities, targets, stats,
              str(round(f['radius']*100)), _digits(f['hp'], 1000, 4),
              _digits([x if x >= 0 else 9.999 for x in f['enemy']], 1000, 4),
              _digits(f['nearest'], 1000, 4),
              _digits([x for xy in f['pos'] for x in xy], 100, 4),
              _digits(f['legal'], 1, 2), _digits([x & 63 for x in f['avail']], 1, 2)]
    if 'enemy_pos' in f:
        values.append(_digits([x if x>=0 else 99.99 for xy in f['enemy_pos'] for x in xy],100,4))
    if f.get('reward') is not None:
        values.append(str(round(float(f['reward']), 5)))
        values.append(str(round(float(f['shaping']), 5)))
        values.append(','.join(str(round(1000*x)) for x in f['credit']))
    return ' '.join(values)


_ROWS = (
    'Public trajectory summary at every step 0..T, before commands. Final row has no action; '
    'training win=null means truncated, not a defeat. Types by allied slot 0 stalker 1 zealot '
    '2 colossus. Space-separated columns: t, controller digits per ally (0 base incl inactive), '
    'commands (0 noop 1 stop 2 N 3 S 4 E 5 W 6..a attack enemy 0..4, a=10), eligible skill IDs '
    'before priority, target hints per ally (1..5 for enemy 0..4, 0 none), ARJE counts (alive, '
    'legal attackers, largest common target reach, exposed ranged), radius x100, ally vitality '
    'x1000, visible enemy vitality x1000 (9999 unseen), nearest enemy in sight units x1000 '
    '(2000 unseen), ally positions x100 (x0 y0 x1 y1 ...), legal attack masks, legal nonattack '
    'masks, team-visible enemy xy x100 (9999 unseen). Training actions append native reward, shaping, then comma-delimited per-ally '
    'local credit x1000 (training signals, not task scores). Vectors concatenate decimal fields in slot order '
    'with width 4 for vitality/distance/positions, 2 for masks (bit j enemy j or action j), '
    '1 for others. - absent. Values rounded. No evidence of a hit from commands or a kill '
    'from disappearance. Recovered traces are examples, not independent validation.'
)


def retrieve(datasets, training, requests):
    """Resolve the exact caller-provided names only. No path or code in requests."""
    sizes = lengths(datasets, training)
    if not isinstance(requests, list) or not 1 <= len(requests) <= 4:
        raise ValueError('request one to four trajectories')
    for q in requests:
        if (not isinstance(q, dict) or set(q) != {'source', 'index'}
                or not isinstance(q['source'], str) or q['source'] not in sizes
                or type(q['index']) is not int or not 0 <= q['index'] < sizes[q['source']]):
            raise ValueError('invalid trajectory selection')
    traces = []
    for q in requests:
        s, i = q['source'], q['index']
        if s in datasets:
            e = datasets[s]['episodes'][i]
            t = tel(e)
            frames = t['trace']
            steps = e['ep_len']
            details = dict(kind='dev', win=bool(e['won']), case=e['case_id'])
        else:
            from .archive import read_episode
            receipt = training[s]
            t = receipt['archive']['episodes'][i]
            if t['i'] != i:
                raise ValueError('training index mismatch')
            frames = read_episode(receipt, i)
            steps = t['steps']
            details = dict(kind='train', win=t['win'], env=t['env'], start=t['start'])
        if (len(frames) != steps+1
                or any(f['step'] != j for j, f in enumerate(frames)) or frames[-1]['commands']):
            raise ValueError('incomplete trajectory clock')
        traces.append(dict(source=s, index=i, **details, roster=t['roster'], cell=t['opening_cell'],
                           types=frames[0]['types'], contact=t['contact'], entries=t['entries'],
                           first_loss=t['first_loss'], routing=[f['meta']['routing'] for f in frames if f['meta'].get('routing')], rows=[_frame(f) for f in frames]))
    return dict(legend=_ROWS, traces=traces)
