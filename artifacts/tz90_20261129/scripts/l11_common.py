"""Work order #L-11 shared helpers: game records, traces, cells and the two tests used by every table.

Baseline: the historical records under runs/<split>/t_v2_conf_nofm (t_v2:medfix=conflict_only,spreadfix=intercept,fm=off,
530/600) and their per-beat traces re-collected in L-9 under runs/<split>/l9_audit_t_v2_conf_nofm (aligned game by game).
A game is "the same" when outcome, steps, both sides' remaining HP and unit counts are equal; "action-identical" when
the per-beat command arrays of the two traces are equal.
"""
import gzip
import json
import math
from pathlib import Path

import numpy as np

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
BASE = 't_v2_conf_nofm'
BASE_TRACE = 'l9_audit_t_v2_conf_nofm'
BASE_ARM = 't_v2:medfix=conflict_only,spreadfix=intercept,fm=off'
SPLITS = ('t_dev', 't_dev2')
MEDIVAC = 54
CELLS = [('集中·有医疗艇', True, True), ('分散·有医疗艇', False, True), ('集中·无医疗艇', True, False), ('分散·无医疗艇', False, False)]
L11_B_ARMS = [
    ('l11_firstkill', 't_v3:firstkill=on'),
    ('l11_save', 't_v3:save_marine=on,save_hp=22,save_max_units=1'),
    ('l11_med', 't_v3:med_prio=marine_save'),
    ('l11_cohere', 't_v3:spread_cohere=on'),
    ('l11_save_med', 't_v3:save_marine=on,med_prio=marine_save'),
    ('l11_all', 't_v3:firstkill=on,save_marine=on,med_prio=marine_save,spread_cohere=on'),
]
FACTOR_OF = {'l11_firstkill': 'firstkill', 'l11_save': 'save', 'l11_med': 'med', 'l11_cohere': 'cohere'}


def wilson(w, n, z=1.959963984540054):
    if n == 0:
        return (0., 0.)
    p = w / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (max(0., center - half), min(1., center + half))


def mcnemar(rescued, lost):
    n = rescued + lost
    if n == 0:
        return 1.
    k = min(rescued, lost)
    return min(1., 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def load(tag, split, count=None):
    """index -> result.json of one tag on one split (only the games that exist)."""
    folder = TZ / 'runs' / split / tag
    out = {}
    for path in sorted(folder.glob('[0-9][0-9][0-9][0-9]/result.json')):
        index = int(path.parent.name)
        if count is None or index < count:
            out[index] = json.loads(path.read_text())
    return out


def rows(tag, split, index):
    with gzip.open(TZ / 'runs' / split / tag / ('%04d' % index) / 'trace.json.gz', 'rt') as handle:
        return json.load(handle)


def acts(tag, split, index):
    return [r[3] for r in rows(tag, split, index)]


def has_med(rec):
    return rec['init_roster'].get('Medivac', 0) > 0


def cell_of(rec):
    return ('compact' if rec['compact'] else 'spread') + ('|med' if has_med(rec) else '|nomed')


def cell_key(compact, med):
    return ('compact' if compact else 'spread') + ('|med' if med else '|nomed')


def same_game(a, b):
    return (a['outcome'] == b['outcome'] and a['steps'] == b['steps'] and abs(a['ally_hp_left'] - b['ally_hp_left']) < 1e-6
            and abs(a['enemy_hp_left'] - b['enemy_hp_left']) < 1e-6 and a['ally_alive_end'] == b['ally_alive_end'] and a['enemy_alive_end'] == b['enemy_alive_end'])


def med_forward(tag, split, index):
    """Mean signed distance of the Medivac from the bio core toward the enemy centroid (positive = in front)."""
    trace = rows(tag, split, index)
    start = trace[0][1]
    med = next((k for k in sorted(start) if start[k][0] == MEDIVAC), None)
    if med is None:
        return None
    front = []
    for _, allies, enemies, acts_, mode in trace:
        bio = {k: v for k, v in allies.items() if v[0] != MEDIVAC}
        if med in allies and bio and enemies:
            bc = np.mean([v[1] for v in bio.values()], axis=0)
            ec = np.mean([v[1] for v in enemies.values()], axis=0)
            axis = ec - bc
            if np.linalg.norm(axis) > 1e-6:
                front.append(float(np.dot(np.asarray(allies[med][1]) - bc, axis / np.linalg.norm(axis))))
    return float(np.mean(front)) if front else None


def first_kill(rec):
    a, e = rec.get('first_ally_death'), rec.get('first_enemy_death')
    if e is not None and (a is None or e < a):
        return 'ours'
    if a is not None and (e is None or a < e):
        return 'theirs'
    return 'same' if e is not None else 'none'


def pair(base, cand, keys):
    r = sum(cand[k]['outcome'] == 'win' and base[k]['outcome'] != 'win' for k in keys)
    l = sum(base[k]['outcome'] == 'win' and cand[k]['outcome'] != 'win' for k in keys)
    return dict(n=len(keys), base_wins=sum(base[k]['outcome'] == 'win' for k in keys), cand_wins=sum(cand[k]['outcome'] == 'win' for k in keys),
                rescued=r, lost=l, net=r - l, p=mcnemar(r, l))


def switches(arm):
    """The t_v3 switches an arm string turns on, as a frozenset of 'key=value' (defaults like save_hp=22 dropped)."""
    variant = arm.split(':', 1)[1] if ':' in arm else ''
    out = set()
    for item in variant.split(','):
        if not item:
            continue
        key, value = item.split('=', 1)
        if key == 'save_marine' and value == 'on':
            out.add('save_marine')
        elif key == 'firstkill' and value == 'on':
            out.add('firstkill')
        elif key == 'med_prio' and value == 'marine_save':
            out.add('med_prio')
        elif key == 'spread_cohere' and value == 'on':
            out.add('spread_cohere')
        elif key == 'save_hp' and float(value) != 22.0:          # 22 is the default: an explicit 22 is the same deployment
            out.add('save_hp=%s' % float(value))
        elif key == 'save_max_units' and int(value) != 1:
            out.add('save_max_units=%s' % value)
    return frozenset(out)
