"""What does the built-in opponent do? Read from the analysis-only opponent snapshots.

Enemy weapon cooldowns are not reported by the game, so enemy shots are inferred
only from beats where exactly one living enemy can reach an ally that lost HP.
"""
import collections
import gzip
import json
import math
import sys
from pathlib import Path

import lib

HERE = Path(__file__).resolve().parent
RANGE = {73: .1, 74: 6., 4: 7.}
RADIUS = {73: .5, 74: .625, 4: 1.}


def reach(a, b):
    return RANGE[a['type']] + RADIUS[a['type']] + RADIUS[b['type']]


def load(split, arm, index):
    home = HERE / 'games' / split / arm / f'{index:03d}'
    done = home / 'complete.json'
    if not done.is_file():
        return None
    folder = home / str(lib.read(done)['attempt'])
    with gzip.open(folder / 'oracle.jsonl.gz', 'rt') as f:
        return [json.loads(line) for line in f]


def games(split, arm):
    out = []
    for i in range(1, len(lib.manifest(split.rstrip('o'))['episodes']) + 1):
        g = load(split, arm, i)
        if g:
            out.append(g)
    return out


def quant(v):
    v = sorted(v)
    if not v:
        return 'n=0'
    return 'n=%d min %.1f p10 %.1f median %.1f p90 %.1f max %.1f' % (
        len(v), v[0], v[len(v) // 10], v[len(v) // 2], v[9 * len(v) // 10], v[-1])


def summarise(G):
    start = collections.defaultdict(list)      # distance to nearest ally when an enemy leaves its spawn
    wake = collections.defaultdict(list)       # distance when an enemy starts moving after >=4 idle beats
    rank = collections.defaultdict(collections.Counter)   # victim's distance rank among allies the shooter can reach
    damage = collections.defaultdict(collections.Counter)
    standoff = collections.Counter()
    for rows in G:
        idle = {e: 0 for e in rows[0]['enemies']}
        left = {e: False for e in idle}
        for a, b in zip(rows, rows[1:]):
            live = {k: u for k, u in a['allies'].items() if u['alive']}
            foes = {k: u for k, u in a['enemies'].items() if u['alive']}
            if not live:
                break
            for e, u in foes.items():
                v = b['enemies'][e]
                if not v['alive']:
                    continue
                moved = math.dist(u['pos'], v['pos']) > .05
                nearest = min(math.dist(u['pos'], w['pos']) for w in live.values())
                if moved and not left[e]:
                    left[e] = True
                    start[u['type']].append(nearest)
                if moved and idle[e] >= 4:
                    wake[u['type']].append(nearest)
                idle[e] = 0 if moved else idle[e] + 1
            shooters = {k: [e for e, u in foes.items() if reach(u, w) >= math.dist(u['pos'], w['pos'])]
                        for k, w in live.items()}
            for k, w in live.items():
                x = b['allies'][k]
                lost = w['hp'] + w['shield'] - x['hp'] - x['shield']
                if lost <= 0 or x['hp'] + x['shield'] <= 0 or len(shooters[k]) != 1:
                    continue
                e = foes[shooters[k][0]]
                order = sorted(live.values(), key=lambda z: math.dist(e['pos'], z['pos']))
                rank[lib.NAME[e['type']]][order.index(w)] += 1
                damage[(lib.NAME[e['type']], lib.NAME[w['type']])][round(lost)] += 1
    print('distance to nearest ally when an enemy first leaves its spawn:')
    for ty, v in sorted(start.items()):
        print('  %s %s' % (lib.NAME[ty], quant(v)))
    print('distance when an enemy wakes after >=4 idle beats:')
    for ty, v in sorted(wake.items()):
        print('  %s %s' % (lib.NAME[ty], quant(v)))
    print("victim's rank by distance among living allies (0 = nearest), unambiguous shots:")
    for ty, c in sorted(rank.items()):
        total = sum(c.values())
        print('  %s %s  nearest %d%%' % (ty, dict(sorted(c.items())), 100 * c[0] / total))
    print('damage per unambiguous shot (shooter type, victim type): value counts')
    for key, c in sorted(damage.items()):
        print('  %s->%s %s' % (key[0], key[1], c.most_common(4)))


if __name__ == '__main__':
    import gzip
    summarise(games(*sys.argv[1:]))
