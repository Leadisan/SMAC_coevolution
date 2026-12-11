"""How often does an enemy Colossus appear to strike two or more allies in one beat? Public trace only.

A beat counts when k >= 2 allies each lose at least 15 HP, an enemy Colossus can reach each of them,
no other visible enemy can reach any of them, and they lie within a narrow angle seen from the Colossus.
"""
import collections
import math
import sys

import lib

RANGE = {73: .1, 74: 6., 4: 7.}
RADIUS = {73: .5, 74: .625, 4: 1.}


def reach(a, b):
    return RANGE[a[0]] + RADIUS[a[0]] + RADIUS[b[0]]


def multi_hits(g):
    hits = []
    rows = g['rows']
    for a, b in zip(rows, rows[1:]):
        foes = a['visible_enemies']
        colossi = [e for e, v in foes.items() if v[0] == 4]
        if not colossi:
            continue
        live = a['allies']
        struck = []
        for k, u in live.items():
            if k not in b['allies']:
                continue
            lost = lib.hp(u) - lib.hp(b['allies'][k])
            shooters = [e for e, v in foes.items() if reach(v, u) >= math.dist(v[1], u[1])]
            if lost >= 15 and shooters and set(shooters) <= set(colossi):
                struck.append((k, lost, shooters))
        if len(struck) >= 2:
            best = None
            for e in colossi:
                group = [s for s in struck if e in s[2]]
                if len(group) >= 2 and (best is None or len(group) > len(best[1])):
                    best = (e, group)
            if best:
                e, group = best
                c = foes[e][1]
                vectors = [(live[k][1][0] - c[0], live[k][1][1] - c[1]) for k, _, _ in group]
                narrow = max(abs(math.degrees(math.atan2(v[1], v[0]) - math.atan2(w[1], w[0]))) for v in vectors for w in vectors)
                narrow = min(narrow, 360 - narrow)
                hits.append((a['step'], len(group), round(narrow), sum(s[1] for s in group)))
    return hits


def main(arm='hold_combat', splits=('dev1', 'dev2', 'dev3')):
    games = []
    for s in splits:
        games += lib.panel(s, arm)
    tab = collections.defaultdict(list)
    for g in games:
        if not g['roster']['colossus']:
            continue
        key = ('dispersed' if g['roster']['dispersed'] else 'clustered') + (' win' if g['outcome'] == 'win' else ' non-win')
        tab[key].append(multi_hits(g))
    print('games with a Colossus in the roster; beats where one enemy Colossus seems to strike 2+ allies at once')
    for key in sorted(tab):
        H = tab[key]
        n = sum(len(h) for h in H)
        extra = sum((count - 1) * 18 for h in H for _, count, _, _ in h)
        first = sum(1 for h in H if h and h[0][0] <= 4)
        print('  %-18s games %3d | multi-hit beats %4d (%.2f per game) | in the first 4 beats: %3d games | HP beyond the first victim about %5d (%.0f per game)' % (
            key, len(H), n, n / len(H), first, extra, extra / len(H)))


if __name__ == '__main__':
    main(*sys.argv[1:])
