"""Break down the beats in which a ready ranged ally had an enemy in reach but did not fire."""
import collections
import math
import sys

import lib

RANGE = {73: .1, 74: 6., 4: 7.}
RADIUS = {73: .5, 74: .625, 4: 1.}
NAME = {0: 'dead/noop', 1: 'stop', 2: 'move', 3: 'move', 4: 'move', 5: 'move'}


def main(arm='forward_model', splits=('dev1', 'dev2', 'dev3'), kind=74):
    games = []
    for s in splits:
        games += lib.panel(s, arm)
    tab = collections.Counter()
    by_depth = collections.Counter()
    margin_total = collections.Counter()
    repeated = collections.Counter()
    for g in games:
        rows = g['rows']
        for i, (now, nxt) in enumerate(zip(rows, rows[1:])):
            for a, u in now['allies'].items():
                if u[0] != kind or a not in nxt['allies'] or u[4] is None or u[4] > 8:
                    continue
                reach = [(lib.hp(v), RANGE[u[0]] + RADIUS[u[0]] + RADIUS[v[0]] - math.dist(u[1], v[1]), e)
                         for e, v in now['visible_enemies'].items()]
                if not reach or max(m for _, m, _ in reach) < 0:
                    continue
                fired = nxt['allies'][a][4] > max(0., u[4] - 8) + .3
                act = now['actions'][int(a[1:])]
                order = NAME[act] if act < 6 else ('attack-in-reach' if act - 6 >= 0 and now['visible_enemies'].get('e' + str(act - 6)) and
                                                   RANGE[u[0]] + RADIUS[u[0]] + RADIUS[now['visible_enemies']['e' + str(act - 6)][0]] -
                                                   math.dist(u[1], now['visible_enemies']['e' + str(act - 6)][1]) >= 0 else 'attack-out-of-reach')
                depth = max(m for _, m, _ in reach)
                band = 'edge (<0.3 inside)' if depth < .3 else '0.3-1' if depth < 1 else 'deep (>1)'
                tab[(order, 'fired' if fired else 'missed')] += 1
                if not fired:
                    by_depth[(order, band)] += 1
                    # was the same attack order re-issued on the previous beat?
                    if i > 0 and act >= 6 and rows[i - 1]['actions'][int(a[1:])] == act:
                        repeated[('same attack order as previous beat', order)] += 1
                    else:
                        repeated[('changed', order)] += 1
                margin_total[band] += 1
    print('%s: ready beats with an enemy in geometric reach, by order given' % lib.NAME[kind])
    for order in ('attack-in-reach', 'attack-out-of-reach', 'move', 'stop', 'dead/noop'):
        f, m = tab[(order, 'fired')], tab[(order, 'missed')]
        if f + m:
            print('  %-19s fired %6d  missed %6d  (%3.0f%% missed)' % (order, f, m, 100 * m / (f + m)))
    print('missed by order and how deep inside reach:', dict(sorted(by_depth.items())))
    print('all ready-in-reach beats by depth band:', dict(margin_total))
    print('missed attack orders: re-issued identical order vs changed:', dict(repeated))


if __name__ == '__main__':
    main(*sys.argv[1:])
