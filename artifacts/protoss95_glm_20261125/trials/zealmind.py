"""Ready Zealot beats (cooldown <= 4 loops at decision) by melee reach and by the order given. Public trace only."""
import collections
import math
import sys

import lib

RAD = {73: .5, 74: .625, 4: 1.}


def melee(u, v):
    return .1 + RAD[73] + RAD[v[0]]


def main(arm='hold_combat', splits=('dev1', 'dev2', 'dev3')):
    games = []
    for s in splits:
        games += lib.panel(s, arm)
    tab = collections.Counter()
    gap = collections.Counter()
    swings = collections.Counter()
    per_game = collections.Counter()
    for g in games:
        for now, nxt in zip(g['rows'], g['rows'][1:]):
            ph = (now.get('tactic') or {}).get('phase')
            for a, u in now['allies'].items():
                if u[0] != 73 or a not in nxt['allies'] or u[4] is None or u[4] > 4:
                    continue
                act = now['actions'][int(a[1:])]
                foes = now['visible_enemies']
                kind = 'attack' if act >= 6 else 'move' if act >= 2 else 'stop' if act == 1 else 'other'
                fired = nxt['allies'][a][4] > max(0., u[4] - 8) + .3
                where = 'no visible enemy'
                if foes:
                    nearest = min(math.dist(u[1], v[1]) - melee(u, v) for v in foes.values())
                    where = 'enemy in melee reach' if nearest >= 0 else 'enemy 0-1 beyond reach' if nearest < 1 else 'enemy 1-3 beyond reach' if nearest < 3 else 'enemy farther'
                    if nearest >= 0 and kind == 'move':
                        gap[min(3, int(nearest * 2)) / 2] += 1
                tab[(where, kind, 'fired' if fired else 'missed')] += 1
                swings['potential (ready early, enemy in melee reach)'] += where == 'enemy in melee reach'
                swings['swung'] += fired and where == 'enemy in melee reach'
                per_game[g['split'] + '/' + str(g['index'])] += (where == 'enemy in melee reach' and not fired)
    n = len(games)
    print('Zealot beats that were ready to swing, by enemy distance and order (per game over %d games):' % n)
    for where in ('enemy in melee reach', 'enemy 0-1 beyond reach', 'enemy 1-3 beyond reach', 'enemy farther', 'no visible enemy'):
        row = {k[1] + ' ' + k[2]: v for k, v in tab.items() if k[0] == where}
        print('  %-26s %s' % (where, '  '.join('%s %6.1f' % (k, v / n) for k, v in sorted(row.items()))))
    print('ready with an enemy in melee reach: %.1f per game, swung %.1f (%.0f%%)' % (
        swings['potential (ready early, enemy in melee reach)'] / n, swings['swung'] / n,
        100 * swings['swung'] / max(1, swings['potential (ready early, enemy in melee reach)'])))
    print('missed swings while ordered to move, by how deep inside melee reach (half-unit bins):', {k: round(v / n, 2) for k, v in sorted(gap.items())})
    top = sorted(per_game.items(), key=lambda x: -x[1])[:5]
    print('games with the most missed swings in reach:', top)


if __name__ == '__main__':
    main(*sys.argv[1:])
