"""How often does a unit that was told to move (by a move order, or by an attack order on a target out of reach) not move? Public trace only."""
import collections
import math
import sys

import lib

RANGE = {73: .1, 74: 6., 4: 7.}
RADIUS = {73: .5, 74: .625, 4: 1.}
NAME = {73: 'Z', 74: 'S', 4: 'C'}


def main(arm='hold_combat', splits=('dev1', 'dev2', 'dev3')):
    tab = collections.Counter()
    toward = collections.Counter()
    for s in splits:
        for g in lib.panel(s, arm):
            for now, nxt in zip(g['rows'], g['rows'][1:]):
                ph = (now.get('tactic') or {}).get('phase')
                for a, u in now['allies'].items():
                    if a not in nxt['allies']:
                        continue
                    act = now['actions'][int(a[1:])]
                    goal = None
                    if 2 <= act <= 5:
                        kind = 'move order'
                    elif act >= 6:
                        v = now['visible_enemies'].get('e' + str(act - 6))
                        if v is None or math.dist(u[1], v[1]) <= RANGE[u[0]] + RADIUS[u[0]] + RADIUS[v[0]]:
                            continue
                        kind = 'attack order, target out of reach'
                        goal = v[1]
                    else:
                        continue
                    step = math.dist(u[1], nxt['allies'][a][1])
                    moved = step > .3
                    key = (NAME[u[0]], kind, ph if ph in ('muster', 'combat') else '?')
                    tab[key + ('moved',)] += moved
                    tab[key + ('stalled',)] += not moved
                    if goal is not None:
                        before = math.dist(u[1], goal)
                        after = math.dist(nxt['allies'][a][1], goal)
                        toward[key + ('closer',)] += after < before - .1
                        toward[key + ('not closer',)] += after >= before - .1
    print('per game over %d games: units told to move; share that did not move (displacement <= 0.3)' % sum(len(lib.panel(s, arm)) for s in splits))
    keys = sorted({k[:3] for k in tab})
    for k in keys:
        m, st = tab[k + ('moved',)], tab[k + ('stalled',)]
        line = '  %s %-32s %-8s moving %5d stalled %5d (%2.0f%%)' % (k[0], k[1], k[2], m, st, 100 * st / max(1, m + st))
        if k[1].startswith('attack'):
            line += ' | closer to target %d, not closer %d (%.0f%% not closer)' % (toward[k + ('closer',)], toward[k + ('not closer',)], 100 * toward[k + ('not closer',)] / max(1, toward[k + ('closer',)] + toward[k + ('not closer',)]))
        print(line)


if __name__ == '__main__':
    main(*sys.argv[1:])
