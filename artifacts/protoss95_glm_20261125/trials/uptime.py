"""Shots per unit-beat by our unit type, grouped by roster and outcome. Public trace only."""
import collections
import sys

import lib

COOLDOWN = {73: 19.2, 74: 29.92, 4: 24.}


def rate(games):
    beats = collections.Counter()
    shots = collections.Counter()
    contact = collections.Counter()
    for g in games:
        for now, nxt in zip(g['rows'], g['rows'][1:]):
            foes = now['visible_enemies']
            if not foes:
                continue
            for a, u in now['allies'].items():
                if a not in nxt['allies'] or u[4] is None:
                    continue
                beats[u[0]] += 1
                shots[u[0]] += nxt['allies'][a][4] > max(0., u[4] - 8) + .3
    return {lib.NAME[t]: (shots[t] / max(1, beats[t]), 8 / COOLDOWN[t], beats[t]) for t in beats}


def main(arm='forward_model', splits=('dev1', 'dev2', 'dev3')):
    games = []
    for s in splits:
        games += lib.panel(s, arm)
    print('shots per unit-beat while an enemy is visible | theoretical maximum if always in reach and on target')
    for label, pick in (('dispersed, stalkers>=3', lambda g: g['roster']['dispersed'] and g['roster']['stalkers'] >= 3),
                        ('dispersed, stalkers<=2', lambda g: g['roster']['dispersed'] and g['roster']['stalkers'] <= 2),
                        ('clustered, stalkers>=3', lambda g: not g['roster']['dispersed'] and g['roster']['stalkers'] >= 3),
                        ('clustered, stalkers<=2', lambda g: not g['roster']['dispersed'] and g['roster']['stalkers'] <= 2)):
        for outcome in ('win', 'non-win'):
            S = [g for g in games if pick(g) and (g['outcome'] == 'win') == (outcome == 'win')]
            if len(S) < 5:
                continue
            r = rate(S)
            print('  %-24s %-8s n=%3d  ' % (label, outcome, len(S)) + '  '.join(
                '%s %.3f (%2.0f%% of max)' % (t, v[0], 100 * v[0] / v[1]) for t, v in sorted(r.items())))


if __name__ == '__main__':
    main(*sys.argv[1:])
