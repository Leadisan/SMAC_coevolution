"""Paired comparison of arms with hold_combat on the fresh validation panels dev4, dev5, refl4, refl5. Usage: valsum.py arm [arm ...]"""
import math
import sys

import lib

PANELS = ('dev4', 'dev5', 'refl4', 'refl5')


def signp(k, n):
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(min(k, n - k) + 1)) / 2 ** n) if n else 1.0


def main(arms):
    won = lambda g: g['outcome'] == 'win'
    base = {s: {g['index']: g for g in lib.panel(s, 'hold_combat')} for s in PANELS}
    for arm in arms:
        tot = [0, 0, 0, 0]
        cells = []
        for s in PANELS:
            B = {g['index']: g for g in lib.panel(s, arm)}
            r = sum(won(g) and not won(base[s][k]) for k, g in B.items() if k in base[s])
            l = sum(not won(g) and won(base[s][k]) for k, g in B.items() if k in base[s])
            tot[0] += r
            tot[1] += l
            tot[2] += len(B)
            tot[3] += sum(won(g) for g in B.values())
            cells.append('%s %d/%d:%+d(r%d l%d)' % (s, sum(won(g) for g in B.values()), len(B), r - l, r, l))
        print('%-16s wins %d/%d | rescued %d lost %d net %+d p=%.2f | %s' % (
            arm, tot[3], tot[2], tot[0], tot[1], tot[0] - tot[1], signp(min(tot[0], tot[1]), tot[0] + tot[1]), '  '.join(cells)))


if __name__ == '__main__':
    main(sys.argv[1:])
