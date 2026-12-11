"""Gain of a mid-game switch by opening type (spawn type x roster), per arm. Usage: strata.py arm [arm ...]"""
import collections
import json
import sys

import lib


def main(arms):
    meta = json.load(open(lib.HERE / 'scripts' / 'gD_meta.json'))

    def cell(c):
        return 'L%3d(+%2d,%3.0f%%) W%3d(-%2d,%4.1f%%) net %+d' % (c[0], c[1], 100 * c[1] / max(1, c[0]), c[2], c[3], 100 * c[3] / max(1, c[2]), c[1] - c[3])

    for arm in arms:
        tab = collections.defaultdict(lambda: [0, 0, 0, 0])
        panel = collections.defaultdict(lambda: [0, 0])
        for k, m in enumerate(meta, 1):
            g = lib.game('gD', arm, k)
            if g is None:
                continue
            y0, y1 = m['outcome'] == 'win', g['outcome'] == 'win'
            spawn = 'dispersed' if m['dispersed'] else 'clustered'
            cls = '%dS%s' % (m['comp'].count('S'), '+C' if 'C' in m['comp'] else '')
            for key in ('all', spawn, spawn + ' ' + cls):
                c = tab[key]
                c[0] += not y0
                c[1] += (not y0) and y1
                c[2] += y0
                c[3] += y0 and not y1
            panel[m['split']][0] += (not y0) and y1
            panel[m['split']][1] += y0 and not y1
        print('%s   by panel net: %s' % (arm, '  '.join('%s %+d' % (p, v[0] - v[1]) for p, v in sorted(panel.items()))))
        for key in ('all', 'dispersed', 'clustered'):
            print('   %-26s %s' % (key, cell(tab[key])))
        for cls in sorted({k.split(' ')[1] for k in tab if ' ' in k}):
            print('   %-26s %s | %-26s %s' % ('dispersed ' + cls, cell(tab['dispersed ' + cls]), 'clustered ' + cls, cell(tab['clustered ' + cls])))


if __name__ == '__main__':
    main(sys.argv[1:])
