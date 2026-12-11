"""Flip rates of a mid-game switch by the baseline's own estimated win probability at the switch beat."""
import json
import sys

import numpy as np

import lib
import valuefeat as V

ROSTER_MAX = {'S': 160., 'Z': 150., 'C': 350.}
BINS = (0, .5, .7, .85, .95, 1.01)


def main(beats, arms):
    meta = json.load(open(lib.HERE / 'scripts' / 'gD_meta.json'))
    weights = json.load(open(lib.HERE / 'scripts' / 'value_s2_len64.json'))['beats']
    print('flip rates by estimated win probability at the switch beat (baseline s2_len64 on 600 natural dev openings)')
    print('%-10s %-4s %-14s %-9s %-9s %-9s %-9s %-9s' % ('alt', 'beat', '', 'p<0.5', '0.5-0.7', '0.7-0.85', '0.85-0.95', '>=0.95'))
    for arm in arms:
        for beat in beats:
            if '%s_b%d' % (arm.rsplit('_b', 1)[0].replace('gD_', '').replace('gE_', ''), beat) not in arm:
                continue
            w = weights[str(beat)]
            mean, std, wt = np.array(w['mean']), np.array(w['std']), np.array(w['w'])
            cells = {b: [0, 0, 0, 0] for b in range(len(BINS) - 1)}  # losses, rescued, wins, lost
            for k, m in enumerate(meta, 1):
                g = lib.game('gD', arm, k)
                base = lib.game(m['split'], 's2_len64', m['index'])
                if g is None or len(base['rows']) < beat or beat < 5 or not base['rows'][beat - 1]['allies']:
                    continue
                x = np.array(V.features(base['rows'], beat, sum(ROSTER_MAX[c] for c in m['comp']), m['dispersed']))
                p = float(1 / (1 + np.exp(-(np.r_[(x - mean) / std, 1] @ wt))))
                b = next(i for i in range(len(BINS) - 1) if BINS[i] <= p < BINS[i + 1])
                y0, y1 = base['outcome'] == 'win', g['outcome'] == 'win'
                cells[b][0] += not y0
                cells[b][1] += (not y0) and y1
                cells[b][2] += y0
                cells[b][3] += y0 and not y1
            line = '%-10s %-4d %-14s' % (arm.split('_')[1], beat, 'games L+W')
            line += ' '.join('%2d+%3d   ' % (c[0], c[2]) for c in cells.values())
            print(line)
            print('%-10s %-4s %-14s' % ('', '', 'flipped L->W') + ' '.join('%2d/%-2d=%3.0f%%' % (c[1], c[0], 100 * c[1] / max(1, c[0])) for c in cells.values()))
            print('%-10s %-4s %-14s' % ('', '', 'flipped W->L') + ' '.join('%2d/%-3d=%2.0f%%' % (c[3], c[2], 100 * c[3] / max(1, c[2])) for c in cells.values()))


if __name__ == '__main__':
    main([int(b) for b in sys.argv[1].split(',')], sys.argv[2:])
