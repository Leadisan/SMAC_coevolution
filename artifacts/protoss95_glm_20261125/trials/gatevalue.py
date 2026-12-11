"""Value of the gate from the switch-everyone experiment: for each beat, threshold and alternative, count what the
gated policy would have won on games where both outcomes (with and without the switch) were played."""
import json
import sys

import numpy as np

import lib
import valuefeat as V

ROSTER_MAX = {'S': 160., 'Z': 150., 'C': 350.}


def load(arm, beat, meta):
    weights = json.load(open(lib.HERE / 'scripts' / 'value_s2_len64.json'))['beats'][str(beat)]
    mean, std, w = np.array(weights['mean']), np.array(weights['std']), np.array(weights['w'])
    rows = []
    for k, m in enumerate(meta, 1):
        g = lib.game('gD', arm, k)
        if g is None:
            continue
        base = lib.game(m['split'], 's2_len64', m['index'])
        p = None
        if len(base['rows']) >= beat and base['rows'][beat - 1]['allies'] and beat >= 5:
            x = np.array(V.features(base['rows'], beat, sum(ROSTER_MAX[c] for c in m['comp']), m['dispersed']))
            p = float(1 / (1 + np.exp(-(np.r_[(x - mean) / std, 1] @ w))))
        rows.append(dict(k=k, y0=base['outcome'] == 'win', y1=g['outcome'] == 'win', p=p, disp=m['dispersed'], comp=m['comp']))
    return rows


def main(beats, arms):
    meta = json.load(open(lib.HERE / 'scripts' / 'gD_meta.json'))
    print('gated policy value on the 600 natural dev openings (baseline s2_len64: 536 wins)')
    print('%-7s %-5s %5s %6s | ' % ('alt', 'beat', 'flip+', 'flip-') + ' '.join('p<%.2f:flag resc lost net' % t for t in (0.6, 0.7, 0.8, 0.9)))
    for arm in arms:
        for beat in beats:
            rows = load(arm, beat, meta)
            have = [r for r in rows if r['p'] is not None]
            up = sum(r['y1'] and not r['y0'] for r in rows)
            down = sum(not r['y1'] and r['y0'] for r in rows)
            line = '%-7s %-5d %5d %6d | ' % (arm.replace('gD_', ''), beat, up, down)
            for theta in (0.6, 0.7, 0.8, 0.9):
                gain = sum((r['y1'] if r['p'] < theta else r['y0']) and not r['y0'] for r in have) - sum(r['y0'] and not r['y1'] and r['p'] < theta for r in have)
                line += '%4d %4d %4d %+3d | ' % (sum(r['p'] < theta for r in have), sum(r['p'] < theta and r['y1'] and not r['y0'] for r in have),
                                                 sum(r['p'] < theta and r['y0'] and not r['y1'] for r in have), gain)
            print(line + '(%d games with a value)' % len(have))


if __name__ == '__main__':
    main([int(b) for b in sys.argv[1].split(',')], sys.argv[2:])
