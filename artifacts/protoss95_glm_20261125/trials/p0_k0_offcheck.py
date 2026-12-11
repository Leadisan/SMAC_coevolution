"""Zero-difference regression: with the skill switched off, the K0 module must give exactly the frozen deployment's orders.

  p0_k0_offcheck.py <off arm> <frozen arm> <count per split> <seed>
Plays <count> random games of dev1 (indices 1..200) and <count> random games of sh1 (indices 1..1000) with the off arm and
compares every command of every beat with the frozen arm's recorded game of the same opening.
"""
import random
import sys
import lib
import p0_run


def main(off, frozen, count, seed):
    rng = random.Random(seed)
    picks = [('dev1', i) for i in sorted(rng.sample(range(1, 201), count))] + [('sh1', i) for i in sorted(rng.sample(range(1, 1001), count))]
    p0_run.main(off, 20, ['%s:%d' % (s, i) for s, i in picks])
    lines, differing, beats = [], 0, 0
    for n, (split, index) in enumerate(picks, 1):
        a, b = lib.game(split, frozen, index), lib.game(split, off, index)
        x, y = [r['actions'] for r in a['rows']], [r['actions'] for r in b['rows']]
        diff = (max(len(x), len(y)) - min(len(x), len(y))) + sum(1 for p, q in zip(x, y) for u, v in zip(p, q) if u != v)
        same_end = a['outcome'] == b['outcome']
        differing += diff
        beats += len(y)
        lines.append('off-check %2d/%d: %-4s %03d  frozen %d beats  off %d beats  commands differing: %d  same outcome: %s  %s'
                     % (n, len(picks), split, index, len(x), len(y), diff, 'yes' if same_end else 'NO', 'IDENTICAL' if diff == 0 and same_end else 'MISMATCH'))
    lines.append('p0=off zero-difference check: %d games (%d dev1 + %d sh1), %d beats, %d commands differ (%s vs %s)'
                 % (len(picks), count, count, beats, differing, off, frozen))
    text = '\n'.join(lines)
    print(text)
    open('p0_k0_offcheck.txt', 'w').write(text + '\n')
    assert differing == 0


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
