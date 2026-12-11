"""Local numbers around each allied death: how many enemies could reach it, how many teammates could answer."""
import collections
import math
import sys

import lib
import opponent

NAME = {73: 'Z', 74: 'S', 4: 'C'}


def deaths(rows):
    out = []
    for a, b in zip(rows, rows[1:]):
        live = {k: u for k, u in a['allies'].items() if u['alive']}
        foes = {k: u for k, u in a['enemies'].items() if u['alive']}
        for k, u in live.items():
            if b['allies'][k]['alive']:
                continue
            on_me = [e for e, v in foes.items() if opponent.reach(v, u) >= math.dist(v['pos'], u['pos'])]
            answer = {m for m, w in live.items() if m != k and any(opponent.reach(w, foes[e]) >= math.dist(w['pos'], foes[e]['pos']) for e in on_me)}
            near = sum(math.dist(w['pos'], u['pos']) <= 6 for m, w in live.items() if m != k)
            out.append((NAME[u['type']], len(on_me), len(answer), near, len(live) - 1, len(foes) - 1))
    return out


def main(split='dev1o', arm='forward_model'):
    meta = {g['index']: g for g in lib.panel('dev1', arm)}
    groups = collections.defaultdict(list)
    for i, rows in enumerate(opponent.games(split, arm), 1):
        g = meta[i]
        key = ('dispersed' if g['roster']['dispersed'] else 'clustered') + (' win' if g['outcome'] == 'win' else ' NON-WIN')
        groups[key] += deaths(rows)
    for name in ('dispersed win', 'dispersed NON-WIN', 'clustered win', 'clustered NON-WIN'):
        D = groups.get(name, [])
        if not D:
            continue
        n = max(1, len(meta) and sum(1 for g in meta.values() if ('dispersed' if g['roster']['dispersed'] else 'clustered') + (' win' if g['outcome'] == 'win' else ' NON-WIN') == name))
        print('%-20s deaths per game %.2f' % (name, len(D) / n))
        c = collections.Counter()
        for ty, on_me, answer, near, mates, foes in D:
            c['enemies reaching it: %d' % min(on_me, 3)] += 1
            c['teammates able to answer: %d' % min(answer, 3)] += 1
            c['type %s' % ty] += 1
            c['team %dv%d at that moment' % (mates + 1, foes + 1) if mates + 1 <= foes + 1 else 'team ahead'] += 1
        for k in sorted(c):
            print('    %-34s %4d  (%3.0f%%)' % (k, c[k], 100 * c[k] / len(D)))


if __name__ == '__main__':
    main(*sys.argv[1:])
