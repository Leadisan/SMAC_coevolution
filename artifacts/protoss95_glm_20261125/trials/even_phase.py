"""Reach balance and exchange while both sides are at full strength (before the first removal)."""
import collections
import math
import sys

import lib
import opponent


def per_game(rows, meta_rows):
    out = []
    for a, b in zip(rows, rows[1:]):
        live = {k: u for k, u in a['allies'].items() if u['alive']}
        foes = {k: u for k, u in a['enemies'].items() if u['alive']}
        if len(live) < 5 or len(foes) < 5:
            break
        ours = sum(any(opponent.reach(w, v) >= math.dist(w['pos'], v['pos']) for v in foes.values()) for w in live.values())
        theirs = sum(any(opponent.reach(v, w) >= math.dist(w['pos'], v['pos']) for w in live.values()) for v in foes.values())
        taken = sum(max(0., w['hp'] + w['shield'] - b['allies'][k]['hp'] - b['allies'][k]['shield']) for k, w in live.items())
        dealt = sum(max(0., v['hp'] + v['shield'] - b['enemies'][k]['hp'] - b['enemies'][k]['shield']) for k, v in foes.items())
        out.append((a['step'], ours - theirs, taken, dealt))
    return out


def main(split='dev1o', arm='forward_model'):
    meta = {g['index']: g for g in lib.panel('dev1', arm)}
    groups = collections.defaultdict(list)
    for i, rows in enumerate(opponent.games(split, arm), 1):
        g = meta[i]
        key = ('dispersed' if g['roster']['dispersed'] else 'clustered') + (' win' if g['outcome'] == 'win' else ' NON-WIN')
        groups[key].append(per_game(rows, g['rows']))
    for name in ('dispersed win', 'dispersed NON-WIN', 'clustered win', 'clustered NON-WIN'):
        S = groups.get(name, [])
        if not S:
            continue
        agg = collections.defaultdict(lambda: [0., 0., 0])
        by_time = collections.defaultdict(lambda: [0., 0.])
        length = 0
        for rows in S:
            length += len(rows)
            for step, bal, taken, dealt in rows:
                k = max(-3, min(3, bal))
                agg[k][0] += dealt
                agg[k][1] += taken
                agg[k][2] += 1
                w = 'beats 1-10' if step <= 10 else 'beats 11-20' if step <= 20 else 'beats 21+'
                by_time[w][0] += dealt
                by_time[w][1] += taken
        print('%-20s full-strength beats per game %.1f | by balance: %s' % (
            name, length / len(S), ' '.join('%+d:%4.1f' % (k, v[2] / len(S)) for k, v in sorted(agg.items()))))
        print('%-20s exchange ratio by balance: %s | by time: %s' % (
            '', ' '.join('%+d:%4.2f' % (k, v[0] / max(1., v[1])) for k, v in sorted(agg.items())),
            ' '.join('%s %.2f' % (k, v[0] / max(1., v[1])) for k, v in sorted(by_time.items()))))


if __name__ == '__main__':
    main(*sys.argv[1:])
