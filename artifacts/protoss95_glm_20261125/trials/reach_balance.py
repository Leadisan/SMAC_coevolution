"""Exchange rate as a function of the local reach balance (allies able to hit minus enemies able to hit)."""
import collections
import math
import sys

import lib
import opponent


def per_game(rows):
    out = []
    for a, b in zip(rows, rows[1:]):
        live = {k: u for k, u in a['allies'].items() if u['alive']}
        foes = {k: u for k, u in a['enemies'].items() if u['alive']}
        if not live or not foes:
            continue
        ours = sum(any(opponent.reach(w, v) >= math.dist(w['pos'], v['pos']) for v in foes.values()) for w in live.values())
        theirs = sum(any(opponent.reach(v, w) >= math.dist(w['pos'], v['pos']) for w in live.values()) for v in foes.values())
        taken = sum(max(0., w['hp'] + w['shield'] - b['allies'][k]['hp'] - b['allies'][k]['shield']) for k, w in live.items())
        dealt = sum(max(0., v['hp'] + v['shield'] - b['enemies'][k]['hp'] - b['enemies'][k]['shield']) for k, v in foes.items())
        out.append((ours - theirs, ours, theirs, taken, dealt))
    return out


def main(split='dev1o', arm='forward_model'):
    meta = {g['index']: g for g in lib.panel('dev1', arm)}
    groups = collections.defaultdict(list)
    for i, rows in enumerate(opponent.games(split, arm), 1):
        g = meta[i]
        key = ('dispersed' if g['roster']['dispersed'] else 'clustered') + (' win' if g['outcome'] == 'win' else ' NON-WIN')
        groups[key].append(per_game(rows))
    print('exchange = damage dealt / damage taken, pooled over beats in each reach-balance bucket')
    for name in ('dispersed win', 'dispersed NON-WIN', 'clustered win', 'clustered NON-WIN'):
        S = groups.get(name, [])
        if not S:
            continue
        agg = collections.defaultdict(lambda: [0., 0., 0])
        for rows in S:
            for bal, ours, theirs, taken, dealt in rows:
                k = max(-4, min(4, bal))
                agg[k][0] += dealt
                agg[k][1] += taken
                agg[k][2] += 1
        print('%-20s beats per game by balance: %s' % (name, ' '.join('%+d:%5.1f' % (k, v[2] / len(S)) for k, v in sorted(agg.items()))))
        print('%-20s exchange ratio         : %s' % ('', ' '.join('%+d:%5.2f' % (k, v[0] / max(1., v[1])) for k, v in sorted(agg.items()))))


if __name__ == '__main__' and sys.argv[1:2] == ['balance']:
    main(*sys.argv[2:])


def gaps(split='dev1o', arm='forward_model'):
    """In beats with negative reach balance, how far are the other allies from reaching the enemies that can hit us?"""
    meta = {g['index']: g for g in lib.panel('dev1', arm)}
    tab = collections.defaultdict(lambda: collections.Counter())
    exposed_type = collections.defaultdict(collections.Counter)
    for i, rows in enumerate(opponent.games(split, arm), 1):
        g = meta[i]
        if not g['roster']['dispersed']:
            continue
        key = 'win' if g['outcome'] == 'win' else 'NON-WIN'
        for a in rows:
            live = {k: u for k, u in a['allies'].items() if u['alive']}
            foes = {k: u for k, u in a['enemies'].items() if u['alive']}
            if not live or not foes:
                continue
            can_hit = {e: [k for k, w in live.items() if opponent.reach(w, v) >= math.dist(w['pos'], v['pos'])] for e, v in foes.items()}
            hits_us = {k: [e for e, v in foes.items() if opponent.reach(v, w) >= math.dist(w['pos'], v['pos'])] for k, w in live.items()}
            ours = sum(bool(v) for v in can_hit.values())
            theirs = sum(bool(v) for v in hits_us.values())
            if ours >= theirs:
                continue
            for k, es in hits_us.items():
                if not es:
                    continue
                exposed_type[key][lib.NAME[live[k]['type']] + ('%d foes' % min(len(es), 3))] += 1
                for e in es:
                    if can_hit[e]:
                        continue
                    others = [math.dist(w['pos'], foes[e]['pos']) - opponent.reach(w, foes[e]) for m, w in live.items() if m != k]
                    if not others:
                        tab[key]['no other ally'] += 1
                        continue
                    gap = min(others)
                    tab[key]['gap %.0f' % min(9, 2 * (gap // 2))] += 1
    for key in ('win', 'NON-WIN'):
        print(key, '| exposed ally by type and foes reaching it:', dict(exposed_type[key].most_common(8)))
        print(key, '| enemy-hits-us-but-nobody-can-answer, by nearest other ally gap (2-unit bins):', dict(sorted(tab[key].items())))


if __name__ == '__main__' and sys.argv[1:] and sys.argv[1] == 'gaps':
    gaps(*sys.argv[2:])
