"""Who could shoot whom with impunity? Uses the analysis-only opponent snapshots."""
import collections
import math
import statistics as st
import sys

import lib
import opponent

NAME = {73: 'Z', 74: 'S', 4: 'C'}


def per_game(rows):
    """Beats and HP in which one side can reach the other without being reachable itself."""
    out = collections.defaultdict(float)
    for a, b in zip(rows, rows[1:]):
        live = {k: u for k, u in a['allies'].items() if u['alive']}
        foes = {k: u for k, u in a['enemies'].items() if u['alive']}
        if not live or not foes:
            continue
        we_hit = {e: [k for k, w in live.items() if opponent.reach(w, v) >= math.dist(w['pos'], v['pos'])] for e, v in foes.items()}
        they_hit = {k: [e for e, v in foes.items() if opponent.reach(v, w) >= math.dist(w['pos'], v['pos'])] for k, w in live.items()}
        for k, w in live.items():
            x = b['allies'][k]
            lost = max(0., w['hp'] + w['shield'] - x['hp'] - x['shield'])
            free = bool(they_hit[k]) and not any(k in we_hit[e] for e in they_hit[k])
            out['beats exposed'] += bool(they_hit[k])
            out['beats exposed alone'] += free
            out['HP lost while exposed alone'] += lost if free else 0.
            out['HP lost'] += lost
            out['beats ' + NAME[w['type']] + ' exposed alone'] += free
        for e, v in foes.items():
            free = bool(we_hit[e]) and not any(e in they_hit[k] for k in we_hit[e])
            out['beats foe exposed alone'] += free
    return out


def main(split='dev1o', arm='forward_model'):
    groups = collections.defaultdict(list)
    meta = {g['index']: g for g in lib.panel('dev1', arm)}
    for i, rows in enumerate(opponent.games(split, arm), 1):
        g = meta[i]
        key = ('dispersed' if g['roster']['dispersed'] else 'clustered') + (' win' if g['outcome'] == 'win' else ' NON-WIN')
        groups[key].append(per_game(rows))
    keys = ['beats exposed', 'beats exposed alone', 'HP lost', 'HP lost while exposed alone',
            'beats Z exposed alone', 'beats S exposed alone', 'beats C exposed alone', 'beats foe exposed alone']
    print('%-20s %4s ' % ('group', 'n') + ' '.join('%9s' % k.replace('beats ', '').replace('exposed alone', 'alone').replace('HP lost', 'HP') for k in keys))
    for name in ('dispersed win', 'dispersed NON-WIN', 'clustered win', 'clustered NON-WIN'):
        S = groups.get(name, [])
        if S:
            print('%-20s %4d ' % (name, len(S)) + ' '.join('%9.1f' % (st.mean(x[k] for x in S)) for k in keys))


if __name__ == '__main__':
    main(*sys.argv[1:])
