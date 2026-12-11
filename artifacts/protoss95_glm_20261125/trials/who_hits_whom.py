"""Damage by victim and by shooter type while both sides are at full strength."""
import collections
import sys

import lib
import opponent


def main(split='dev1o', arm='forward_model'):
    meta = {g['index']: g for g in lib.panel('dev1', arm)}
    take = collections.defaultdict(lambda: collections.defaultdict(float))
    deal = collections.defaultdict(lambda: collections.defaultdict(float))
    games = collections.Counter()
    exposure = collections.defaultdict(lambda: collections.defaultdict(float))
    for i, rows in enumerate(opponent.games(split, arm), 1):
        g = meta[i]
        if not g['roster']['dispersed']:
            continue
        key = 'win' if g['outcome'] == 'win' else 'NON-WIN'
        games[key] += 1
        for a, b in zip(rows, rows[1:]):
            live = {k: u for k, u in a['allies'].items() if u['alive']}
            foes = {k: u for k, u in a['enemies'].items() if u['alive']}
            if len(live) < 5 or len(foes) < 5:
                break
            for k, w in live.items():
                lost = max(0., w['hp'] + w['shield'] - b['allies'][k]['hp'] - b['allies'][k]['shield'])
                take[key][lib.NAME[w['type']]] += lost
                n = sum(1 for v in foes.values() if opponent.reach(v, w) >= __import__('math').dist(w['pos'], v['pos']))
                exposure[key][lib.NAME[w['type']] + str(min(n, 3))] += 1
            for k, v in foes.items():
                lost = max(0., v['hp'] + v['shield'] - b['enemies'][k]['hp'] - b['enemies'][k]['shield'])
                deal[key][lib.NAME[v['type']]] += lost
    for key in ('win', 'NON-WIN'):
        n = games[key]
        print('%s (%d dispersed games), per game while both sides are at full strength' % (key, n))
        print('   our damage taken by our type  :', {t: round(v / n) for t, v in sorted(take[key].items())})
        print('   our damage dealt by enemy type:', {t: round(v / n) for t, v in sorted(deal[key].items())})
        print('   unit-beats our type is inside 1/2/3+ enemies reach:', {t: round(v / n, 1) for t, v in sorted(exposure[key].items())})


if __name__ == '__main__':
    main(*sys.argv[1:])
