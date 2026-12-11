"""Summarise a sweep on one panel: paired against the reference arm, plus funnel counters. Analysis only."""
import collections
import statistics as st
import sys

import lib


def main(panel, ref, prefix='m2_'):
    base = {g['index']: g for g in lib.panel(panel, ref)}
    print('%s reference %s: %s' % (panel, ref, lib.count(list(base.values()))))
    print('%-18s %5s %6s %6s %6s  %-22s %s' % ('arm', 'wins', 'resc.', 'lost', 'diff', 'muster beats / HP lost in muster', 'leash pulls per game'))
    for path in sorted(__import__('pathlib').Path('arms').glob(prefix + '*.json')):
        arm = path.stem
        cand = {g['index']: g for g in lib.panel(panel, arm)}
        if not cand:
            continue
        common = [k for k in cand if k in base]
        won = lambda g: g['outcome'] == 'win'
        resc = sum(not won(base[k]) and won(cand[k]) for k in common)
        lost = sum(won(base[k]) and not won(cand[k]) for k in common)
        muster, lost_hp, pulls = [], [], []
        for k in common:
            g = cand[k]
            hp0 = sum(lib.hp(u) for u in g['rows'][0]['allies'].values())
            m = [r for r in g['rows'] if (r.get('tactic') or {}).get('phase') == 'muster']
            muster.append(len(m))
            lost_hp.append(hp0 - sum(lib.hp(u) for u in m[-1]['allies'].values()) if m else 0.)
            pulls.append(sum(len((r.get('tactic') or {}).get('pulled') or []) for r in g['rows']))
        print('%-18s %5d %6d %6d %+6d  %5.1f / %6.1f            %5.1f   (n=%d)' % (
            arm, sum(won(g) for g in cand.values()), resc, lost, resc - lost,
            st.mean(muster) if muster else 0., st.mean(lost_hp) if lost_hp else 0., st.mean(pulls) if pulls else 0., len(common)))


if __name__ == '__main__':
    main(*sys.argv[1:])
