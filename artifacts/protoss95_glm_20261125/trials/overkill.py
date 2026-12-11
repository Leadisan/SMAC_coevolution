"""How much of our own fire goes to targets that were already doomed? Public trace only.

A shot is inferred from our unit's cooldown reset. A shot counts as redundant when the
damage already fired at the same target in the two previous beats covers its current HP.
"""
import collections
import sys

import lib

DMG = {(73, 73): 16, (73, 74): 16, (73, 4): 14, (74, 73): 13, (74, 74): 18, (74, 4): 18, (4, 73): 30, (4, 74): 20, (4, 4): 20}


def shots(rows):
    out = []
    for now, nxt in zip(rows, rows[1:]):
        for a, u in now['allies'].items():
            if a not in nxt['allies'] or u[4] is None:
                continue
            fired = nxt['allies'][a][4] > max(0., u[4] - 8) + .3
            act = now['actions'][int(a[1:])]
            if fired and act >= 6:
                e = 'e' + str(act - 6)
                if e in now['visible_enemies']:
                    out.append((now['step'], u[0], e, now['visible_enemies'][e][0], lib.hp(now['visible_enemies'][e])))
    return out


def summarise(games):
    total = collections.Counter()
    redundant = collections.Counter()
    by_type = collections.defaultdict(lambda: [0, 0])
    for g in games:
        recent = collections.defaultdict(float)   # (beat, enemy) -> damage fired
        for t, ty, e, ety, hp in shots(g['rows']):
            inflight = recent[(t - 1, e)] + recent[(t - 2, e)]
            dmg = DMG.get((ty, ety), 13)
            total['shots'] += 1
            total['damage'] += dmg
            by_type[lib.NAME[ty]][0] += 1
            if inflight >= hp:
                redundant['shots'] += 1
                redundant['damage'] += dmg
                by_type[lib.NAME[ty]][1] += 1
            recent[(t, e)] += dmg
    print('our shots %d, inferred damage %d | redundant: %d shots (%.0f%%), %d damage (%.0f%%)' % (
        total['shots'], total['damage'], redundant['shots'], 100 * redundant['shots'] / max(1, total['shots']),
        redundant['damage'], 100 * redundant['damage'] / max(1, total['damage'])))
    print('by shooter type (shots, redundant):', {k: (v[0], v[1], '%.0f%%' % (100 * v[1] / max(1, v[0]))) for k, v in by_type.items()})


if __name__ == '__main__':
    arm = sys.argv[1] if len(sys.argv) > 1 else 'forward_model'
    splits = sys.argv[2:] or ('dev1', 'dev2', 'dev3')
    games = []
    for s in splits:
        games += lib.panel(s, arm)
    for name, S in (('wins', [g for g in games if g['outcome'] == 'win']), ('non-wins', [g for g in games if g['outcome'] != 'win'])):
        print(name, len(S))
        summarise(S)


def kill_excess(games):
    """Excess damage still in flight when an enemy dies.

    73% of a ranged shot's damage lands in the beat after it is fired, so the damage
    in flight when an enemy is last seen equals that share of the previous beat's shots
    plus all of the current beat's shots. Zealot damage is immediate and excluded.
    """
    total = excess_total = deaths = 0
    by_killers = collections.defaultdict(lambda: [0, 0])
    for g in games:
        fired = collections.defaultdict(float)   # (beat, enemy) -> ranged damage fired
        seen = {}
        for r in g['rows']:
            for e, v in r['visible_enemies'].items():
                seen[e] = (r['step'], lib.hp(v))
        for t, ty, e, ety, hp in shots(g['rows']):
            if ty != 73:
                fired[(t, e)] += DMG.get((ty, ety), 13)
                total += DMG.get((ty, ety), 13)
        for e, (L, hL) in seen.items():
            if e in g['rows'][-1]['visible_enemies'] and g['outcome'] != 'win':
                continue  # survived
            prev = None
            for r in g['rows']:
                if r['step'] == L - 1 and e in r['visible_enemies']:
                    prev = lib.hp(r['visible_enemies'][e])
            if prev is None or hL <= 0:
                continue
            inflight = .73 * fired.get((L - 1, e), 0.) + fired.get((L, e), 0.)
            excess = max(0., inflight - hL)
            deaths += 1
            excess_total += excess
            n = sum(1 for k in fired if k[1] == e and L - 1 <= k[0] <= L)
            by_killers[min(n, 4)][0] += 1
            by_killers[min(n, 4)][1] += excess
    print('enemy deaths %d, excess in flight at death %d (%.1f%% of all ranged damage %d), mean %.1f per death' % (
        deaths, excess_total, 100 * excess_total / max(1, total), total, excess_total / max(1, deaths)))
    print('by number of beats with ranged shots at it in the last two beats:', {k: (v[0], '%.1f' % (v[1] / max(1, v[0]))) for k, v in sorted(by_killers.items())})


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'kills':
    games = []
    for s in ('dev1', 'dev2', 'dev3'):
        games += lib.panel(s, 'forward_model')
    kill_excess(games)
