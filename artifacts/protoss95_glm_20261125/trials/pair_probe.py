"""Narrow mechanism probe for the first two-person multi-beat skill, read off the frozen deployment G's own games.

  pair_probe.py            candidate A and candidate B on dev1-3 (600 games) + sh1 first 600 games, arm k_kiteafter
  pair_probe.py A          candidate A only
  pair_probe.py B          candidate B only, including five typical games

Weapon reach is computed pair by pair from the two units' real weapon range and radii
(zealot 0.1 / stalker 6.0 / colossus 7.0; radii 0.5 / 0.625 / 1.0). Nothing is hard-coded to 7.25.
Candidate A (edge pull + cover): unit a is reloading, stands at the edge of enemy e's real reach so that one step
    back would leave it, and a teammate b is ready within one beat and can attack e now or after one step.
Candidate B (zealot block + ranged rescue): an enemy zealot is walking toward one of our stalkers and one of our
    zealots is within 3 units of it.
"""
import collections
import math
import statistics as st
import sys
from pathlib import Path

import lib

ARM = 'k_kiteafter'
PANELS = [('dev1', 200), ('dev2', 200), ('dev3', 200), ('sh1', 600)]
RANGE = {73: .1, 74: 6., 4: 7.}
RADIUS = {73: .5, 74: .625, 4: 1.}
LIMIT = {73: 2., 74: 6., 4: 7.}          # the game's attack-command distance limit by unit type
FULL = {73: 150., 74: 160., 4: 350.}
NAME = {73: 'zealot', 74: 'stalker', 4: 'colossus'}
DIRS = [(0, 1), (0, -1), (1, 0), (-1, 0)]
HERE = Path(__file__).resolve().parent


def reach(attacker, target):
    return RANGE[attacker] + RADIUS[attacker] + RADIUS[target]


def shift(p, k, length):
    q = (p[0] + DIRS[k][0] * length, p[1] + DIRS[k][1] * length)
    return (min(32., max(0., q[0])), min(32., max(0., q[1])))


def fired(u, v):
    return u[4] is not None and v[4] is not None and v[4] > max(0., u[4] - 8) + .3


def step_lengths(games):
    """Median displacement in one beat after a move order, per unit type (how long 'one step' really is)."""
    moved = collections.defaultdict(list)
    for g in games:
        for now, nxt in zip(g['rows'], g['rows'][1:]):
            for a, u in now['allies'].items():
                i = int(a[1:])
                if a in nxt['allies'] and 2 <= now['actions'][i] <= 5:
                    moved[u[0]].append(math.dist(u[1], nxt['allies'][a][1]))
    return {t: st.median(v) for t, v in moved.items()}


def load(limit_sh1=600):
    games = []
    for split, count in PANELS:
        n = min(count, limit_sh1) if split == 'sh1' else count
        games += [g for g in lib.panel(split, ARM) if g['index'] <= n]
    return games


# ---------------------------------------------------------------- candidate A
def candidate_a(games, STEP, edge_in=.5, edge_out=.75, reload_cd=8., cover_ready=12., strict=False):
    """Every opportunity unit-beat, plus a tally of how exposed reloading and other units are at the enemies' edge."""
    beats = []
    exposed = collections.Counter()
    for gi, g in enumerate(games):
        R = g['rows']
        for t in range(len(R) - 1):
            now, nxt = R[t], R[t + 1]
            foes = now['visible_enemies']
            live = {a: u for a, u in now['allies'].items()}
            if not foes:
                continue
            for a, u in live.items():
                if u[4] is None:
                    continue
                i = int(a[1:])
                state = (g['outcome'], NAME[u[0]], 'reloading (cd > 8)' if u[4] > 8 else 'other cooldown')
                for e, v in foes.items():
                    d = math.dist(u[1], v[1])
                    gap = d - reach(v[0], u[0])
                    edge = -edge_in <= gap <= edge_out
                    exposed[state + ('unit-beats',)] += 1
                    exposed[state + ('at an enemy edge',)] += edge
                    if not edge or u[4] <= reload_cd or a not in nxt['allies']:
                        continue
                    if d + STEP[u[0]] - reach(v[0], u[0]) <= .05:      # one step back would not leave e's reach
                        continue
                    cover = strict_cover = False
                    for b, w in live.items():
                        if b == a or w[4] is None or w[4] > cover_ready:
                            continue
                        now_ok = math.dist(w[1], v[1]) <= LIMIT[w[0]]
                        step_ok = any(math.dist(shift(w[1], k, STEP[w[0]]), v[1]) <= LIMIT[w[0]] for k in range(4))
                        if now_ok or step_ok:
                            cover = True
                            strict_cover = strict_cover or (w[4] <= 4 and now_ok)
                    if not cover or (strict and not strict_cover):
                        continue
                    d_next = math.dist(nxt['allies'][a][1], nxt['visible_enemies'][e][1]) if e in nxt['visible_enemies'] else None
                    beats.append(dict(gi=gi, outcome=g['outcome'], dispersed=g['roster']['dispersed'], t=t, a=NAME[u[0]], e=NAME[v[0]],
                                      strict=strict_cover, order='attack' if now['actions'][i] >= 6 else 'move' if now['actions'][i] >= 2 else 'stop',
                                      pulled=d_next is not None and d_next - d >= .3,
                                      escaped=d_next is not None and d_next - reach(v[0], u[0]) > 0,
                                      hit=u[2] + u[3] - nxt['allies'][a][2] - nxt['allies'][a][3] >= 1,
                                      lost=max(0., u[2] + u[3] - nxt['allies'][a][2] - nxt['allies'][a][3]),
                                      legal=any(now['masks'][i][6 + int(x[1:])] for x in foes), gap=gap))
    return beats, exposed


def report_a(games, STEP):
    print('\n=== candidate A: edge pull + cover')
    print("   opportunity = unit a is reloading, stands at the edge of enemy e's real reach so that one step back leaves it,")
    print('   and a teammate b is ready within one beat and can attack e now or after one step')
    print('   reach used (attacker -> target), centre distance: ' + ', '.join(
        f'{NAME[x]}->{NAME[y]} {reach(x, y):.3f}' for x in RANGE for y in RANGE))
    print("   length of 'one step', measured as the median displacement per beat after a move order in G's own games: " + ', '.join(
        f'{NAME[t]} {v:.2f}' for t, v in sorted(STEP.items())))
    rate = lambda B, key: (100 * sum(bool(key(b)) for b in B) / len(B)) if B else float('nan')
    for label, kw in (('primary: reload = cd > 8, edge = [-0.5, +0.75] around e\'s reach, cover ready by next beat (cd <= 12), attack now or after one step', {}),
                      ('reload = cd > 4 (not sure to fire this beat)', dict(reload_cd=4.)),
                      ('edge = [-1.0, +1.0]', dict(edge_in=1., edge_out=1.)),
                      ('cover must be ready now (cd <= 4) and able to attack e now', dict(strict=True))):
        beats, exposed = candidate_a(games, STEP, **kw)
        print('\n-- ' + label)
        print(f"   {'result':6s} {'games':>5s} {'games with >=1':>14s} {'per game':>9s} {'per 100 game-beats':>18s} {'per game, scattered':>19s}")
        for o in ('win', 'loss'):
            G = [g for g in games if g['outcome'] == o]
            B = [b for b in beats if b['outcome'] == o]
            Bd = [b for b in B if b['dispersed']]
            with_any = len({b['gi'] for b in B})
            nd = sum(g['roster']['dispersed'] for g in G)
            print(f"   {o:6s} {len(G):5d} {with_any:5d} ({100 * with_any / len(G):3.0f}%) {len(B) / len(G):9.1f} "
                  f"{100 * len(B) / sum(len(g['rows']) for g in G):18.2f} {len(Bd) / max(1, nd):19.1f}")
        if kw:
            continue
        c = collections.Counter
        print(f'   composition of the {len(beats)} opportunity unit-beats: pulling unit {dict(c(b["a"] for b in beats))}; '
              f'enemy {dict(c(b["e"] for b in beats))}')
        print(f"   cover ready now and able to attack e now (the strict case): {rate(beats, lambda b: b['strict']):.1f}%")
        print(f"   what G ordered for a at the opportunity beat: {dict(c(b['order'] for b in beats))}")
        moved = [b for b in beats if b['pulled']]
        still = [b for b in beats if not b['pulled']]
        print(f"   a loses HP in the next beat: all {rate(beats, lambda b: b['hit']):.1f}% | G moved a away from e (n={len(moved)}) "
              f"{rate(moved, lambda b: b['hit']):.1f}% | G did not (n={len(still)}) {rate(still, lambda b: b['hit']):.1f}%")
        print(f"   when G moved a away: a had left e's reach by the next beat {rate(moved, lambda b: b['escaped']):.1f}%; "
              f"mean HP lost next beat {sum(b['lost'] for b in moved) / max(1, len(moved)):.1f} (all opportunities {sum(b['lost'] for b in beats) / max(1, len(beats)):.1f})")
        inside = [b for b in beats if b['gap'] <= 0]
        print(f"   a already inside e's reach (gap <= 0): {rate(beats, lambda b: b['gap'] <= 0):.1f}% of opportunities, HP lost next beat "
              f"{rate(inside, lambda b: b['hit']):.1f}% | just outside: {rate([b for b in beats if b['gap'] > 0], lambda b: b['hit']):.1f}%")
        print(f"   a has some attackable enemy this beat (a pull order would replace an attack order): {rate(beats, lambda b: b['legal']):.1f}%")
        for title, key in (('pulling unit', 'a'), ('enemy', 'e')):
            for t in ('zealot', 'stalker', 'colossus'):
                B = [b for b in beats if b[key] == t]
                if B:
                    print(f"   {title} {t:8s} n={len(B):5d}  HP lost next beat {rate(B, lambda b: b['hit']):5.1f}%  mean {sum(b['lost'] for b in B) / len(B):5.1f}"
                          f"  | moved away {rate(B, lambda b: b['pulled']):5.1f}%")
        print('   stratified by pulling unit and enemy type: HP lost by a in the next beat when G moved a away from e vs. not')
        print(f"   {'pulling':9s} {'enemy':9s} {'n':>6s} {'moved away':>11s} {'lost% moved':>11s} {'lost% not':>9s} {'mean moved':>10s} {'mean not':>8s}")
        for a in ('stalker', 'colossus', 'zealot'):
            for e in ('stalker', 'colossus', 'zealot'):
                B = [b for b in beats if b['a'] == a and b['e'] == e]
                M = [b for b in B if b['pulled']]
                N = [b for b in B if not b['pulled']]
                if len(B) >= 300 and len(M) >= 50:
                    print(f"   {a:9s} {e:9s} {len(B):6d} {100 * len(M) / len(B):10.1f}% {rate(M, lambda b: b['hit']):10.1f}% {rate(N, lambda b: b['hit']):8.1f}% "
                          f"{sum(b['lost'] for b in M) / len(M):10.1f} {sum(b['lost'] for b in N) / len(N):8.1f}")
        print('   how common the situation is before the cover requirement (share of unit-beats at an enemy edge):')
        for o in ('win', 'loss'):
            for t in ('stalker', 'colossus', 'zealot'):
                for state in ('reloading (cd > 8)', 'other cooldown'):
                    n, k = exposed[(o, t, state, 'unit-beats')], exposed[(o, t, state, 'at an enemy edge')]
                    print(f"      {o:4s} {t:8s} {state:19s} {100 * k / max(1, n):5.1f}% of {n}")
    return beats


# ---------------------------------------------------------------- candidate B
def charge_events(g, D=6., cos=.6):
    """Runs of consecutive beats in which a visible enemy zealot walks toward one of our stalkers."""
    R = g['rows']
    hits = set()
    for t in range(1, len(R) - 1):
        now = R[t]
        for e, v in now['visible_enemies'].items():
            if v[0] != 73 or e not in R[t - 1]['visible_enemies']:
                continue
            old = R[t - 1]['visible_enemies'][e][1]
            step = (v[1][0] - old[0], v[1][1] - old[1])
            length = math.hypot(*step)
            if length < .3:
                continue
            for s, u in now['allies'].items():
                if u[0] != 74:
                    continue
                d = math.dist(v[1], u[1])
                to = (u[1][0] - old[0], u[1][1] - old[1])
                if reach(73, 74) < d <= D and (step[0] * to[0] + step[1] * to[1]) / (length * math.hypot(*to)) >= cos:
                    hits.add((t, e, s))
    events = []
    while hits:
        t, e, s = min(hits)
        run = [(t, e, s)]
        hits.discard((t, e, s))
        while (run[-1][0] + 1, e, s) in hits:
            run.append((run[-1][0] + 1, e, s))
            hits.discard(run[-1])
        events.append(run)
    return events


STEP = {73: 1.12, 74: 1.48, 4: 1.12}       # one beat of movement by type (measured in report_a)


def geometry(g, t, e, s):
    now = g['rows'][t]
    z, u = now['visible_enemies'][e][1], now['allies'][s][1]
    line = math.dist(z, u)
    nearest = near3 = near_s = on_line = line2 = None
    for w, x in now['allies'].items():
        if x[0] != 73:
            continue
        dz, ds = math.dist(x[1], z), math.dist(x[1], u)
        if nearest is None or dz < math.dist(now['allies'][nearest][1], z):
            nearest = w
        if dz <= 3. and (near3 is None or dz < math.dist(now['allies'][near3][1], z)):
            near3 = w
        if ds <= 3. and (near_s is None or ds < math.dist(now['allies'][near_s][1], u)):
            near_s = w
        if line > .5:
            along = ((x[1][0] - z[0]) * (u[0] - z[0]) + (x[1][1] - z[1]) * (u[1] - z[1])) / line
            lateral = abs((x[1][0] - z[0]) * (u[1] - z[1]) - (x[1][1] - z[1]) * (u[0] - z[0])) / line
            if 0. <= along <= line and lateral <= 2. and (line2 is None or lateral < line2[1]):
                line2 = (w, lateral)
            if 0. <= along <= line and lateral <= 1. and (on_line is None or lateral < on_line[1]):
                on_line = (w, lateral)
    # the block point: on the segment from the charging zealot to our stalker, one melee reach in front of the zealot
    ux, uy = ((u[0] - z[0]) / line, (u[1] - z[1]) / line) if line > .5 else (0., 0.)
    ahead = min(1.2, line / 2)
    block = (z[0] + ux * ahead, z[1] + uy * ahead)
    block_dist = min((math.dist(x[1], block) for x in now['allies'].values() if x[0] == 73), default=float('inf'))
    cover = False
    for b, x in now['allies'].items():
        if x[0] not in (74, 4) or x[4] is None or x[4] > 12:
            continue
        if math.dist(x[1], z) <= LIMIT[x[0]] or any(math.dist(shift(x[1], k, STEP[x[0]]), z) <= LIMIT[x[0]] for k in range(4)):
            cover = True
    return dict(z=z, s=u, line=line, nearest=nearest, near3=near3, near_s=near_s, on_line=on_line, line2=line2,
                block_dist=block_dist, cover=cover)


def first_hit(g, run):
    """Beats until the charging zealot first takes HP off any of our stalkers (censored at the end of the window)."""
    R = g['rows']
    t0, e, s = run[0]
    z = R[t0]['visible_enemies'][e]
    z0 = z[1]
    lateral_max = 0.
    for t in range(t0, min(len(R) - 1, t0 + 15)):
        now, nxt = R[t], R[t + 1]
        if e not in now['visible_enemies']:
            return None, lateral_max, 'zealot lost from sight'
        zp = now['visible_enemies'][e][1]
        target = R[t0]['allies'][s][1]
        lateral_max = max(lateral_max, abs((zp[0] - z0[0]) * (target[1] - z0[1]) - (zp[1] - z0[1]) * (target[0] - z0[0]))
                          / max(.5, math.dist(z0, target)))
        for a, u in now['allies'].items():
            if u[0] == 74 and a in nxt['allies'] and math.dist(zp, u[1]) <= reach(73, 74) + .4:
                if u[2] + u[3] - nxt['allies'][a][2] - nxt['allies'][a][3] >= 1:
                    return t - t0, lateral_max, 'zealot within melee reach'
    return None, lateral_max, 'no hit within 15 beats'


def candidate_b(games):
    scope = [g for g in games if g['roster']['dispersed'] and g['roster']['zealots'] >= 1]
    rows = []
    unitbeats = collections.Counter()
    n_games = collections.Counter()
    for g in scope:
        n_games[g['outcome']] += 1
        had = set()
        for run in charge_events(g):
            t0 = run[0][0]
            geo = geometry(g, t0, *run[0][1:])
            hit, lateral, why = first_hit(g, run)
            row = dict(outcome=g['outcome'], length=len(run), hit=hit, lateral=lateral, why=why,
                       near3=geo['near3'] is not None, near_s=geo['near_s'] is not None, on_line=geo['on_line'] is not None,
                       line2=geo['line2'] is not None, zealots=g['roster']['zealots'], block_dist=geo['block_dist'], cover=geo['cover'],
                       line=geo['line'], t0=t0, e=run[0][1], s=run[0][2], game=g)
            rows.append(row)
            for key in ('near3', 'near_s', 'on_line', 'line2'):
                unitbeats[(g['outcome'], key)] += len(run) if row[key] else 0
                if row[key]:
                    had.add(key)
        for key in had:
            n_games[(g['outcome'], key)] += 1
    return scope, rows, unitbeats, n_games


def report_b(games):
    scope, rows, unitbeats, n_games = candidate_b(games)
    print('\n=== candidate B: zealot block + ranged rescue (scattered spawns with at least one zealot of ours)')
    print('scope: %d games (%d wins, %d losses)' % (len(scope), n_games['win'], n_games['loss']))
    print('   opportunity unit-beat = a visible enemy zealot is walking toward one of our stalkers (between melee reach and 6 units away)')
    classes = (('near3', 'our zealot within 3 of enemy Z'), ('near_s', 'our zealot within 3 of stalker'),
               ('on_line', 'our zealot on the line Z-S'), ('line2', 'our zealot within 2 of the line Z-S'))
    print('   %-5s %6s %s' % ('result', 'games', ' | '.join('%-27s' % c[1] for c in classes)))
    for o in ('win', 'loss'):
        n = n_games[o]
        print('   %-5s %6d %s' % (o, n, ' | '.join('%-27s' % ('%4d games (%3.0f%%) %5.1f/g' % (n_games[(o, key)], 100 * n_games[(o, key)] / max(1, n), unitbeats[(o, key)] / max(1, n)))
                                                        for key, _ in classes)))
    print('   (per class: games with at least one such unit-beat, then such unit-beats per game)')
    for o in ('win', 'loss'):
        total = sum(len(g['rows']) for g in scope if g['outcome'] == o)
        print('   %-5s per 100 game-beats: %s' % (o, ' | '.join('%.2f' % (100 * unitbeats[(o, key)] / total) for key, _ in classes)))
    print('\n   charging events: %d (win %d, loss %d). Does a friendly zealot nearby delay the enemy zealot\'s first swing on a stalker?' % (
        len(rows), sum(r['outcome'] == 'win' for r in rows), sum(r['outcome'] == 'loss' for r in rows)))
    print('   %-34s %6s %9s %12s %14s %14s' % ('group', 'events', 'mean len', 'hit <= 2 b', 'hit <= 5 beats', 'no hit in 15'))
    for key in ('near3', 'near_s', 'line2', 'on_line'):
        for value in (True, False):
            E = [r for r in rows if r[key] == value]
            if not E:
                continue
            print('   %-34s %6d %9.1f %11.0f%% %13.0f%% %13.0f%%' % (
                '%s = %s' % (key, 'yes' if value else 'no'), len(E), sum(r['length'] for r in E) / len(E),
                100 * sum(r['hit'] is not None and r['hit'] <= 2 for r in E) / len(E),
                100 * sum(r['hit'] is not None and r['hit'] <= 5 for r in E) / len(E),
                100 * sum(r['why'] == 'no hit within 15 beats' for r in E) / len(E)))
    by = collections.defaultdict(list)
    for r in rows:
        by[(r['near3'], r['hit'] is not None)].append(r['hit'])
    print('   end of the charging window: ' + '; '.join('%s nearby: %s' % (
        'zealot' if k[0] else 'no zealot', ('first swing after median %.0f beats (n=%d)' % (st.median(v), len(v))) if k[1] else 'no swing (n=%d)' % len(v))
        for k, v in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1]))))
    print('   reasons the window ended: %s' % dict(collections.Counter(r['why'] for r in rows)))
    print('\n   the same comparison inside roster classes (own zealots 1 / 2 / 3), to separate the effect from roster difficulty:')
    print('   %-12s %-8s %7s %9s %12s %14s' % ('own zealots', 'on line', 'events', 'mean len', 'hit <= 2 beats', 'hit <= 5 beats'))
    for z in (1, 2, 3):
        for value in (True, False):
            E = [r for r in rows if r['zealots'] == z and r['on_line'] == value]
            if len(E) >= 30:
                print('   %-12d %-8s %7d %9.1f %11.0f%% %13.0f%%' % (z, 'yes' if value else 'no', len(E), sum(r['length'] for r in E) / len(E),
                      100 * sum(r['hit'] is not None and r['hit'] <= 2 for r in E) / len(E), 100 * sum(r['hit'] is not None and r['hit'] <= 5 for r in E) / len(E)))
    print('\n   what the skill could act on: charging windows that do NOT open with our zealot on the line, by how far our nearest zealot is from the block point')
    print('   (block point = one melee reach in front of the enemy zealot, on its way to the stalker; a zealot moves about %.2f per beat)' % STEP[73])
    print('   %-44s %7s %8s %12s %14s' % ('nearest own zealot to the block point', 'events', 'of all', 'hit <= 2 beats', 'hit <= 5 beats'))
    for lo, hi in ((0., 1.2), (1.2, 2.3), (2.3, 3.4), (3.4, 5.), (5., 1e9)):
        E = [r for r in rows if not r['on_line'] and lo <= r['block_dist'] < hi]
        if E:
            print('   %-44s %7d %7.0f%% %11.0f%% %13.0f%%' % ('%.1f .. %.1f' % (lo, hi) if hi < 1e8 else '> 5.0', len(E), 100 * len(E) / len(rows),
                  100 * sum(r['hit'] is not None and r['hit'] <= 2 for r in E) / len(E), 100 * sum(r['hit'] is not None and r['hit'] <= 5 for r in E) / len(E)))
    E = [r for r in rows if not r['on_line'] and r['block_dist'] < 3.4]
    G = [r for r in E if r['zealots'] >= 1]
    print('   windows not blocked on opening but reachable by a zealot within 3 beats: %d of %d (%.0f%%); they are in %d of the %d games (%.0f%%)' % (
        len(E), len(rows), 100 * len(E) / len(rows), len({(r['game']['split'], r['game']['index']) for r in E}), len(scope),
        100 * len({(r['game']['split'], r['game']['index']) for r in E}) / len(scope)))
    for o in ('win', 'loss'):
        n = sum(g['outcome'] == o for g in scope)
        print('      %s: %.1f such windows per game' % (o, sum(r['outcome'] == o for r in E) / max(1, n)))
    print('\n   ranged cover at the opening of the window (a stalker or colossus of ours ready within a beat, able to attack the enemy zealot now or after one step):')
    print('   %-12s %-8s %7s %12s %14s' % ('on line', 'cover', 'events', 'hit <= 2 beats', 'hit <= 5 beats'))
    for value in (True, False):
        for cov in (True, False):
            E = [r for r in rows if r['on_line'] == value and r['cover'] == cov]
            if E:
                print('   %-12s %-8s %7d %11.0f%% %13.0f%%' % ('yes' if value else 'no', 'yes' if cov else 'no', len(E),
                      100 * sum(r['hit'] is not None and r['hit'] <= 2 for r in E) / len(E), 100 * sum(r['hit'] is not None and r['hit'] <= 5 for r in E) / len(E)))
    print('   windows with ranged cover available: %.0f%% of all' % (100 * sum(r['cover'] for r in rows) / len(rows)))
    return scope, rows


def typical(scope, rows, count=5):
    """Games with a long charging window while one of our zealots is within 3: show the geometry beat by beat."""
    pick = [r for r in rows if r['on_line'] and r['length'] >= 3]
    pick.sort(key=lambda r: (-r['length'], r['game']['split'], r['game']['index']))
    chosen, seen = [], set()
    for want in ('loss', 'loss', 'win', 'win', 'win'):
        for r in pick:
            key = (r['game']['split'], r['game']['index'])
            if r['outcome'] == want and key not in seen:
                chosen.append(r)
                seen.add(key)
                break
    print('\n   five typical games: the longest windows that open with one of our zealots on the line between the charging enemy zealot and our stalker')
    for r in chosen:
        g, run = r['game'], (r['t0'], r['e'], r['s'])
        R = g['rows']
        print('\n   -- %s/%03d %s, roster S%d Z%d C%d; enemy zealot %s charging stalker u%s from beat %d' % (
            g['split'], g['index'], g['outcome'], g['roster']['stalkers'], g['roster']['zealots'], g['roster']['colossus'], r['e'], r['s'][1], r['t0']))
        print('      beat |  Z->S dist  our zealot: id  dist to Z  dist to S  on line (lateral) | Z step: along  sideways | stalker HP%  Z HP% | event')
        t0 = r['t0']
        z0, s0 = R[t0]['visible_enemies'][r['e']][1], R[t0]['allies'][r['s']][1]
        axis = ((s0[0] - z0[0]) / max(.5, math.dist(z0, s0)), (s0[1] - z0[1]) / max(.5, math.dist(z0, s0)))
        first = None
        for t in range(t0, min(len(R) - 1, t0 + 14)):
            now, nxt = R[t], R[t + 1]
            if r['e'] not in now['visible_enemies'] or r['s'] not in now['allies']:
                print('      %5d | enemy zealot or stalker gone from view' % t)
                break
            z, s = now['visible_enemies'][r['e']][1], now['allies'][r['s']][1]
            geo = geometry(g, t, r['e'], r['s'])
            w = geo['nearest']
            wz = math.dist(now['allies'][w][1], z) if w else float('nan')
            ws = math.dist(now['allies'][w][1], s) if w else float('nan')
            prev = R[t - 1]['visible_enemies'].get(r['e'])
            if prev:
                step = (z[0] - prev[1][0], z[1] - prev[1][1])
                along, side = step[0] * axis[0] + step[1] * axis[1], abs(step[0] * axis[1] - step[1] * axis[0])
            else:
                along = side = float('nan')
            u = now['allies'][r['s']]
            ze = now['visible_enemies'][r['e']]
            lost = u[2] + u[3] - nxt['allies'][r['s']][2] - nxt['allies'][r['s']][3] if r['s'] in nxt['allies'] else 0.
            zlost = ze[2] + ze[3] - nxt['visible_enemies'][r['e']][2] - nxt['visible_enemies'][r['e']][3] if r['e'] in nxt['visible_enemies'] else 0.
            event = ''
            if lost >= 1 and math.dist(z, s) <= reach(73, 74) + .4:
                event += 'Z HITS STALKER (-%.0f)' % lost
                if first is None:
                    first = t - t0
            if zlost >= 1 and w and math.dist(now['allies'][w][1], z) <= reach(73, 73) + .4:
                event += '  our zealot hits Z (-%.0f)' % zlost
            print('      %5d | %10.2f   %s %11.2f %10.2f   %-18s | %+6.2f %7.2f | %9.0f%% %7.0f%% | %s' % (
                t, math.dist(z, s), (w[1] if w else '-'), wz, ws,
                ('yes (%.2f)' % geo['on_line'][1]) if geo['on_line'] else ('no' if w else 'no zealot'), along, side,
                100 * (u[2] + u[3]) / FULL[74], 100 * (ze[2] + ze[3]) / FULL[73], event))
        print('      first swing of the enemy zealot on that stalker: ' + ('beat %d after the window opened' % first if first is not None else 'not within the printed window'))


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else 'AB'
    games = load()
    STEP = step_lengths(games)
    print('pair_probe on arm %s: dev1-3 (600 games) + sh1 first 600; outcomes: %s' % (
        ARM, dict(collections.Counter(g['outcome'] for g in games))))
    out = []
    if 'A' in which:
        report_a(games, STEP)
    if 'B' in which:
        scope, rows = report_b(games)
        typical(scope, rows)


if __name__ == '__main__':
    main()
