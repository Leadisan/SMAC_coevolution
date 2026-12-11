"""Pressed-reloader opportunities and same-prefix branches for the two-Stalker tactic.

find   : first opportunity per game under the public condition, on hold_combat traces
gen    : compact panel + one script per branch
table  : paired outcomes and local effects of every branch against the original game
"""
import collections
import json
import math
import sys

import lib

HERE = lib.HERE
DIRS = {2: (0, 1), 3: (0, -1), 4: (1, 0), 5: (-1, 0)}
RANGE = {73: .1, 74: 6., 4: 7.}
RADIUS = {73: .5, 74: .625, 4: 1.}
COMPS = ('SSSSZ', 'SSSZZ')


def reach(u, v):
    return RANGE[u[0]] + RADIUS[u[0]] + RADIUS[v[0]]


def combat(r):
    t = (r.get('tactic') or {}).get('phase')
    return t == 'combat'


def opportunities(g, first_only=True):
    """(beat, A, e, B): Stalker A on reload with an enemy Zealot within 2.5, ready Stalker B can legally hit it."""
    out = []
    for r in g['rows']:
        allies, foes = r['allies'], r['visible_enemies']
        if len(allies) < 5 or not foes or not combat(r):
            if len(allies) < 5:
                break
            continue
        stalkers = [a for a, u in allies.items() if u[0] == 74]
        best = None
        for a in stalkers:
            u = allies[a]
            if u[4] is None or u[4] < 8 or not any(r['masks'][int(a[1:])][m] for m in DIRS):
                continue
            for e, v in foes.items():
                if v[0] != 73 or math.dist(u[1], v[1]) > 2.5:
                    continue
                for b in stalkers:
                    w = allies[b]
                    if b == a or w[4] is None or w[4] > 4 or math.dist(w[1], v[1]) > 6.0 or not r['masks'][int(b[1:])][6 + int(e[1:])]:
                        continue
                    key = (math.dist(u[1], v[1]), math.dist(w[1], v[1]), a, e, b)
                    if best is None or key < best:
                        best = key
        if best and first_only:
            return [(r['step'], best[2], best[3], best[4])]
        if best:
            out.append((r['step'], best[2], best[3], best[4]))
    return out


def moves_for(r, a, e):
    """Legal moves for Stalker a at this beat: away = most distance from the Zealot; lateral = across the line to it."""
    u, v = r['allies'][a], r['visible_enemies'][e]
    here, threat = u[1], v[1]
    order = r['actions'][int(a[1:])]
    target = r['visible_enemies'].get('e' + str(order - 6)) if order >= 6 else None
    legal = [m for m in DIRS if r['masks'][int(a[1:])][m]]
    if not legal:
        return None, None
    dest = {m: [here[0] + 2 * DIRS[m][0], here[1] + 2 * DIRS[m][1]] for m in legal}
    away = max(legal, key=lambda m: (math.dist(dest[m], threat), -abs(DIRS[m][0] * (threat[0] - here[0]) + DIRS[m][1] * (threat[1] - here[1]))))
    dx, dy = threat[0] - here[0], threat[1] - here[1]
    length = max(.01, math.hypot(dx, dy))
    across = {m: abs(DIRS[m][0] * dy - DIRS[m][1] * dx) / length for m in legal}
    clear = {m: all(math.dist(dest[m], w[1]) >= RADIUS[74] + RADIUS[w[0]] + .1 for k, w in r['allies'].items() if k != a) for m in legal}
    ok = [m for m in legal if clear[m] and math.dist(dest[m], threat) >= math.dist(here, threat) - .2
          and (target is None or math.dist(dest[m], target[1]) <= reach(u, target) - .1)]
    lateral = max(ok, key=lambda m: across[m]) if ok else None
    return away, lateral


def find(splits, comps=COMPS, name='pA'):
    games = []
    for s in splits:
        for g in lib.panel(s, 'hold_combat'):
            if g['roster']['dispersed'] and g['roster']['comp'] in comps:
                games.append(g)
    found = []
    for g in games:
        for beat, a, e, b in opportunities(g)[:1]:
            r = g['rows'][beat - 1]
            away, lateral = moves_for(r, a, e)
            found.append(dict(split=g['split'], index=g['index'], seed=g['roster']['seed'], comp=g['roster']['comp'],
                              outcome=g['outcome'], beat=beat, A=a, e=e, B=b, away=away, lateral=lateral,
                              A_order=r['actions'][int(a[1:])], B_order=r['actions'][int(b[1:])],
                              hit=6 + int(e[1:])))
    lib_json = json.dumps(found, ensure_ascii=False, indent=1)
    (HERE / 'scripts' / (name + '_opps.json')).write_text(lib_json)
    won = collections.Counter(f['outcome'] == 'win' for f in found)
    print('%s: %d games of %d with a first opportunity; original wins %d, non-wins %d' % (
        name, len(found), len(games), won[True], won[False]))
    print('   by roster:', dict(collections.Counter((f['comp'], f['outcome'] == 'win') for f in found)))
    print('   lateral move available:', sum(f['lateral'] is not None for f in found), '| B already on that Zealot:', sum(f['B_order'] == f['hit'] for f in found))
    return found


def gen(found, name='pA'):
    sys.dont_write_bytecode = True
    import run
    from bridge.scenarios import validate_manifest
    n = run.n
    eps = [lib.manifest(f['split'])['episodes'][f['index'] - 1] for f in found]
    body = dict(version=1, seed=0, env_args=lib.manifest('dev1')['env_args'], episodes=eps)
    manifest = dict(body, sha256=n.digest(body) if hasattr(n, 'digest') else __import__('bridge.config', fromlist=['digest']).digest(body))
    validate_manifest(manifest)
    n.write(n.manifest(name), manifest)
    branches = collections.defaultdict(dict)
    for k, f in enumerate(found, 1):
        key = '%s/%03d' % (name, k)
        cmd = {'Aaway': {f['A']: f['away']}, 'Alat': {f['A']: f['lateral']}, 'Bhit': {f['B']: f['hit']},
               'Aaway_B': {f['A']: f['away'], f['B']: f['hit']}, 'Alat_B': {f['A']: f['lateral'], f['B']: f['hit']}}
        for branch, orders in cmd.items():
            if any(v is None for v in orders.values()):
                continue
            branches[branch][key] = dict(beat=f['beat'], cmd=orders)
    for branch, table in branches.items():
        (HERE / 'scripts' / ('%s_%s.json' % (name, branch))).write_text(json.dumps(table, separators=(',', ':')))
    print('panel', name, 'with', len(eps), 'games; branches:', {b: len(t) for b, t in branches.items()})


def ally_hp(r, unit):
    """HP+shield of a living ally; None once it is gone."""
    return lib.hp(r['allies'][unit]) if unit in r['allies'] else None


def foe_hp(r, enemy):
    """HP+shield of a visible enemy; None when it is out of sight (death is not inferred from this)."""
    return lib.hp(r['visible_enemies'][enemy]) if enemy in r['visible_enemies'] else None


def table(found, name='pA', branches=('orig', 'Aaway', 'Alat', 'Bhit', 'Aaway_B', 'Alat_B')):
    """Paired outcomes. Enemy labels are only read on beats where the enemy is visible on both sides of the window."""
    def fired(rows, unit, lo, hi):
        return any(unit in rows[i]['allies'] and unit in rows[i + 1]['allies'] and rows[i + 1]['allies'][unit][4] > max(0., rows[i]['allies'][unit][4] - 8) + .3
                   for i in range(lo, min(hi, len(rows) - 1)))
    res = collections.defaultdict(list)
    for k, f in enumerate(found, 1):
        key = '%s/%03d' % (name, k)
        orig = lib.game(f['split'], 'hold_combat', f['index'])
        t = f['beat']
        for branch in branches:
            g = orig if branch == 'orig' else lib.game(name, 'sc_%s_%s' % (name, branch), k)
            if g is None:
                continue
            rows = g['rows']
            prefix = all(x['actions'] == y['actions'] and x['allies'] == y['allies'] for x, y in zip(orig['rows'][:t - 1], rows[:t - 1]))
            a, b, e = f['A'], f['B'], f['e']
            before, after, later = rows[t - 1], rows[t], rows[min(t + 1, len(rows) - 1)]
            seen = foe_hp(before, e) is not None and foe_hp(after, e) is not None
            later_seen = foe_hp(later, e)
            res[branch].append(dict(win=g['outcome'] == 'win', orig_win=f['outcome'] == 'win', prefix=prefix,
                                    a_lost=max(0., ally_hp(before, a) - ally_hp(after, a)) if ally_hp(after, a) is not None else ally_hp(before, a),
                                    e_net=(foe_hp(before, e) - foe_hp(after, e)) if seen else None,
                                    e_later=('gone' if later_seen is None else 'alive'),
                                    a_fires=fired(rows, a, t, t + 3), b_fires=fired(rows, b, t - 1, t + 1),
                                    a_alive_t3=a in rows[min(t + 2, len(rows) - 1)]['allies'], changed=f['B_order'] != f['hit'] or branch in ('Aaway', 'Alat', 'Aaway_B', 'Alat_B')))
    print('%s: paired table against the original game (n=%d)' % (name, len(found)))
    print('%-9s %4s %5s %5s %5s  %-22s %-34s %s' % ('branch', 'wins', 'resc', 'lost', 'diff', 'A HP lost next beat', 'target HP down / windows seen (mean net)', 'A fires | prefix ok'))
    for branch in branches:
        R = res[branch]
        if not R:
            continue
        resc = sum(r['win'] and not r['orig_win'] for r in R)
        lost = sum(not r['win'] and r['orig_win'] for r in R)
        nets = [r['e_net'] for r in R if r['e_net'] is not None]
        print('%-9s %4d %5d %5d %+5d  %22.1f %6d / %-3d  (%+.1f)%13s %s | %d/%d' % (
            branch, sum(r['win'] for r in R), resc, lost, resc - lost,
            sum(r['a_lost'] for r in R) / len(R), sum(x > 0 for x in nets), len(nets), sum(nets) / max(1, len(nets)), '',
            '%.2f' % (sum(r['a_fires'] for r in R) / len(R)), sum(r['prefix'] for r in R), len(R)))
    return res


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'find':
        find(sys.argv[2].split(','), name=sys.argv[3] if len(sys.argv) > 3 else 'pA')
    elif cmd == 'gen':
        gen(json.loads((HERE / 'scripts' / (sys.argv[2] + '_opps.json')).read_text()), sys.argv[2])
    elif cmd == 'table':
        table(json.loads((HERE / 'scripts' / (sys.argv[2] + '_opps.json')).read_text()), sys.argv[2])
