"""Generic same-prefix branch experiments on the frozen baseline (arm hold_combat).

find <kind> <name> <panels>   opportunities (first per game) with public features and branch commands
gen  <name>                   compact panel + one script per branch
run  <name> <workers>         register and play every branch through branchrun.py
table <name>                  paired outcomes and local effects
Kinds: mhold (stop during the muster at the first beat the two hold policies differ), switch (retarget one shooter).
"""
import collections
import json
import math
import subprocess
import sys

import lib

HERE = lib.HERE
RANGE = {73: .1, 74: 6., 4: 7.}
RADIUS = {73: .5, 74: .625, 4: 1.}
DEPS = ['../skills/scripted2.py', '../skills/scripted.py', '../skills/support.py', '../skills/muster3.py', '../team_tactics/split_muster_v2.py',
        '../team_tactics/staged_v2.py', '../team_tactics/muster2.py', '../team_tactics/staged.py', '../team_tactics/rotation.py',
        '../team_tactics/policy.py', '../skills/opening_config.py']


def reach(u, v):
    return RANGE[u[0]] + RADIUS[u[0]] + RADIUS[v[0]]


def hp(x):
    return x[2] + x[3]


def phase(r):
    return (r.get('tactic') or {}).get('phase')


def fired(rows, unit, lo, hi):
    return any(i < len(rows) - 1 and unit in rows[i]['allies'] and unit in rows[i + 1]['allies'] and
               rows[i + 1]['allies'][unit][4] > max(0., rows[i]['allies'][unit][4] - 8) + .3 for i in range(lo, hi))


def hold_chances(r):
    """Ranged units ready to fire now, with no legal target but an enemy inside native reach, currently ordered to move."""
    out = []
    for a, u in r['allies'].items():
        if u[0] == 73 or u[4] is None or u[4] > 4 or r['actions'][int(a[1:])] < 2 or r['actions'][int(a[1:])] > 5:
            continue
        rel = [(v, reach(u, v) - math.dist(u[1], v[1])) for v in r['visible_enemies'].values()]
        if any(gap >= .1 for _, gap in rel) and not any(r['masks'][int(a[1:])][6 + k] for k in range(len(r['visible_enemies']))):
            out.append(a)
    return out


def team_hp(r, side):
    return sum(hp(u) for u in r[side].values())


def find_mhold(name, panels):
    found = []
    for s in panels:
        for g in lib.panel(s, 'hold_combat'):
            if not g['roster']['dispersed']:
                continue
            rows = g['rows']
            for i, r in enumerate(rows):
                if phase(r) == 'muster':
                    for a in hold_chances(r):
                        later = None
                        if i + 1 < len(rows) and a in rows[i + 1]['allies'] and a in hold_chances(rows[i + 1]):
                            later = i + 2
                        foes = sorted(((reach(r['allies'][a], v) - math.dist(r['allies'][a][1], v[1]), e) for e, v in r['visible_enemies'].items()))
                        mates = [b for b in r['allies'] if b != a]
                        found.append(dict(split=s, index=g['index'], outcome=g['outcome'], comp=g['roster']['comp'], beat=r['step'], unit=a,
                                          cd=r['allies'][a][4], gap=round(foes[0][0], 2) if foes else None,
                                          nearest_mate=round(min(math.dist(r['allies'][a][1], r['allies'][b][1]) for b in mates), 2),
                                          mates_firing_next=sum(fired(rows, b, i, i + 2) for b in mates),
                                          branches={'stop_now': dict(beat=r['step'], cmd={a: 1}),
                                                    'stop_next': dict(beat=later, cmd={a: 1}) if later else None}))
                        break
                    if found and found[-1]['split'] == s and found[-1]['index'] == g['index']:
                        break
    return found


def find_switch(name, panels, per_game=3, wins=132):
    """Up to per_game beats per game where a ranged shooter has a legal alternative target.

    T1 = the legal alternative with the lowest effective health. Y = another ranged ally that can legally hit T1.
    All non-winning games of the panels are used plus a fixed random sample of wins.
    """
    import random
    games = []
    for s in panels:
        games += lib.panel(s, 'hold_combat')
    losses = [g for g in games if g['outcome'] != 'win']
    random.seed(7)
    won = sorted([g for g in games if g['outcome'] == 'win'], key=lambda g: (g['split'], g['index']))
    games = losses + random.sample(won, min(wins, len(won)))
    found = []
    for g in games:
        rows = g['rows']
        last = -9
        taken = 0
        for i, r in enumerate(rows):
            if taken >= per_game or i < 2 or r['step'] - last < 3 or phase(r) != 'combat' or not r['visible_enemies']:
                continue
            live, foes = r['allies'], r['visible_enemies']
            for x, u in live.items():
                order = r['actions'][int(x[1:])]
                if u[0] == 73 or order < 6:
                    continue
                t0 = 'e' + str(order - 6)
                if t0 not in foes:
                    continue
                legal = [e for e in foes if r['masks'][int(x[1:])][6 + int(e[1:])]]
                if len(legal) < 2:
                    continue
                dmg = lambda v: (30 if v[0] == 73 else 20) if u[0] == 4 else (13 if v[0] == 73 else 18)
                t1 = min((e for e in legal if e != t0), key=lambda e: (hp(foes[e]), math.dist(u[1], foes[e][1])))
                mates = [y for y, w in live.items() if y != x and w[0] != 73 and r['masks'][int(y[1:])][6 + int(t1[1:])]
                         and r['actions'][int(y[1:])] != 6 + int(t1[1:])]
                y = min(mates, key=lambda y: (live[y][4] > 4, hp(foes[t1]))) if mates else None
                hit = 6 + int(t1[1:])
                hp_a, hp_b = team_hp(r, 'allies'), team_hp(r, 'visible_enemies')
                found.append(dict(split=g['split'], index=g['index'], outcome=g['outcome'], comp=g['roster']['comp'],
                                  dispersed=g['roster']['dispersed'], beat=r['step'], unit=x, t0=t0, t1=t1, y=y,
                                  hp0=hp(foes[t0]), hp1=hp(foes[t1]), dmg=dmg(foes[t1]), type1=lib.NAME[foes[t1][0]],
                                  lethal=hp(foes[t1]) <= dmg(foes[t1]), n_legal=len(legal), x_cd=u[4], y_ready=(live[y][4] <= 4) if y else None,
                                  y_order=(r['actions'][int(y[1:])] if y else None),
                                  allies=len(live), foes=len(foes), hp_allies_4=team_hp(rows[min(i + 4, len(rows) - 1)], 'allies'),
                                  hp_foes_4=team_hp(rows[min(i + 4, len(rows) - 1)], 'visible_enemies'),
                                  hp_allies_0=hp_a, hp_foes_0=hp_b,
                                  branches={'X_T1': dict(beat=r['step'], cmd={x: hit}),
                                            'X_T1_Y': dict(beat=r['step'], cmd={x: hit, y: hit}) if y else None}))
                last = r['step']
                taken += 1
                break
    return found


def find_end(name, panels, allies_alive=2):
    """Two allies left, visible foes at most two, the weaker ally low enough that one more round may silence it."""
    found = []
    for s in panels:
        for g in lib.panel(s, 'hold_combat'):
            rows = g['rows']
            for i, r in enumerate(rows):
                live, foes = r['allies'], r['visible_enemies']
                if len(live) != allies_alive or not foes or len(foes) > allies_alive or phase(r) != 'combat':
                    continue
                frac = {a: hp(u) / {73: 150., 74: 160., 4: 350.}[u[0]] for a, u in live.items()}
                x = min(live, key=lambda a: (frac[a], a))
                y = next(a for a in live if a != x)
                u, w = live[x], live[y]
                struck = [e for e, v in foes.items() if reach(v, u) >= math.dist(v[1], u[1])]
                if frac[x] > .3 or not struck:
                    continue
                moves = [(min(reach(u, v) - math.dist(m['destination'], v[1]) for v in foes.values()), int(j))
                         for j, m in r['movement_candidates'].items()] if False else None
                order_x, order_y = r['actions'][int(x[1:])], r['actions'][int(y[1:])]
                legal_y = [e for e in foes if r['masks'][int(y[1:])][6 + int(e[1:])]]
                legal_x = [e for e in foes if r['masks'][int(x[1:])][6 + int(e[1:])]]
                near = min(struck, key=lambda e: math.dist(foes[e][1], u[1]))
                cover = 6 + int(near[1:]) if r['masks'][int(y[1:])][6 + int(near[1:])] else None
                same = order_x if order_x >= 6 and r['masks'][int(y[1:])][6 + order_x - 6] else None
                found.append(dict(split=s, index=g['index'], outcome=g['outcome'], comp=g['roster']['comp'], beat=r['step'], unit=x,
                                  x_hp=hp(u), y_hp=hp(w), x_type=lib.NAME[u[0]], y_type=lib.NAME[w[0]], foes=len(foes),
                                  foe_types=''.join(sorted(lib.NAME[v[0]] for v in foes.values())),
                                  x_order=order_x, y_order=order_y, struck=len(struck),
                                  branches={'X_away': dict(beat=r['step'], cmd={x: 'away'}),
                                            'X_away_Y_cover': dict(beat=r['step'], cmd={x: 'away', y: cover}) if cover else None,
                                            'Y_join_X': dict(beat=r['step'], cmd={y: same}) if same and same != order_y else None}))
                break
    return found


FIND = dict(mhold=find_mhold, switch=find_switch, end=find_end)


def gen(found, name):
    import run
    from bridge.config import digest
    from bridge.scenarios import validate_manifest
    n = run.n
    eps = [lib.manifest(f['split'])['episodes'][f['index'] - 1] for f in found]
    body = dict(version=1, seed=0, env_args=lib.manifest('dev1')['env_args'], episodes=eps)
    manifest = dict(body, sha256=digest(body))
    validate_manifest(manifest)
    n.write(n.manifest(name), manifest)
    names = []
    for branch in found[0]['branches']:
        table = {'%s/%03d' % (name, k): f['branches'][branch] for k, f in enumerate(found, 1) if f['branches'][branch]}
        if not table or all(f['branches'][branch] is None for f in found):
            continue
        (HERE / 'scripts' / ('%s_%s.json' % (name, branch))).write_text(json.dumps(table, separators=(',', ':')))
        names.append(branch)
    return names


def run(found, name, workers):
    import run as R
    names = gen(found, name)
    arms = []
    for branch in names:
        arm = 'sc_%s_%s' % (name, branch)
        R.register(arm, '../skills/scripted2.py', '%s_%s' % (name, branch), ['scripts/%s_%s.json' % (name, branch)] + DEPS)
        arms.append(arm)
    subprocess.run(['./branchall.sh', name, ','.join(arms), str(workers), '1', str(len(found))], stdout=open(HERE / ('run_%s.log' % name), 'w'), stderr=subprocess.STDOUT)
    return names


def table(found, name, branches):
    res = collections.defaultdict(list)
    for k, f in enumerate(found, 1):
        orig = lib.game(f['split'], 'hold_combat', f['index'])
        t = f['beat']
        for branch in branches:
            g = orig if branch == 'orig' else lib.game(name, 'sc_%s_%s' % (name, branch), k)
            if g is None:
                continue
            rows = g['rows']
            beat = f['branches'][branch]['beat'] if f['branches'][branch] else t
            ok = all(x['actions'] == y['actions'] and x['allies'] == y['allies'] for x, y in zip(orig['rows'][:beat - 1], rows[:beat - 1]))
            unit = f['unit']
            res[branch].append(dict(win=g['outcome'] == 'win', orig_win=f['outcome'] == 'win', prefix=ok,
                                    unit_fired=fired(rows, unit, beat - 1, beat),
                                    allies_firing_2=sum(fired(rows, u, beat - 1, beat + 1) for u in rows[beat - 1]['allies']),
                                    hp_lost_2=team_hp(rows[beat - 1], 'allies') - team_hp(rows[min(beat + 1, len(rows) - 1)], 'allies')))
    print('%s: paired table against the original game (n=%d)' % (name, len(found)))
    print('%-10s %4s %5s %5s %5s  %-10s %-12s %-10s %s' % ('branch', 'wins', 'resc', 'lost', 'diff', 'unit fired', 'allies firing', 'HP lost 2b', 'prefix ok'))
    for branch in branches:
        Rr = res[branch]
        if not Rr:
            continue
        resc = sum(r['win'] and not r['orig_win'] for r in Rr)
        lost = sum(not r['win'] and r['orig_win'] for r in Rr)
        print('%-10s %4d %5d %5d %+5d  %10.2f %12.2f %10.1f %d/%d' % (
            branch, sum(r['win'] for r in Rr), resc, lost, resc - lost, sum(r['unit_fired'] for r in Rr) / len(Rr),
            sum(r['allies_firing_2'] for r in Rr) / len(Rr), sum(r['hp_lost_2'] for r in Rr) / len(Rr),
            sum(r['prefix'] for r in Rr), len(Rr)))
    return res


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'find':
        kind, name = sys.argv[2], sys.argv[3]
        path = HERE / 'scripts' / ('%s_opps.json' % name)
        found = FIND[kind](name, sys.argv[4].split(','))
        path.write_text(json.dumps(found, ensure_ascii=False))
        won = collections.Counter(f['outcome'] == 'win' for f in found)
        print('%s/%s: %d games; original wins %d, non-wins %d | with a later chance: %d' % (
            kind, name, len(found), won[True], won[False], sum(bool(f['branches'].get('stop_next')) for f in found)))
    else:
        name = sys.argv[2]
        path = HERE / 'scripts' / ('%s_opps.json' % name)
        found = json.loads(path.read_text())
        if cmd == 'run':
            branches = run(found, name, int(sys.argv[3]))
        else:
            branches = sys.argv[3].split(',')
        table(found, name, branches)
