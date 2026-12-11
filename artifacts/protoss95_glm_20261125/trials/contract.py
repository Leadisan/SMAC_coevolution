"""Two-Stalker firing-position contract against random legal order changes, on same-prefix branches.

Trigger (public; combat phase; five allies alive): at least two ready Stalkers (cooldown <= 8) with no legal target
but a visible enemy inside native reach. A = the one with the most HP, B = the one with the least.
The contract lasts one beat and then hands back: A steps toward the nearest enemy (to obtain a legal, controlled
target next beat), B steps away from it. Controls: each half alone, two structured variants, and two random
legal orders for the same two units at the same beat.
"""
import collections
import json
import math
import random
import sys

import lib
import branches as B

RANGE = {73: .1, 74: 6., 4: 7.}
RADIUS = {73: .5, 74: .625, 4: 1.}
MAX = {73: 150., 74: 160., 4: 350.}
DEPS = ['../skills/scripted3.py', '../skills/scripted2.py', '../skills/scripted.py', '../skills/support11.py', '../skills/muster7.py',
        '../skills/muster6.py', '../skills/support.py', '../skills/muster3.py', '../skills/fm/policy_fm3.py', '../skills/fm/combat_glm2.cpp',
        '../skills/fm/combat_glm2.so', '../team_tactics/split_muster_v4.py', '../team_tactics/staged_v4.py', '../team_tactics/policy_param.py',
        '../team_tactics/muster2.py', '../team_tactics/staged.py', '../team_tactics/rotation.py', '../team_tactics/policy.py', '../skills/opening_config.py']
ARMS = ['base', 'both', 'A', 'B', 'in', 'out', 'r1', 'r2']


def in_band(r, a):
    u = r['allies'][a]
    legal = any(r['masks'][int(a[1:])][6 + k] for k in range(len(r['visible_enemies'])))
    near = any(RANGE[74] + RADIUS[74] + RADIUS[v[0]] - .1 >= math.dist(u[1], v[1]) for v in r['visible_enemies'].values())
    return u[4] is not None and u[4] <= 8 and not legal and near


def find(name, panels):
    import run as R
    from bridge.config import digest
    from bridge.scenarios import validate_manifest
    found = []
    for s in panels:
        for g in lib.panel(s, 's2_len64'):
            for r in g['rows']:
                if len(r['allies']) < 5:
                    break
                if B.phase(r) != 'combat' or not r['visible_enemies']:
                    continue
                band = [a for a, u in r['allies'].items() if u[0] == 74 and in_band(r, a)]
                if len(band) < 2:
                    continue
                band.sort(key=lambda a: (-(r['allies'][a][2] + r['allies'][a][3]) / MAX[74], a))
                a, b = band[0], band[-1]
                foes = list(r['visible_enemies'].values())
                found.append(dict(split=s, index=g['index'], outcome=g['outcome'], comp=g['roster']['comp'],
                                  dispersed=g['roster']['dispersed'], beat=r['step'], A=a, B=b,
                                  a_hp=round(B.hp(r['allies'][a])), b_hp=round(B.hp(r['allies'][b])),
                                  a_order=r['actions'][int(a[1:])], b_order=r['actions'][int(b[1:])],
                                  a_gap=round(min(math.dist(r['allies'][a][1], v[1]) - RANGE[74] - RADIUS[74] - RADIUS[v[0]] for v in foes), 2),
                                  nearest_type=lib.NAME[min(foes, key=lambda v: math.dist(r['allies'][a][1], v[1]))[0]],
                                  branches={}))
                break
    json.dump(found, open(lib.HERE / 'scripts' / ('%s_opps.json' % name), 'w'), ensure_ascii=False)
    eps = [lib.manifest(f['split'])['episodes'][f['index'] - 1] for f in found]
    body = dict(version=1, seed=0, env_args=lib.manifest('dev1')['env_args'], episodes=eps)
    manifest = dict(body, sha256=digest(body))
    validate_manifest(manifest)
    R.n.write(R.n.manifest(name), manifest)
    for k, f in enumerate(found, 1):
        rng = random.Random(1000 + k)
        beat = f['beat']
        for tag in ('r1', 'r2'):
            for unit in (f['A'], f['B']):
                row = lib.game(f['split'], 's2_len64', f['index'])['rows'][beat - 1]
                options = [1] + [int(j) for j in range(2, 6) if row['masks'][int(unit[1:])][j]]
                f['branches'].setdefault(tag, {})[unit] = rng.choice(options)
    for arm in ARMS[1:]:
        table = {}
        for k, f in enumerate(found, 1):
            a, b = f['A'], f['B']
            cmd = {'both': {a: 'toward', b: 'away'}, 'A': {a: 'toward'}, 'B': {b: 'away'},
                   'in': {a: 'toward', b: 'toward'}, 'out': {a: 'away', b: 'away'},
                   'r1': f['branches']['r1'], 'r2': f['branches']['r2']}[arm]
            table['%s/%03d' % (name, k)] = dict(beat=f['beat'], cmd=cmd)
        json.dump(table, open(lib.HERE / 'scripts' / ('%s_%s.json' % (name, arm)), 'w'))
        R.register('sc_%s_%s' % (name, arm), '../skills/scripted3.py', '%s_%s' % (name, arm), ['scripts/%s_%s.json' % (name, arm)] + DEPS)
    won = collections.Counter(f['outcome'] == 'win' for f in found)
    print('%s: %d games with a trigger (baseline wins %d, non-wins %d) | A and B both told to stop in the baseline: %d | nearest enemy to A: %s' % (
        name, len(found), won[True], won[False], sum(f['a_order'] == 1 and f['b_order'] == 1 for f in found),
        dict(collections.Counter(f['nearest_type'] for f in found))))


def table(name):
    found = json.load(open(lib.HERE / 'scripts' / ('%s_opps.json' % name)))
    won = lambda g: g['outcome'] == 'win'

    def fired(rows, unit, lo, hi):
        return any(unit in rows[i]['allies'] and unit in rows[i + 1]['allies'] and rows[i + 1]['allies'][unit][4] > max(0., rows[i]['allies'][unit][4] - 8) + .3
                   for i in range(lo, min(hi, len(rows) - 1)))
    print('%s: one-beat branches at the trigger beat, then the baseline. n=%d' % (name, len(found)))
    print('%-6s %5s %5s %5s %5s  %-24s %-16s %s' % ('arm', 'wins', 'resc', 'lost', 'diff', 'A legal target & fired in 2', 'B HP lost 2b', 'A+B fired by beat+2 | prefix ok'))
    base = {}
    for k, f in enumerate(found, 1):
        base[k] = lib.game(f['split'], 's2_len64', f['index'])
    for arm in ARMS:
        rows = []
        for k, f in enumerate(found, 1):
            o = base[k]
            g = o if arm == 'base' else lib.game(name, 'sc_%s_%s' % (name, arm), k)
            if g is None:
                continue
            r, t = g['rows'], f['beat']
            ok = all(x['actions'] == y['actions'] and x['allies'] == y['allies'] for x, y in zip(o['rows'][:t - 1], r[:t - 1]))
            hp = lambda row, u: B.hp(row['allies'][u]) if u in row['allies'] else 0.
            a_legal = any(r[i]['masks'][int(f['A'][1:])][6 + j] for i in range(t, min(t + 2, len(r))) for j in range(len(r[i]['visible_enemies'])))
            rows.append(dict(win=won(g), ow=won(o), ok=ok, a_fire=a_legal and fired(r, f['A'], t, t + 2),
                             b_lost=max(0., hp(r[t - 1], f['B']) - hp(r[min(t + 1, len(r) - 1)], f['B'])),
                             both=fired(r, f['A'], t, t + 2) and fired(r, f['B'], t, t + 2)))
        resc = sum(x['win'] and not x['ow'] for x in rows)
        lost = sum(not x['win'] and x['ow'] for x in rows)
        print('%-6s %5d %5d %5d %+5d  %24.2f %16.1f %.2f | %d/%d' % (arm, sum(x['win'] for x in rows), resc, lost, resc - lost,
                                                                 sum(x['a_fire'] for x in rows) / len(rows), sum(x['b_lost'] for x in rows) / len(rows),
                                                                 sum(x['both'] for x in rows) / len(rows), sum(x['ok'] for x in rows), len(rows)))


if __name__ == '__main__':
    if sys.argv[1] == 'find':
        find(sys.argv[2], sys.argv[3].split(','))
    elif sys.argv[1] == 'run':
        import subprocess
        name = sys.argv[2]
        with open(lib.HERE / ('run_%s.log' % name), 'w') as log:
            subprocess.run(['./branchall.sh', name, ','.join('sc_%s_%s' % (name, a) for a in ARMS[1:]), sys.argv[3], '1',
                            str(len(json.load(open(lib.HERE / 'scripts' / ('%s_opps.json' % name)))))], stdout=log, stderr=subprocess.STDOUT)
        print(open(lib.HERE / ('run_%s.log' % name)).read().strip().splitlines()[-1])
    else:
        table(sys.argv[2])
