"""Did ready ranged units actually fire? Shots are inferred from the public cooldown reset. Analysis only."""
import math
import statistics as st
import sys
import collections
import lib

RANGE = {73: .1, 74: 6., 4: 7.}
RADIUS = {73: .5, 74: .625, 4: 1.}


def reach(a, b):
    return RANGE[a[0]] + RADIUS[a[0]] + RADIUS[b[0]]


def unit_fire(rows):
    """Per ranged ally: beats ready with a foe in reach, beats in which it fired."""
    out = collections.defaultdict(lambda: [0, 0, 0, 0])  # type -> [ready-in-reach, fired, ordered to move, missed while ordered to move]
    for now, nxt in zip(rows, rows[1:]):
        for a, u in now['allies'].items():
            if u[0] == 73 or a not in nxt['allies']:
                continue
            ready = u[4] is not None and u[4] <= 8
            near = any(reach(u, v) >= math.dist(u[1], v[1]) for v in now['visible_enemies'].values())
            if not (ready and near):
                continue
            cd_next = nxt['allies'][a][4]
            fired = cd_next > max(0., u[4] - 8) + .3
            act = now['actions'][int(a[1:])]
            out[u[0]][0] += 1
            out[u[0]][1] += fired
            out[u[0]][2] += (act < 6)
            out[u[0]][3] if len(out[u[0]]) > 3 else out[u[0]].append(0)
            if not fired:
                out[u[0]][3] += (act < 6)
    return out


def main(arm='forward_model', splits=('dev1', 'dev2', 'dev3')):
    games = []
    for s in splits:
        games += lib.panel(s, arm)
    groups = collections.defaultdict(list)
    for g in games:
        groups[lib.label(g) if hasattr(lib, 'label') else ('dispersed' if g['roster']['dispersed'] else 'clustered') + (' wins' if g['outcome'] == 'win' else ' non-wins')].append(unit_fire(g['rows']))
    print('%-20s %4s %-34s %-34s' % ('group', 'n', 'Stalker: ready beats, fired, ordered to move', 'Colossus: ready beats, fired, ordered to move'))
    for name in ('dispersed wins', 'dispersed non-wins', 'clustered wins', 'clustered non-wins'):
        S = groups.get(name, [])
        if not S:
            continue
        cells = []
        for kind, title in ((74, 'S'), (4, 'C')):
            r = sum(f[kind][0] for f in S); fi = sum(f[kind][1] for f in S); mv = sum(f[kind][2] for f in S); mm = sum(f[kind][3] for f in S)
            cells.append('ready %5d fired %3.0f%% | move-ordered %2.0f%% | missed %3.0f%% (of which move-ordered %2.0f%%)' % (r, 100 * fi / max(r, 1), 100 * mv / max(r, 1), 100 * (r - fi) / max(r, 1), 100 * mm / max(1, r - fi)))
        print('%-20s %4d %s | %s' % (name, len(S), cells[0], cells[1]))


if __name__ == '__main__':
    main(*sys.argv[1:])
