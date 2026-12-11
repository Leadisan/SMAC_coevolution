"""Team HP exchanged over time, grouped by spawn type and outcome. Analysis only."""
import statistics as st
import sys
import lib

MAX = {73: 150, 74: 160, 4: 350}


def trace(g):
    """(removal events, per-beat (step, damage taken, damage dealt or None))."""
    rows = g['rows']
    ev = lib.removals(rows, g['outcome'], g['info']['dead_enemies'])
    m = lib.manifest(g['split'])
    team = m['episodes'][g['index'] - 1]['episode_config']['team_gen']['enemy_team']
    start_e = sum(MAX[lib.KIND[n]] for n in team)
    start_a = sum(MAX[v[0]] for v in rows[0]['allies'].values())
    out = []
    for r in rows:
        dead_e = sum(1 for e in ev if e[0] == 'E' and e[1] <= r['step'])
        visible_all = len(r['visible_enemies']) == 5 - dead_e
        dealt = None if not visible_all else start_e - sum(lib.hp(v) for v in r['visible_enemies'].values())
        out.append((r['step'], start_a - sum(lib.hp(v) for v in r['allies'].values()), dealt))
    return ev, out


def label(g):
    return ('dispersed' if g['roster']['dispersed'] else 'clustered') + (' wins' if g['outcome'] == 'win' else ' non-wins')


def main(arm='forward_model', splits=('dev1', 'dev2', 'dev3')):
    games = []
    for s in splits:
        games += lib.panel(s, arm)
    for g in games:
        g['ev'], g['hp'] = trace(g)
    groups = {}
    for g in games:
        groups.setdefault(label(g), []).append(g)
    print('%-20s %5s  %-14s %-10s %-14s %-14s' % ('group', 'n', 'first removal', 'median beat', 'HP taken@beat', 'HP dealt@beat'))
    for name in ('dispersed wins', 'dispersed non-wins', 'clustered wins', 'clustered non-wins'):
        S = groups.get(name, [])
        if not S:
            continue
        first = [(g, g['ev'][0]) for g in S if g['ev']]
        ours = sum(e[0] == 'A' for _, e in first)
        taken, dealt = [], []
        for g, e in first:
            beat = e[1]
            row = next((x for x in g['hp'] if x[0] == beat - 1), None)
            if row is None:
                continue
            taken.append(row[1])
            if row[2] is not None:
                dealt.append(row[2])
        print('%-20s %5d  ours %3d enemy %3d  %7.0f    %7.0f (n=%d)  %7.0f (n=%d)' % (
            name, len(S), ours, len(first) - ours, st.median(e[1] for _, e in first),
            st.mean(taken), len(taken), st.mean(dealt) if dealt else float('nan'), len(dealt)))
    print()
    print('median HP lead at fixed beats (dealt minus taken; negative = behind), share of games behind')
    for name in ('dispersed wins', 'dispersed non-wins', 'clustered wins', 'clustered non-wins'):
        S = groups.get(name, [])
        if not S:
            continue
        cells = []
        for beat in (4, 8, 12, 16, 24, 32):
            vals = [x[2] - x[1] for g in S for x in g['hp'] if x[0] == beat and x[2] is not None]
            if vals:
                cells.append('b%2d %5.0f (%2d%%)' % (beat, st.median(vals), 100 * sum(v < 0 for v in vals) / len(vals)))
        print('%-20s %s' % (name, ' | '.join(cells)))


if __name__ == '__main__':
    main(*sys.argv[1:])
