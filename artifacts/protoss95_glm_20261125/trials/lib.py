"""Read recorded games and summarise how each one was lost or won. Analysis only."""
import gzip
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = {73: 'Z', 74: 'S', 4: 'C'}
KIND = {'stalker': 74, 'zealot': 73, 'colossus': 4}
SIGHT = 9.  # an enemy that vanishes while an ally stands this close is counted as dead


def read(path):
    return json.loads(Path(path).read_text())


def manifest(split):
    return read(HERE / 'manifests' / f'{split}.json')


def roster(split, index):
    ep = manifest(split)['episodes'][index - 1]
    config = ep['episode_config']
    team = [KIND[n] for n in config['team_gen']['ally_team']]
    pts = config['ally_start_positions']['item']
    diameter = max((math.dist(a, b) for a in pts for b in pts), default=0.)
    enemy = [KIND[n] for n in config['team_gen']['enemy_team']]
    return dict(seed=ep['sc2_seed'], comp=''.join(sorted(NAME[k] for k in team)),
                mirror=sorted(team) == sorted(enemy), stalkers=team.count(74),
                zealots=team.count(73), colossus=team.count(4),
                diameter=round(diameter, 1), dispersed=diameter > 6.0)


def hp(unit):
    return unit[2] + unit[3]


def game(split, arm, index):
    home = HERE / 'games' / split / arm / f'{index:03d}'
    done = home / 'complete.json'
    if not done.is_file():
        return None
    folder = home / str(read(done)['attempt'])
    ep = read(folder / 'result.json')['episode']
    with gzip.open(folder / 'trace.jsonl.gz', 'rt') as f:
        rows = [json.loads(line) for line in f]
    return dict(split=split, arm=arm, index=index, outcome=ep['outcome'], steps=ep['steps'],
                info=ep['info'], rows=rows, roster=roster(split, index))


def removals(rows, outcome=None, dead_enemies=None):
    """Ordered removal events (side, step, unit, type, hp_last_seen).

    Ally removals are exact. An enemy is dated to the first beat AFTER its last
    appearance at which an ally stands within SIGHT of where it was last seen, so a
    target that flickers at the edge of vision is not a kill. Enemies that never
    reappear but were never approached are reconciled against the final kill count.
    """
    events, allies, last = [], {}, {}
    for row in rows:
        for unit, data in allies.items():
            if unit not in row['allies']:
                events.append(('A', row['step'], unit, data[0], data[2] + data[3]))
        for enemy, data in row['visible_enemies'].items():
            last[enemy] = (row['step'], data)
        allies = row['allies']
    seen, unseen = [], []
    for enemy, (step, data) in last.items():
        hit = next((r['step'] for r in rows if r['step'] > step and enemy not in r['visible_enemies']
                    and any(math.dist(a[1], data[1]) <= SIGHT for a in r['allies'].values())), None)
        if hit is not None:
            seen.append(('E', hit, enemy, data[0], data[2] + data[3]))
        else:
            unseen.append(('E', step + 1, enemy, data[0], data[2] + data[3]))
    wanted = 5 if outcome == 'win' else (dead_enemies if dead_enemies is not None else len(seen) + len(unseen))
    unseen.sort(key=lambda e: e[4])
    events += seen + unseen[:max(0, wanted - len(seen))]
    events.sort(key=lambda e: e[1])
    return events


def describe(g):
    rows, events = g['rows'], removals(g['rows'], g['outcome'], g['info']['dead_enemies'])
    last = rows[-1]
    ally_deaths = [e for e in events if e[0] == 'A']
    enemy_deaths = [e for e in events if e[0] == 'E']
    duel = next((r for r in rows if len(r['allies']) == 1 and len(r['visible_enemies']) == 1), None)
    out = dict(seq=''.join(e[0] for e in events), kills=len(enemy_deaths),
               kills_ok=len(enemy_deaths) == g['info']['dead_enemies'],
               first_contact=next((r['step'] for r in rows if r['visible_enemies']), None),
               first_ally_death=ally_deaths[0][1] if ally_deaths else None,
               first_enemy_death=enemy_deaths[0][1] if enemy_deaths else None,
               last_ally_death=ally_deaths[-1][1] if ally_deaths else None,
               alive=''.join(sorted(NAME[v[0]] for v in last['allies'].values())),
               alive_hp=round(sum(hp(v) for v in last['allies'].values()), 1),
               foes=''.join(sorted(NAME[v[0]] for v in last['visible_enemies'].values())),
               foe_hp=round(sum(hp(v) for v in last['visible_enemies'].values()), 1))
    if duel is not None:
        mine, theirs = next(iter(duel['allies'].values())), next(iter(duel['visible_enemies'].values()))
        out['duel'] = f"{NAME[mine[0]]}{hp(mine):.0f}v{NAME[theirs[0]]}{hp(theirs):.0f}@{duel['step']}"
    else:
        out['duel'] = '-'
    return out


def panel(split, arm):
    out = []
    for index in range(1, len(manifest(split)['episodes']) + 1):
        g = game(split, arm, index)
        if g is not None:
            g['d'] = describe(g)
            out.append(g)
    return out


def count(games):
    c = {}
    for g in games:
        c[g['outcome']] = c.get(g['outcome'], 0) + 1
    return dict(n=len(games), win=c.get('win', 0), loss=c.get('loss', 0), draw=c.get('draw', 0),
                timeout=c.get('timeout', 0))


def paired(base, cand, key=lambda g: (g['split'], g['index'])):
    b = {key(g): g for g in base}
    rows = [(b[key(g)], g) for g in cand if key(g) in b]
    won = lambda g: g['outcome'] == 'win'
    return dict(n=len(rows), base=sum(won(x) for x, _ in rows), cand=sum(won(y) for _, y in rows),
                rescued=sum(not won(x) and won(y) for x, y in rows),
                lost=sum(won(x) and not won(y) for x, y in rows))
