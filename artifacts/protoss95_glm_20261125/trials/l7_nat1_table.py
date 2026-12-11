"""nat1, games 1..1000: same-opening pairing of evaluated arms with frozen G's records, with the opening breakdown.

  l7_nat1_table.py ROOT [ROOT ...]

Each ROOT was played by trials/l7_slices.py (episode folders g<position>_m00). Game number = manifest position + 1,
which is also the folder name of frozen G's record under trials/games/nat1/k_kiteafter and the key used by
trials/fast.py. The seed of every game is checked against the manifest and against G's record before anything is
counted. Opening shape comes from the public spawn coordinates of the manifest (dispersed when the farthest two
allies are more than 6 apart) and from the public roster (with or without a Colossus).
"""
import json
import math
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STUDY / 'trials'))
import fast                                          # noqa: E402

COUNT = 1000
CELLS = [('集中·无巨像', False, False), ('集中·有巨像', False, True), ('分散·无巨像', True, False), ('分散·有巨像', True, True)]



def wilson(w, n, z=1.959963984540054):
    if n == 0:
        return (0.0, 1.0)
    p, denom = w / n, 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (center - half, center + half)


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def load(root):
    games = {}
    for path in sorted(Path(root).glob('w*/g[0-9][0-9][0-9][0-9]_m[0-9][0-9]/result.json')):
        position = int(path.parent.name[1:5])
        if position < COUNT:
            games[position + 1] = json.loads(path.read_text())['episode']
    return games


def main():
    manifest = json.loads((STUDY / 'trials/manifests/nat1.json').read_text())
    g_outcomes = fast.outcomes('nat1', 'k_kiteafter')
    seeds = {i + 1: ep['sc2_seed'] for i, ep in enumerate(manifest['episodes'][:COUNT])}
    shape = {}
    for i, ep in enumerate(manifest['episodes'][:COUNT]):
        cfg = ep['episode_config']
        pts = cfg['ally_start_positions']['item']
        shape[i + 1] = (max(math.dist(a, b) for a in pts for b in pts) > 6.0, cfg['team_gen']['ally_team'].count('colossus') > 0)
    colossi = {i + 1: ep['episode_config']['team_gen']['ally_team'].count('colossus') for i, ep in enumerate(manifest['episodes'][:COUNT])}
    g_seeds, g_colossi = {}, {}
    for number in range(1, COUNT + 1):
        folder = STUDY / ('trials/games/nat1/k_kiteafter/%03d' % number)
        attempt = json.loads((folder / 'complete.json').read_text())['attempt']
        record = json.loads((folder / str(attempt) / 'result.json').read_text())['episode']
        g_seeds[number] = record['sc2_seed']
        g_colossi[number] = record['balance_audit']['profiles'].get('Colossus', {}).get('count_per_side', 0)      # fast.outcomes reads the audit one level too high
    problems = ['game %d: manifest seed %s, frozen G record seed %s' % (n, seeds[n], g_seeds[n]) for n in range(1, COUNT + 1) if g_seeds[n] != seeds[n]]
    problems += ['game %d: manifest has %d Colossi, frozen G record %s' % (n, colossi[n], g_colossi[n]) for n in range(1, COUNT + 1) if g_colossi[n] != colossi[n]]
    arms = [('冻结 G', {n: g_outcomes[n]['win'] for n in range(1, COUNT + 1)})]
    for root in sys.argv[1:]:
        games = load(root)
        bad = [n for n, ep in games.items() if ep['sc2_seed'] != seeds[n]]
        problems += ['%s: game %d seed differs from the manifest' % (root, n) for n in bad[:5]]
        arms.append((Path(root).name, {n: ep['outcome'] == 'win' for n, ep in games.items()}))
    print('alignment over games 1..%d: manifest seeds = frozen G record seeds: %s | manifest rosters = frozen G audit rosters: %s | G wins in these games: %d' % (
        COUNT, not any('seed' in p for p in problems), not any('Colossi' in p for p in problems), sum(g_outcomes[n]['win'] for n in range(1, COUNT + 1))))
    if problems:
        for line in problems[:10]:
            print('  PROBLEM: %s' % line)
    print('| 策略 | %d 局总胜率（Wilson 95%% CI） | 对 G：救/丢/净/p | %s |' % (COUNT, ' | '.join(c[0] for c in CELLS)))
    for name, wins in arms:
        n = len(wins)
        w = sum(wins.values())
        lo, hi = wilson(w, n)
        cells = []
        for _, dispersed, colossus in CELLS:
            ids = [k for k in wins if shape[k] == (dispersed, colossus)]
            cw = sum(wins[k] for k in ids)
            gw = sum(g_outcomes[k]['win'] for k in ids)
            if name == '冻结 G':
                cells.append('%d/%d（%.1f%%）' % (cw, len(ids), 100 * cw / len(ids)))
            else:
                resc = sum(wins[k] and not g_outcomes[k]['win'] for k in ids)
                lost = sum(g_outcomes[k]['win'] and not wins[k] for k in ids)
                cells.append('%d/%d（%.1f%%）对 G %+d' % (cw, len(ids), 100 * cw / len(ids), cw - gw))
        if name == '冻结 G':
            print('| %s | %d（%.1f%%，%.1f–%.1f） | — | %s |' % (name, w, 100 * w / n, 100 * lo, 100 * hi, ' | '.join(cells)))
        else:
            resc = sum(wins[k] and not g_outcomes[k]['win'] for k in wins)
            lost = sum(g_outcomes[k]['win'] and not wins[k] for k in wins)
            print('| %s | %d（%.1f%%，%.1f–%.1f） | %d / %d / %+d / %.4f | %s |' % (
                name, w, 100 * w / n, 100 * lo, 100 * hi, resc, lost, resc - lost, mcnemar(resc, lost), ' | '.join(cells)))
    print('| （每格第二行）配对 | | | %s |' % ' | '.join('救/丢/净/p' for _ in CELLS))
    for name, wins in arms[1:]:
        parts = []
        for _, dispersed, colossus in CELLS:
            ids = [k for k in wins if shape[k] == (dispersed, colossus)]
            resc = sum(wins[k] and not g_outcomes[k]['win'] for k in ids)
            lost = sum(g_outcomes[k]['win'] and not wins[k] for k in ids)
            parts.append('%d/%d/%+d/%.3f' % (resc, lost, resc - lost, mcnemar(resc, lost)))
        print('| %s | | | %s |' % (name, ' | '.join(parts)))
    return 0 if not problems else 1


if __name__ == '__main__':
    sys.exit(main())
