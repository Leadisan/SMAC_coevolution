"""nat1, games 1..1000: one model line over training (frozen G -> BC -> PPO g10 -> PPO g22) in the four opening cells.

  r0_nat1_evolution.py            writes trials/logs/r0_nat1_evolution.md and trials/logs/r0_nat1_outcomes.json

Same-opening pairing of every model with frozen G (912/1000) and of each model with the one before it, so that the
Colossus cells can be read as "already weak at BC" or "lost between g10 and g22". Before anything is counted, every
game's seed is checked against the manifest and against frozen G's record. It reuses trials/l7_nat1_table.py (same
cells, same Wilson interval, same exact McNemar test) and trials/fast.py; nothing is modified there.

  r0_nat1_evolution.py ROOT=LABEL [ROOT=LABEL ...]   other roots may be named (default: the four of the work order)
"""
import importlib.util
import json
import sys
from pathlib import Path

STUDY = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STUDY / 'trials'))
import fast                                          # noqa: E402

spec = importlib.util.spec_from_file_location('l7_nat1_table', STUDY / 'trials/l7_nat1_table.py')
table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(table)

COUNT, CELLS = table.COUNT, table.CELLS
DEFAULT = [('G', None), ('BC', 'rl_v3/runs/r0_nat1/bc_dagger1'), ('g10', 'rl_v3/runs/r0_nat1/ppo_g10'), ('g22', 'rl_v3/runs/hybrid_g22/nat1_g22_neural')]


def pairing(first, second, ids):
    """Second against first over the same openings: rescued / lost / net / exact McNemar p."""
    rescued = sum(second[k] and not first[k] for k in ids)
    lost = sum(first[k] and not second[k] for k in ids)
    return rescued, lost, rescued - lost, table.mcnemar(rescued, lost)


def main():
    manifest = json.loads((STUDY / 'trials/manifests/nat1.json').read_text())
    g_outcomes = fast.outcomes('nat1', 'k_kiteafter')
    seeds = {i + 1: ep['sc2_seed'] for i, ep in enumerate(manifest['episodes'][:COUNT])}
    shape, colossi = {}, {}
    for i, ep in enumerate(manifest['episodes'][:COUNT]):
        cfg = ep['episode_config']
        pts = cfg['ally_start_positions']['item']
        shape[i + 1] = (max(table.math.dist(a, b) for a in pts for b in pts) > 6.0, cfg['team_gen']['ally_team'].count('colossus') > 0)
        colossi[i + 1] = cfg['team_gen']['ally_team'].count('colossus')
    problems = []
    for number in range(1, COUNT + 1):
        folder = STUDY / ('trials/games/nat1/k_kiteafter/%03d' % number)
        attempt = json.loads((folder / 'complete.json').read_text())['attempt']
        record = json.loads((folder / str(attempt) / 'result.json').read_text())['episode']
        if record['sc2_seed'] != seeds[number]:
            problems.append('game %d: manifest seed %s, frozen G record seed %s' % (number, seeds[number], record['sc2_seed']))
        if record['balance_audit']['profiles'].get('Colossus', {}).get('count_per_side', 0) != colossi[number]:
            problems.append('game %d: Colossus count differs between manifest and frozen G record' % number)
    arms = [('G', {n: g_outcomes[n]['win'] for n in range(1, COUNT + 1)})]
    for spec_ in sys.argv[1:] or DEFAULT[1:]:
        if spec_ is None:
            continue
        label, root = spec_.split('=', 1) if '=' in spec_ else spec_
        games = table.load(STUDY / root)
        bad = [n for n, ep in games.items() if ep['sc2_seed'] != seeds[n]]
        problems += ['%s: %d games whose seed differs from the manifest (first: %s)' % (label, len(bad), bad[:3])] if bad else []
        problems += ['%s: %d of %d games present' % (label, len(games), COUNT)] if len(games) != COUNT else []
        arms.append((label, {n: ep['outcome'] == 'win' for n, ep in games.items()}))
    lines = ['# nat1 games 1..1000: frozen G -> BC -> PPO g10 -> PPO g22', '']
    lines.append('Alignment over games 1..%d: manifest seeds = frozen G record seeds, manifest rosters = frozen G audit rosters: %s. G wins in these games: %d.' % (
        COUNT, 'OK' if not problems else 'PROBLEMS', sum(g_outcomes[n]['win'] for n in range(1, COUNT + 1))))
    lines += ['  PROBLEM: %s' % p for p in problems[:10]]
    lines += ['', '## Table: total wins, pairing with frozen G, and the four opening cells', '',
              '| 策略 | 1000 局总胜率（Wilson 95%% CI） | 对 G：救/丢/净/p | %s |' % ' | '.join(c[0] for c in CELLS),
              '|---|---:|---:|---:|---:|---:|---:|']
    for name, wins in arms:
        w, (lo, hi) = sum(wins.values()), table.wilson(sum(wins.values()), len(wins))
        cells = []
        for _, dispersed, colossus in CELLS:
            ids = [k for k in wins if shape[k] == (dispersed, colossus)]
            cw, gw = sum(wins[k] for k in ids), sum(g_outcomes[k]['win'] for k in ids)
            cells.append('%d/%d（%.1f%%）' % (cw, len(ids), 100 * cw / len(ids)) + ('' if name == 'G' else '，对 G %+d' % (cw - gw)))
        if name == 'G':
            lines.append('| %s | %d（%.1f%%，%.1f–%.1f） | — | %s |' % (name, w, 100 * w / COUNT, 100 * lo, 100 * hi, ' | '.join(cells)))
        else:
            r, l, net, p = pairing(arms[0][1], wins, list(wins))
            lines.append('| %s | %d（%.1f%%，%.1f–%.1f） | %d / %d / %+d / %.4f | %s |' % (name, w, 100 * w / COUNT, 100 * lo, 100 * hi, r, l, net, p, ' | '.join(cells)))
    lines += ['', '## Each model against the one before it (same openings): overall and per cell, 救/丢/净/p', '',
              '| 相邻比较 | 总体 | %s |' % ' | '.join(c[0] for c in CELLS), '|---|---:|---:|---:|---:|---:|']
    for (first_name, first), (second_name, second) in zip(arms, arms[1:]):
        cells = ['%d/%d/%+d/%.3f' % pairing(first, second, [k for k in second if shape[k] == (d, c)]) for _, d, c in CELLS]
        lines.append('| %s → %s | %d/%d/%+d/%.3f | %s |' % (first_name, second_name, *pairing(first, second, list(second)), ' | '.join(cells)))
    lines += ['', '## Colossus cells, win pattern of every game at the four stations', '',
              '| 格 | 局数 | G 胜 | BC 胜 | g10 胜 | g22 胜 | 一直胜 | 一直负 | BC 首次丢 | g10 较 BC 救回 | g10 较 BC 再丢 | g22 较 g10 救回 | g22 较 g10 再丢 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    summary = {}
    for cell_name, dispersed, colossus in CELLS:
        ids = [k for k in shape if shape[k] == (dispersed, colossus)]
        a, b, c, d = (dict(wins) for _, wins in arms)
        row = dict(games=len(ids), G=sum(a[k] for k in ids), BC=sum(b[k] for k in ids), g10=sum(c[k] for k in ids), g22=sum(d[k] for k in ids),
                   always_win=sum(all(x[k] for x in (a, b, c, d)) for k in ids), always_lose=sum(not any(x[k] for x in (a, b, c, d)) for k in ids),
                   bc_first_loss=sum(a[k] and not b[k] for k in ids), g10_rescued=sum(not b[k] and c[k] for k in ids), g10_lost=sum(b[k] and not c[k] for k in ids),
                   g22_rescued=sum(not c[k] and d[k] for k in ids), g22_lost=sum(c[k] and not d[k] for k in ids))
        summary[cell_name] = row
        lines.append('| %s | %d | %d | %d | %d | %d | %d | %d | %d | %d | %d | %d | %d |' % (cell_name, *(row[k] for k in (
            'games', 'G', 'BC', 'g10', 'g22', 'always_win', 'always_lose', 'bc_first_loss', 'g10_rescued', 'g10_lost', 'g22_rescued', 'g22_lost'))))
    all_ids = list(range(1, COUNT + 1))
    frozen, last = arms[0][1], dict(arms).get('g22', arms[-1][1])
    lines += ['', 'Oracle over frozen G and g22 (either one wins): %d/1000; both lose: %d; only G wins: %d; only g22 wins: %d.' % (
        sum(frozen[k] or last[k] for k in all_ids), sum(not frozen[k] and not last[k] for k in all_ids),
        sum(frozen[k] and not last[k] for k in all_ids), sum(not frozen[k] and last[k] for k in all_ids))]
    text = '\n'.join(lines) + '\n'
    (STUDY / 'trials/logs/r0_nat1_evolution.md').write_text(text)
    (STUDY / 'trials/logs/r0_nat1_outcomes.json').write_text(json.dumps(dict(
        games={n: {name: bool(wins[n]) for name, wins in arms} for n in all_ids},
        shape={n: dict(dispersed=shape[n][0], colossus=shape[n][1], colossus_count=colossi[n]) for n in all_ids},
        cells=summary, problems=problems), indent=0))
    print(text)
    return 0 if not problems else 1


if __name__ == '__main__':
    sys.exit(main())
