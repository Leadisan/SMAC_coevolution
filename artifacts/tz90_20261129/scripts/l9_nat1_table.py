"""Work order #L-9: nat1 games 1..1000, same-opening pairing of any number of Protoss arms with frozen G and with each other.

  l9_nat1_table.py --out FILE.md LABEL=ROOT [LABEL=ROOT ...]

Reuses trials/l7_nat1_table.py (same cells, Wilson interval, exact McNemar test) and trials/fast.py; nothing there is
modified. ROOT is relative to the Protoss study directory; episode folders g<position>_m00 (rl_v3.rollout). Printed:
wins with CI, pairing with frozen G (rescued / lost / net / p), the four opening cells, and the first arm against
every other arm (so the L-8 results of bc_s3_dagger1 and g22 serve as references without being replayed).
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

STUDY = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125')
sys.path.insert(0, str(STUDY / 'trials'))
import fast                                          # noqa: E402

spec = importlib.util.spec_from_file_location('l7_nat1_table', STUDY / 'trials/l7_nat1_table.py')
table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(table)
COUNT, CELLS = table.COUNT, table.CELLS


def pairing(first, second, ids):
    rescued = sum(second[k] and not first[k] for k in ids)
    lost = sum(first[k] and not second[k] for k in ids)
    return rescued, lost, rescued - lost, table.mcnemar(rescued, lost)


def fmt(values):
    return '%d / %d / %+d / %.4f' % values


def load(root):
    """game number -> episode record. Slice directories (w*) and relaunch directories (r*) alike: L-7's own loader
    only reads w*, which would silently drop the games a relaunched process played."""
    games = {}
    for path in sorted(Path(root).glob('*/g[0-9][0-9][0-9][0-9]_m[0-9][0-9]/result.json')):
        position = int(path.parent.name[1:5])
        if position >= table.COUNT:
            continue
        if position + 1 in games:
            raise SystemExit('game %d played twice under %s' % (position + 1, root))
        games[position + 1] = json.loads(path.read_text())['episode']
    return games


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', required=True)
    parser.add_argument('arms', nargs='+')
    a = parser.parse_args()
    manifest = json.loads((STUDY / 'trials/manifests/nat1.json').read_text())
    g_outcomes = fast.outcomes('nat1', 'k_kiteafter')
    seeds = {i + 1: ep['sc2_seed'] for i, ep in enumerate(manifest['episodes'][:COUNT])}
    shape = {}
    for i, ep in enumerate(manifest['episodes'][:COUNT]):
        cfg = ep['episode_config']
        pts = cfg['ally_start_positions']['item']
        shape[i + 1] = (max(table.math.dist(a, b) for a in pts for b in pts) > 6.0, cfg['team_gen']['ally_team'].count('colossus') > 0)
    arms, problems = [('G', {n: g_outcomes[n]['win'] for n in range(1, COUNT + 1)})], []
    for spec_ in a.arms:
        label, root = spec_.split('=', 1)
        games = load(STUDY / root)
        problems += ['%s: game %d seed differs from the manifest' % (label, n) for n, ep in games.items() if ep['sc2_seed'] != seeds[n]]
        if len(games) != COUNT:
            problems.append('%s: %d of %d games present' % (label, len(games), COUNT))
        arms.append((label, {n: ep['outcome'] == 'win' for n, ep in games.items()}))
    L = ['nat1 games 1..%d; alignment by seed with the manifest: %s.' % (COUNT, 'OK' if not problems else 'PROBLEMS')]
    L += ['  PROBLEM: %s' % p for p in problems[:10]]
    L += ['', '| 策略 | 1000 局胜率（Wilson 95%% CI） | 对 G：救/丢/净/p | %s |' % ' | '.join(c[0] for c in CELLS), '|---|---:|---:|---:|---:|---:|---:|']
    for name, wins in arms:
        w = sum(wins.values())
        lo, hi = table.wilson(w, COUNT)
        cells = []
        for _, dispersed, colossus in CELLS:
            ids = [k for k in wins if shape[k] == (dispersed, colossus)]
            cw, gw = sum(wins[k] for k in ids), sum(g_outcomes[k]['win'] for k in ids)
            cells.append('%d/%d（%.1f%%）' % (cw, len(ids), 100 * cw / len(ids)) + ('' if name == 'G' else '，对 G %+d' % (cw - gw)))
        L.append('| %s | %d（%.1f%%，%.1f–%.1f） | %s | %s |' % (name, w, 100 * w / COUNT, 100 * lo, 100 * hi,
                 '—' if name == 'G' else fmt(pairing(arms[0][1], wins, list(wins))), ' | '.join(cells)))
    if len(arms) > 2:
        L += ['', '## %s 与其余各臂的同开局配对（救/丢/净/p），总体与四格' % arms[1][0], '',
              '每行站在对手一侧：对手救回多少局 %s 输掉的开局、丢掉多少局 %s 赢下的开局；净为负表示 %s 更好。' % (arms[1][0], arms[1][0], arms[1][0]), '',
              '| 对手 | 总体 | %s |' % ' | '.join(c[0] for c in CELLS), '|---|---:|---:|---:|---:|---:|']
        for name, wins in arms[2:]:
            cells = [fmt(pairing(arms[1][1], wins, [k for k in wins if shape[k] == (d, c)])) for _, d, c in CELLS]
            L.append('| %s | %s | %s |' % (name, fmt(pairing(arms[1][1], wins, list(wins))), ' | '.join(cells)))
        L += ['', '四格胜局数（格：G / %s）：%s' % (arms[1][0], '；'.join(
            '%s %d / %d' % (c[0], sum(g_outcomes[k]['win'] for k in shape if shape[k] == (d, cc)), sum(arms[1][1][k] for k in shape if shape[k] == (d, cc))) for c, d, cc in CELLS))]
    text = '\n'.join(L) + '\n'
    Path(a.out).write_text(text)
    print(text)
    return 0 if not problems else 1


if __name__ == '__main__':
    sys.exit(main())
