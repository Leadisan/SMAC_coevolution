"""Zerg 600-game table (z_dev 300 + z_dev2 300): four opening cells and same-opening pairing of any number of arms.

  l8_z600_table.py [--out FILE.md] [--base LABEL] ARM [ARM ...]
  ARM = LABEL=SPEC      SPEC = runs:<tag>                      tz90_20261129/runs/{z_dev,z_dev2}/<tag>/<idx> (run_eval.py)
                              | root:<template containing {split}>  a rollout root with slice directories w* and episode
                                                                     folders <position:05d>_<member> (zerg_rl or rl_v4 collectors)
  The base arm (default runs:incumbent, the acting Zerg expert) gives the opening cell of every position (concentrated
  or dispersed, with or without Banelings); every arm's sc2_seed is checked against it position by position. An arm
  need not have both splits: what is missing is printed as "—" and the pairing uses the games it has.
"""
import argparse
import json
import math
from pathlib import Path

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
SPLITS = ('z_dev', 'z_dev2')
CELLS = [('集中·无爆虫', True, False), ('集中·有爆虫', True, True), ('分散·无爆虫', False, False), ('分散·有爆虫', False, True)]


def mcnemar(rescued, lost):
    n = int(rescued) + int(lost)
    if not n:
        return 1.
    tail = [math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2.) for k in range(min(int(rescued), int(lost)) + 1)]
    top = max(tail)
    return min(1., 2. * math.exp(top) * sum(math.exp(x - top) for x in tail))


def load(spec):
    """(split, position) -> outcome, seed and cell. Spec: runs:<tag> | root:<template with {split}> | only:<split>:<root>."""
    if spec.startswith('only:'):                        # a root that was played on one split only
        split, path = spec[5:].split(':', 1)
        sources = [(split, Path(path) if Path(path).is_absolute() else TZ / path, False)]
    elif spec.startswith('runs:'):
        sources = [(split, TZ / 'runs' / split / spec[5:], True) for split in SPLITS]
    elif spec.startswith('root:'):
        sources = [(split, (Path(spec[5:].format(split=split)) if Path(spec[5:].format(split=split)).is_absolute()
                    else TZ / spec[5:].format(split=split)), False) for split in SPLITS]
    else:
        raise SystemExit('unknown arm specification: %s' % spec)
    games = {}
    for split, folder, by_index in sources:
        pattern = '[0-9][0-9][0-9][0-9]/result.json' if by_index else '*/[0-9][0-9][0-9][0-9][0-9]_*/result.json'   # slice and retry directories alike
        for path in sorted(folder.glob(pattern)):
            position = int(path.parent.name if by_index else path.parent.name[:5])
            if (split, position) in games:
                raise SystemExit('position %d of %s played twice' % (position, split))
            record = json.loads(path.read_text())
            games[(split, position)] = dict(outcome=record['outcome'] == 'win', seed=record['seed'] if 'seed' in record else record['sc2_seed'],
                                            compact=record.get('compact'), baneling=record.get('init_roster', {}).get('Baneling', 0) > 0)
    return games


def pairing(arm, base, keys):
    rescued = sum(arm[k]['outcome'] and not base[k]['outcome'] for k in keys)
    lost = sum(base[k]['outcome'] and not arm[k]['outcome'] for k in keys)
    return '%d / %d / %+d / %.4f' % (rescued, lost, rescued - lost, mcnemar(rescued, lost))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out')
    parser.add_argument('--base', default='runs:incumbent')
    parser.add_argument('arms', nargs='+')
    a = parser.parse_args()
    base = load(a.base)
    problems = ['base: position %d of %s missing' % (p, s) for s in SPLITS for p in range(300) if (s, p) not in base]
    problems += ['base: cell unknown for %s %d' % k for k, g in base.items() if g['compact'] is None]
    arms = [(a.base, base)]
    for spec_ in a.arms:
        label, spec = spec_.split('=', 1)
        games = load(spec)
        problems += ['%s: position %d of %s seed %s is not the base record\'s %s' % (label, k[1], k[0], g['seed'], base[k]['seed'])
                     for k, g in sorted(games.items()) if k in base and g['seed'] != base[k]['seed']]
        problems += ['%s: position %d of %s is outside the base records' % (label, k[1], k[0]) for k in sorted(games) if k not in base]
        arms.append((label, games))
    lines = ['# Zerg development panel: z_dev 300 + z_dev2 300', '',
             'Alignment of every episode with the %s records by sc2_seed: %s.' % (a.base, 'OK' if not problems else 'PROBLEMS')]
    lines += ['  PROBLEM: %s' % p for p in problems[:10]]
    lines += ['', '| 策略 | 600 局胜率 | z_dev | z_dev2 | %s | 对 %s：救/丢/净/p |' % (' | '.join(c[0] for c in CELLS), a.base),
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label, games in arms:
        wins = sum(g['outcome'] for g in games.values())
        per = {s: [k for k in games if k[0] == s] for s in SPLITS}
        cells = []
        for _, compact, baneling in CELLS:
            ids = [k for k in games if base[k]['compact'] == compact and base[k]['baneling'] == baneling]
            cells.append('%d/%d（%.1f%%）' % (sum(games[k]['outcome'] for k in ids), len(ids), 100 * sum(games[k]['outcome'] for k in ids) / max(1, len(ids))))
        lines.append('| %s | %d/%d（%.1f%%） | %s | %s | %s | %s |' % (
            label, wins, len(games), 100 * wins / max(1, len(games)),
            '%d/%d' % (sum(games[k]['outcome'] for k in per['z_dev']), len(per['z_dev'])) if per['z_dev'] else '—',
            '%d/%d' % (sum(games[k]['outcome'] for k in per['z_dev2']), len(per['z_dev2'])) if per['z_dev2'] else '—',
            ' | '.join(cells), '—' if label == a.base else pairing(games, base, [k for k in games if k in base])))
    for (first_name, first), (second_name, second) in zip(arms[2:], arms[3:]):      # each arm against the arm listed before it
        keys = [k for k in second if k in first]
        rescued = sum(second[k]['outcome'] and not first[k]['outcome'] for k in keys)
        lost = sum(first[k]['outcome'] and not second[k]['outcome'] for k in keys)
        lines.append('| （%s 对 %s） | | | | | %d / %d / %+d / %.4f（%d 局） |' % (second_name, first_name, rescued, lost, rescued - lost, mcnemar(rescued, lost), len(keys)))
    for label, games in arms[2:]:
        keys = [k for k in games if k in arms[1][1]]
        rescued = sum(games[k]['outcome'] and not arms[1][1][k]['outcome'] for k in keys)
        lost = sum(arms[1][1][k]['outcome'] and not games[k]['outcome'] for k in keys)
        lines.append('| （%s 对 %s） | | | | | %d / %d / %+d / %.4f（%d 局） |' % (label, arms[1][0], rescued, lost, rescued - lost, mcnemar(rescued, lost), len(keys)))
    text = '\n'.join(lines) + '\n'
    if a.out:
        Path(a.out).write_text(text)
        Path(a.out).with_suffix('.json').write_text(json.dumps({label: {'%s:%d' % k: g['outcome'] for k, g in games.items()} for label, games in arms}, indent=0))
    print(text)
    return 0 if not problems else 1


if __name__ == '__main__':
    raise SystemExit(main())
