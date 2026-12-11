"""Zerg development panel (z_dev or z_dev2, 300 games): four-cell table and same-opening pairing of any number of arms.

  l7_zdev_table.py --split z_dev --base incumbent LABEL=DIR [LABEL=DIR ...]

DIR is either a run_eval.py directory (tz90_20261129/runs/<split>/<tag>, episode folders 0000..0299) or a
zerg_rl.rollout root written by trials/l7_slices.py (slice directories wNN with episode folders <position:05d>_0).
The opening shape of every game (concentrated or dispersed, with or without Banelings) is the public one recorded by
run_eval.py for the base arm; the sc2_seed of every episode is checked against it. Printed: wins per arm with the four
cells, and for each arm against the first two arms of the command line the same-opening rescued / lost / net / p.
"""
import argparse
import json
import math
import re
from pathlib import Path

TZ90 = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
CELLS = [('集中·无爆虫', True, False), ('集中·有爆虫', True, True), ('分散·无爆虫', False, False), ('分散·有爆虫', False, True)]


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def load(directory):
    directory = Path(directory)
    if not directory.is_absolute():
        directory = TZ90 / directory
    games = {}
    for path in sorted(directory.glob('[0-9][0-9][0-9][0-9]/result.json')):          # run_eval.py: runs/<split>/<tag>/<idx>/
        record = json.loads(path.read_text())
        games[int(path.parent.name)] = dict(outcome=record['outcome'] == 'win', seed=record['seed'], compact=record['compact'],
                                            baneling=record['init_roster'].get('Baneling', 0) > 0)
    for path in sorted(directory.glob('w*/[0-9][0-9][0-9][0-9][0-9]_[0-9]/result.json')):   # zerg_rl.rollout through l7_slices.py
        record = json.loads(path.read_text())
        episode = record.get('episode', record)
        games[int(re.match(r'(\d+)', path.parent.name).group(1))] = dict(outcome=episode['outcome'] == 'win', seed=episode['sc2_seed'])
    return games


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--split', default='z_dev')
    parser.add_argument('--base', default='incumbent')
    parser.add_argument('arms', nargs='+', help='LABEL=DIR')
    a = parser.parse_args()
    base = load(Path('runs') / a.split / a.base)
    arms = [(a.base, base)] + [(label, load(folder)) for label, folder in (spec.split('=', 1) for spec in a.arms)]
    problems = ['%s: position %d missing' % (label, i) for label, g in arms for i in range(300) if i not in g]
    problems += ['%s: position %d seed %s is not the base record\'s %s' % (label, i, g[i]['seed'], base[i]['seed']) for label, g in arms for i in g if i in base and 'seed' in g[i] and g[i]['seed'] != base[i]['seed']]
    print('%s, 300 games; alignment of every episode with the base records by sc2_seed: %s' % (a.split, 'OK' if not problems else 'PROBLEMS'))
    for line in problems[:10]:
        print('  PROBLEM: %s' % line)
    print('| 策略 | 胜率 | %s | 对 %s：救/丢/净/p |' % (' | '.join(c[0] for c in CELLS), a.base))
    rows = []
    for label, g in arms:
        w = sum(g[i]['outcome'] for i in g)
        cells = []
        for _, compact, baneling in CELLS:
            ids = [i for i in g if base[i]['compact'] == compact and base[i]['baneling'] == baneling]
            cw = sum(g[i]['outcome'] for i in ids)
            bw = sum(base[i]['outcome'] for i in ids)
            cells.append('%d/%d（%.1f%%）' % (cw, len(ids), 100 * cw / len(ids)) + ('' if label == a.base else ' %+d' % (cw - bw)))
        resc = sum(g[i]['outcome'] and not base[i]['outcome'] for i in g)
        lost = sum(base[i]['outcome'] and not g[i]['outcome'] for i in g)
        pairing = '—' if label == a.base else '%d / %d / %+d / %.4f' % (resc, lost, resc - lost, mcnemar(resc, lost))
        print('| %s | %d/300（%.1f%%） | %s | %s |' % (label, w, 100 * w / 300, ' | '.join(cells), pairing))
        rows.append((label, g))
    if len(arms) > 2:
        first, second = arms[1][0], arms[1][1]
        print('| 对 %s：救/丢/净/p | | | |' % first)
        for label, g in arms[2:]:
            resc = sum(g[i]['outcome'] and not second[i]['outcome'] for i in g)
            lost = sum(second[i]['outcome'] and not g[i]['outcome'] for i in g)
            print('| %s | %d / %d / %+d / %.4f | | |' % (label, resc, lost, resc - lost, mcnemar(resc, lost)))
    return 0 if not problems else 1


if __name__ == '__main__':
    raise SystemExit(main())
