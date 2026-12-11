"""Pair greedy evaluation games with frozen G's records on the same openings (development panels only).

  stage_e_pair.py ROOT [ROOT ...]

Each ROOT is an output of `rlv3_orchestrator.py dev` (per-game outcomes live in its w*/summary.json). The split is
taken from the manifest those summaries name; frozen G's result for game i comes from games/<split>/k_kiteafter/<i>.
With two roots, the games whose outcome differs between them are counted as well.
"""
import json
import sys
from pathlib import Path

import fast


def load(root):
    games, split = {}, None
    for path in sorted(Path(root).glob('w*/summary.json')):
        summary = json.loads(path.read_text())
        split = Path(summary['manifest']).stem
        games.update({g['position'] + 1: g['outcome'] == 'win' for g in summary['games']})
    frozen = fast.outcomes(split, 'k_kiteafter')
    mine = {i: won for i, won in games.items() if i in frozen}
    ids = sorted(mine)
    if not ids:
        raise SystemExit('no frozen G records for the games under %s' % root)
    return dict(root=str(root), split=split, games=ids, mine=mine,
                wins=sum(mine.values()), g_wins=sum(frozen[i]['win'] for i in ids),
                rescued=[i for i in ids if not frozen[i]['win'] and mine[i]], lost=[i for i in ids if frozen[i]['win'] and not mine[i]])


def main():
    results = [load(root) for root in sys.argv[1:]]
    for r in results:
        n = len(r['games'])
        print('%s (%s): games %d | this policy wins %d (%.2f%%) | frozen G wins %d (%.2f%%) | rescued %d, lost %d, net %+d' % (
            r['root'], r['split'], n, r['wins'], 100 * r['wins'] / n, r['g_wins'], 100 * r['g_wins'] / n,
            len(r['rescued']), len(r['lost']), len(r['rescued']) - len(r['lost'])))
    if len(results) == 2:
        a, b = results
        common = sorted(set(a['games']) & set(b['games']))
        first_only = sum(a['mine'][i] and not b['mine'][i] for i in common)
        second_only = sum(b['mine'][i] and not a['mine'][i] for i in common)
        print('between the two (%d common games): first wins %d, second wins %d; first-only wins %d, second-only wins %d, net %+d for the second' % (
            len(common), sum(a['mine'][i] for i in common), sum(b['mine'][i] for i in common), first_only, second_only, second_only - first_only))


if __name__ == '__main__':
    main()
