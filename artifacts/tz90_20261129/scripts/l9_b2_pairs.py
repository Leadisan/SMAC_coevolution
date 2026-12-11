"""Work order #L-9, phase B2: pairing of the two win-filtered BC arms with every reference, overall and per opening cell.

  l9_b2_pairs.py OUT.md ARM=SPEC [ARM=SPEC ...]        appends to the 600-game table (called by l9_b2_table.sh)

Reuses the loader, the four opening cells and the exact McNemar test of L-8's table script (scripts/l8_z600_table.py,
imported unchanged). The references are the base BC bc_s3_h128 (z_dev games from L-7, z_dev2 games new), the acting
expert (incumbent) and BEST_Z_EXPERT. Each cell of a pairing is read as "the arm rescues / loses so many of the
reference's games".
"""
import importlib.util
import sys
from pathlib import Path

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
S = TZ.parent / 'protoss95_glm_20261125'
NEW = ('wins_only', 'lw025')

spec = importlib.util.spec_from_file_location('l8_z600_table', TZ / 'scripts/l8_z600_table.py')
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)


def main():
    arms = [('bc_s3_h128', 'root:%s/rl_v4/runs/l9_bc_zerg/base_bc_s3_h128/eval_{split}' % S), ('incumbent', 'runs:incumbent'),
            ('BEST_Z_EXPERT', 'runs:z_v1_clean_fm48')] + [arg.split('=', 1) for arg in sys.argv[2:]]
    games = {label: t.load(spec_) for label, spec_ in arms}
    L = ['', '## 胜局过滤 BC 两臂对各参照的同开局配对（救 / 丢 / 净 / 精确 McNemar p）', '',
         '| 臂 | 对手 | 总体（600 局） | %s |' % ' | '.join(c[0] for c in t.CELLS), '|---|---|---:|%s' % ('---:|' * len(t.CELLS))]
    for new in [label for label, _ in arms if label in NEW]:
        for ref in ('bc_s3_h128', 'incumbent', 'BEST_Z_EXPERT'):
            keys = sorted(k for k in games[new] if k in games[ref])
            cells = []
            for _, compact, baneling in t.CELLS:
                ids = [k for k in keys if games['incumbent'][k]['compact'] == compact and games['incumbent'][k]['baneling'] == baneling]
                rescued = sum(games[new][k]['outcome'] and not games[ref][k]['outcome'] for k in ids)
                lost = sum(games[ref][k]['outcome'] and not games[new][k]['outcome'] for k in ids)
                cells.append('%d / %d / %+d / %.3f（%d 局）' % (rescued, lost, rescued - lost, t.mcnemar(rescued, lost), len(ids)))
            L.append('| %s | %s | %s | %s |' % (new, ref, t.pairing(games[new], games[ref], keys), ' | '.join(cells)))
    L += ['', '合计行各格的局数不同（集中·有爆虫 112、分散·有爆虫 121 等），格间只能比较净局数与 p，不能直接比较百分比。', '']
    text = '\n'.join(L) + '\n'
    with Path(sys.argv[1]).open('a') as handle:
        handle.write(text)
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
