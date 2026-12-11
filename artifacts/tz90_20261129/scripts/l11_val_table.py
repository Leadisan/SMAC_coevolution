"""Work order #L-11, phase D: the three-way table on t_val (600 untouched games).

  l11_val_table.py --out FILE.md --json FILE.json

Arms: the acting baseline t_v2_conf_nofm, the frozen BEST_T_V3 (tag l11_frozen_winner) and the old incumbent, with
Wilson 95% CI, same-opening pairings against the baseline (rescued / lost / net / exact McNemar p), with and without a
Medivac in our opening roster, the four opening cells, and whether an arm reaches 90% (540 of 600).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l11_common as c   # noqa: E402

SPLIT = 't_val'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', required=True)
    parser.add_argument('--json', required=True)
    a = parser.parse_args()
    frozen = json.loads((Path(__file__).resolve().parent / 'l11_state/frozen_winner.json').read_text())
    arms = [('t_v2_conf_nofm（现役基线）', 't_v2_conf_nofm'), ('BEST_T_V3（冻结的 %s）' % frozen['winner']['tag'] if frozen.get('winner') else 'BEST_T_V3', 'l11_frozen_winner'), ('incumbent（旧现役）', 'incumbent')]
    L, out = ['# t_val 600 局独立确认（一次性；参数在开发集冻结之后未再改动）', ''], {}
    present = {}
    for name, tag in arms:
        games = c.load(tag, SPLIT, 600)
        present[tag] = games
        if len(games) != 600:
            L += ['%s：%d / 600 局，不完整。' % (name, len(games)), '']
    base = present.get('t_v2_conf_nofm', {})
    if len(base) == 600:
        keys = list(range(600))
        med = [k for k in keys if c.has_med(base[k])]
        quiet = [k for k in keys if not c.has_med(base[k])]
        L += ['t_val 600 局里我方开局带医疗艇 %d 局、不带 %d 局。' % (len(med), len(quiet)), '',
              '| 策略 | 600 局胜率（Wilson 95% CI） | ≥ 540（90%）？ | 对基线：救 / 丢 / 净 / 精确 McNemar p | 有医疗艇 %d：胜 / 净 / p | 无医疗艇 %d：胜 / 净 | 集中·有医疗艇 | 分散·有医疗艇 | 集中·无医疗艇 | 分散·无医疗艇 |' % (len(med), len(quiet)),
              '|---|---|---|---|---|---|---|---|---|---|']
        out['medivac_games'], out['no_medivac_games'] = len(med), len(quiet)
        for name, tag in arms:
            g = present[tag]
            if len(g) != 600:
                continue
            w = sum(g[k]['outcome'] == 'win' for k in keys)
            lo, hi = c.wilson(w, 600)
            bp = c.pair(base, g, keys) if tag != 't_v2_conf_nofm' else dict(rescued=0, lost=0, net=0, p=1.)
            mp, qp = c.pair(base, g, med), c.pair(base, g, quiet)
            cells = {name2: c.pair(base, g, [k for k in keys if c.cell_of(base[k]) == c.cell_key(compact, m)]) for name2, compact, m in c.CELLS}
            out[tag] = dict(wins=w, wilson95=[lo, hi], reaches_540=w >= 540, vs_base=bp, medivac=mp, no_medivac=qp, cells=cells)
            L.append('| %s | %d（%.1f%%，%.1f–%.1f） | %s | %d / %d / %+d / %.4f | %d / %+d / %.4f | %d / %+d | %s |' % (
                name, w, 100 * w / 600, 100 * lo, 100 * hi, '**是**' if w >= 540 else '否', bp['rescued'], bp['lost'], bp['net'], bp['p'],
                mp['cand_wins'], mp['net'], mp['p'], qp['cand_wins'], qp['net'], ' | '.join('%d/%d（%+d）' % (cells[n]['cand_wins'], cells[n]['n'], cells[n]['net']) for n, _, _ in c.CELLS)))
        if len(present.get('l11_frozen_winner', {})) == 600:
            g = present['l11_frozen_winner']
            quiet_same = sum(1 for k in quiet if c.same_game(g[k], base[k]))
            L += ['', '冻结配置在无医疗艇 %d 局里与基线逐局一致：%d 局。' % (len(quiet), quiet_same)]
            out['no_medivac_identical'] = quiet_same
        L.append('')
    text = '\n'.join(L) + '\n'
    Path(a.out).write_text(text)
    Path(a.json).write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
