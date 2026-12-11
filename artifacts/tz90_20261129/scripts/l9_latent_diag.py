"""Work order #L-9, phase C diagnostics: evaluation tables and pure-behaviour diagnostics of the G-8 Round 1 groups.

  l9_latent_diag.py            writes tz90_20261129/logs/l9_round1_diagnostics.md

Reads only what l9_round1.py wrote under rl_v4/runs/l9_round1/<group>/ (curve.jsonl, gNN/, eval_*). For every group with
complete evaluations on z_dev + z_dev2 (a latent group: every fixed z):
  1. the 600-game table with the four opening cells and the same-opening pairing (incumbent 371/600,
     BEST_Z_EXPERT 401/600), and the L-8 Round 1 reference groups re-read from rl_v4/runs/r1_explore/;
  2. per-generation training facts from curve.jsonl: sampling win rate, intrinsic_mean, rnd_loss, mi_loss / mi_accuracy
     before and after the discriminator update, mi_bonus_mean, the per-z embedding norms, entropy;
  3. collection speed and disk facts per generation against the L-8 collector (13.4 s per game, 20 manifest copies);
  4. for a latent group, the pure behaviour descriptors, the pairwise action disagreement on a common reference
     history, the collapse verdict, the per-game complementarity, the Oracle union and the held-out router
     (the functions of L-8's l8_r1_diagnostics.py, imported unchanged).
"""
import importlib.util
import io
import json
import math
import sys
from contextlib import redirect_stdout
from pathlib import Path

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
S = TZ.parent / 'protoss95_glm_20261125'
ROOT = S / 'rl_v4/runs/l9_round1'
L8 = S / 'rl_v4/runs/r1_explore'
SPLITS = ('z_dev', 'z_dev2')

spec = importlib.util.spec_from_file_location('l8_r1_diagnostics', TZ / 'scripts/l8_r1_diagnostics.py')
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)


def wilson(w, n, z=1.959963984540054):
    p = w / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return 100 * (center - half), 100 * (center + half)


def main():
    groups = sorted(p for p in ROOT.glob('g8_*') if (p / 'group.json').is_file())
    l8 = sorted(p for p in L8.glob('r1_*') if (p / 'group.json').is_file())
    complete = lambda p: all(d.complete(d.eval_root(p, s, z)) for s in SPLITS for z in d.latents_of(d.group_spec(p)))   # noqa: E731
    done = [p for p in groups if complete(p)]
    L = ['# G-8 Round 1（虫族）：评估表与纯行为诊断（l9_latent_diag.py 自动生成）', '',
         '评估完整的组：%s。' % (', '.join(p.name for p in done) or '尚无'), '']
    if done:
        argv = ['--base', 'runs:incumbent', 'BEST_Z_EXPERT=runs:z_v1_clean_fm48', 'BC 基座（600，z_dev 来自 L-7、z_dev2 来自 L-9）=root:%s/rl_v4/runs/l9_bc_zerg/base_bc_s3_h128/eval_{split}' % S,
                'L-8 r1_base_s101=root:%s/r1_base_s101/eval_{split}' % L8, 'L-8 r1_rnd_s101（centered）=root:%s/r1_rnd_s101/eval_{split}' % L8]
        for p in done:
            for z in d.latents_of(d.group_spec(p)):
                argv.append('%s%s=root:%s' % (p.name, '' if z is None else '/z%d' % z, d.eval_root(p, '{split}', z)))
        for p in l8:
            if p.name == 'r1_latent4_s101' and all(d.complete(d.eval_root(p, s, z)) for s in SPLITS for z in range(4)):
                for z in range(4):
                    argv.append('L-8 r1_latent4_s101/z%d=root:%s' % (z, d.eval_root(p, '{split}', z)))
        buffer = io.StringIO()
        saved, sys.argv = sys.argv, ['l8_z600_table.py'] + argv
        try:
            with redirect_stdout(buffer):
                d.table.main()
        finally:
            sys.argv = saved
        L += [buffer.getvalue().rstrip(), '']
        L += ['## 各组的 600 局胜局（95% Wilson CI）；潜变量组每个 z 各 600 局，并列出四个 z 的 Oracle 并集', '',
              '| 组 | z=0 | z=1 | z=2 | z=3 | 合计胜局 / 局数（Wilson 95% CI） | 对 L-8 r1_base_s101 323（潜变量组取 z=0）：救/丢/净/p |', '|---|---:|---:|---:|---:|---:|---:|']
        base = d.table.load('root:%s/r1_base_s101/eval_{split}' % L8) if (L8 / 'r1_base_s101').is_dir() else None
        for p in done:
            latents = list(d.latents_of(d.group_spec(p)))
            outs = {z: d.table.load('root:' + str(d.eval_root(p, '{split}', z))) for z in latents}
            total = sum(sum(v['outcome'] for v in o.values()) for o in outs.values())
            games = sum(len(o) for o in outs.values())
            lo, hi = wilson(total, max(1, games))
            cells = ['%d' % sum(v['outcome'] for v in outs[z].values()) if z in outs else '—' for z in (0, 1, 2, 3)]
            if base:
                keys = list(outs[latents[0]])
                r = sum(outs[latents[0]][k]['outcome'] and not base[k]['outcome'] for k in keys)
                l = sum(base[k]['outcome'] and not outs[latents[0]][k]['outcome'] for k in keys)
                pair = '%d / %d / %+d / %.4f' % (r, l, r - l, d.table.mcnemar(r, l))
            else:
                pair = '—'
            L.append('| %s | %s | %d / %d（%.1f%%，%.1f–%.1f） | %s |' % (p.name, ' | '.join(cells), total, games, 100 * total / max(1, games), lo, hi, pair))
            if len(latents) > 1:
                keys = list(outs[latents[0]])
                union = sum(any(outs[z][k]['outcome'] for z in latents) for k in keys)
                L.append('| ↳ 四个 z 的 Oracle 并集（事后上限） | | | | | %d / %d（%.1f%%） | |' % (union, len(keys), 100 * union / max(1, len(keys))))
        inc = d.table.load('runs:incumbent')
        refs = [('L-8 r1_base_s101', d.table.load('root:%s/r1_base_s101/eval_{split}' % L8)),
                ('L-8 r1_rnd_s101（centered）', d.table.load('root:%s/r1_rnd_s101/eval_{split}' % L8))]
        L += ['', '## 新组对 L-8 Round 1 参照的同开局配对（新组救 / 丢 / 净 / 精确 McNemar p；潜变量组取 z=0）', '',
              '| 新组 | 参照 | 总体（600 局） | %s |' % ' | '.join(c[0] for c in d.table.CELLS), '|---|---|---:|%s' % ('---:|' * len(d.table.CELLS))]
        for p in done:
            latents = list(d.latents_of(d.group_spec(p)))
            new = d.table.load('root:' + str(d.eval_root(p, '{split}', latents[0])))
            for name, ref in refs:
                keys = sorted(k for k in new if k in ref)
                cells = []
                for _, compact, baneling in d.table.CELLS:
                    ids = [k for k in keys if inc[k]['compact'] == compact and inc[k]['baneling'] == baneling]
                    r = sum(new[k]['outcome'] and not ref[k]['outcome'] for k in ids)
                    l = sum(ref[k]['outcome'] and not new[k]['outcome'] for k in ids)
                    cells.append('%d / %d / %+d / %.3f' % (r, l, r - l, d.table.mcnemar(r, l)))
                L.append('| %s | %s | %s | %s |' % (p.name, name, d.pairing({k: v['outcome'] for k, v in new.items()}, ref, keys), ' | '.join(cells)))
        L.append('')
        L += ['', '## 逐代训练事实（来自 curve.jsonl）', '',
              '| 组 | 代 | 采样胜率 | 采样秒 / 每局每进程 | 每局 KB | 清单副本数 | intrinsic_mean | rnd_loss | mi_loss 前→后 | mi_accuracy 前→后 | mi_bonus_mean | actor 嵌入范数（各 z） | 策略熵 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|']
        codes = {}
        for p in done:
            curve = [json.loads(l) for l in (p / 'curve.jsonl').read_text().splitlines()] if (p / 'curve.jsonl').is_file() else []
            for row in curve:
                if row.get('rl_v4'):
                    codes.setdefault(row['rl_v4'], []).append('%s g%02d' % (p.name, row['gen']))
                tr = row.get('train') or {}
                ep = tr.get('epochs') or []
                # a mechanism the arm does not use has no such field in its rows: printed as "—", not as 0
                mean = lambda k: (sum(e.get(k, 0.) for e in ep) / len(ep)) if (ep and k in ep[0]) else None   # noqa: E731
                norms = ep[-1].get('latent_embed_norms') if ep else None
                L.append('| %s | g%02d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
                    p.name, row['gen'], '%.1f%%' % (100 * row['wins'] / max(1, row['games'])), row.get('s_per_game') or '续跑前', row.get('bytes_per_game'), row.get('manifest_copies'),
                    '—' if mean('intrinsic_mean') is None else '%.4f' % mean('intrinsic_mean'), '—' if mean('rnd_loss') is None else '%.4f' % mean('rnd_loss'),
                    '—' if mean('mi_loss_before') is None else '%.3f→%.3f' % (mean('mi_loss_before'), mean('mi_loss_after')),
                    '—' if mean('mi_accuracy_before') is None else '%.3f→%.3f' % (mean('mi_accuracy_before'), mean('mi_accuracy_after')),
                    '—' if mean('mi_bonus_mean') is None else '%.4f' % mean('mi_bonus_mean'),
                    '—' if not norms else ', '.join('%s: %s' % (k.replace('_latent.weight', ''), [round(x, 3) for x in v]) for k, v in norms.items()),
                    '—' if mean('entropy') is None else '%.3f' % mean('entropy')))
        L.append('')
        if codes:
            L += ['采样/训练代码指纹（`rl_v4/*.py` 与 `rl_v4/schedules/*.json` 的 SHA-256 前 16 位，每代采样后记录）：%s。' % (
                '全程单一 `%s`，阶段内未变' % next(iter(codes)) if len(codes) == 1 else
                '；'.join('`%s`（%s）' % (k, '、'.join(v)) for k, v in codes.items())), '']
    for p in done:
        if d.group_spec(p)['latents']:
            d.latent_section(p, L, 300)
            L.append('')
    (TZ / 'logs/l9_round1_diagnostics.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))
    return 0


if __name__ == '__main__':
    sys.exit(main())
