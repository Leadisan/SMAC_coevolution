"""Work order #L-10, phase 3: the grounded capability cards, the paired grounded / stale prompt packs, and every table
of the main report. Reads only what l10_collect.py / l10_arms.py / G-9's own tools wrote.

  l10_phase3.py cards    capability_card for every arm at g06 and g12 (never only the better one), then the checks
  l10_phase3.py prompts  upper_prompt_contract --mode grounded / stale for every finished arm's g12 card, then the checks
  l10_phase3.py tables   (K0,P0) 0-diff and FM decomposition table, BC warm-start table, the arms' three-denominator
                         table (all 600 / 233 with a Baneling / games where the option triggered) with exact McNemar p

Subsets: "all" = the 600 development openings; "bane" = our opening roster contains a Baneling (233); "triggered" =
the option opened at least one window in the K0 game or in the K1 game (for FM rows: in either schedule's game).
"""
import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
RS = TZ.parents[1]
S = RS / 'artifacts/protoss95_glm_20261125'
ROOT = S / 'rl_v4/runs/l10_bane_loop'
REL = 'rl_v4/runs/l10_bane_loop'
TRAINPY = RS / '.venv-coevolution/bin/python'
LOGS = TZ / 'logs/l10_phase3'
PARTS = TZ / 'scripts/l10_state/parts'
ARMS = dict(s_bane_sparse_s101=101, s_bane_sparse_s202=202, s_bane_prob_s101=101, s_bane_prob_s202=202)
SECTIONS = ('interface', 'overall', 'trigger_statistics', 'applicability', 'tactical_effects', 'handover_and_failure', 'counterexamples', 'unknown_regions', 'no_baneling_noninterference')
sha = lambda b: hashlib.sha256(b).hexdigest()   # noqa: E731


def mcnemar(rescued, lost):
    n = rescued + lost
    if n == 0:
        return 1.
    k = min(rescued, lost)
    return min(1., 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def wilson(w, n, z=1.959963984540054):
    if n == 0:
        return (0., 0.)
    p = w / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (max(0., center - half), min(1., center + half))


def games(block):
    """seed -> dict(outcome, won, windows, cell) of one evaluation block."""
    out = {}
    for path in sorted(Path(block).glob('*/[0-9][0-9][0-9][0-9][0-9]_[0-9][0-9][0-9]/result.json')):
        rec = json.loads(path.read_text())
        out[rec['sc2_seed']] = dict(outcome=rec['outcome'], won=rec['outcome'] == 'win', windows=int(rec.get('active_windows') or 0), cell=rec.get('opening_cell'))
    return out


def subset(k0, k1, name):
    seeds = sorted(set(k0) & set(k1))
    if name == 'bane':
        return [s for s in seeds if not k0[s]['cell'].endswith('no_baneling')]
    if name == 'triggered':
        return [s for s in seeds if k0[s]['windows'] or k1[s]['windows']]
    return seeds


def pair(k0, k1, seeds):
    r = sum(k1[s]['won'] and not k0[s]['won'] for s in seeds)
    l = sum(k0[s]['won'] and not k1[s]['won'] for s in seeds)
    return dict(n=len(seeds), k0_wins=sum(k0[s]['won'] for s in seeds), k1_wins=sum(k1[s]['won'] for s in seeds), rescued=r, lost=l, net=r - l, p=mcnemar(r, l))


def run(command, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('a') as handle:
        return subprocess.call([str(x) for x in command], cwd=str(S), stdout=handle, stderr=subprocess.STDOUT)


def cards():
    made, problems = {}, []
    for arm, seed in ARMS.items():
        for gen in (6, 12):
            source = ROOT / arm / ('eval_g%02d' % gen)
            if not (source / 'summary.json').is_file():
                continue
            out = ROOT / 'cards' / ('%s_g%02d' % (arm, gen))
            if not out.exists():
                code = run([TRAINPY, '-m', 'rl_v4.capability_card', '--k0', '%s/dev_k0p0_s%d' % (REL, seed), '--k1', '%s/%s/eval_g%02d' % (REL, arm, gen),
                            '--output', '%s/cards/%s_g%02d' % (REL, arm, gen), '--seed', '17', '--bootstrap-samples', '2000'], LOGS / ('card_%s_g%02d.log' % (arm, gen)))
                if code != 0:
                    problems.append('%s g%02d: capability_card exit %s' % (arm, gen, code))
                    if out.exists():
                        shutil.move(str(out), str(ROOT / 'cards' / '_failed' / ('%s_g%02d_%d' % (arm, gen, int(time.time())))))
                    continue
            path = out / 'capability_card.json'
            card = json.loads(path.read_text()) if path.is_file() else {}
            missing = [k for k in SECTIONS if k not in card]
            quiet = card.get('no_baneling_noninterference') or {}
            if missing:
                problems.append('%s g%02d: card lacks %s' % (arm, gen, missing))
            if not quiet.get('passed') or quiet.get('n') != 367:
                problems.append('%s g%02d: no-baneling non-interference %s' % (arm, gen, quiet))
            if card.get('evidence_role') != 'development':
                problems.append('%s g%02d: evidence_role %r' % (arm, gen, card.get('evidence_role')))
            made['%s_g%02d' % (arm, gen)] = dict(
                training_seed=card.get('training_seed'), overall=card.get('overall'), trigger_statistics=card.get('trigger_statistics'),
                applicability=card.get('applicability'), tactical_effects=card.get('tactical_effects'), handover_and_failure=card.get('handover_and_failure'),
                counterexamples=len(card.get('counterexamples') or []), regressions=card.get('regression_games_total'),
                unknown_regions=card.get('unknown_regions'), no_baneling_noninterference=quiet, card_sha256=card.get('card_sha256'),
                limitations=card.get('limitations'), markdown=(out / 'capability_card.md').is_file())
    PARTS.mkdir(parents=True, exist_ok=True)
    (PARTS / 'l10_cards.json').write_text(json.dumps(dict(cards=made, problems=problems), indent=1, ensure_ascii=False) + '\n')
    L = ['# 能力卡索引与核验（l10_phase3.py cards，%s）' % time.strftime('%F %T'), '',
         '| 卡 | training_seed | n | K0 胜 | K1 胜 | 救 | 丢 | 净 | 配对 bootstrap 95% CI | 精确 McNemar p | 无爆虫零干扰 | 反例数 | markdown |',
         '|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---|']
    for name, c in sorted(made.items()):
        o = c['overall'] or {}
        ci = o.get('paired_difference_bootstrap95') or [None, None]
        L.append('| %s | %s | %s | %s | %s | %s | %s | %+d | [%s, %s] | %.4f | %s/%s %s | %s | %s |' % (
            name, c['training_seed'], o.get('n'), o.get('baseline_wins'), o.get('candidate_wins'), o.get('rescued'), o.get('lost'), o.get('net') or 0,
            '%.3f' % ci[0] if ci[0] is not None else '—', '%.3f' % ci[1] if ci[1] is not None else '—', o.get('mcnemar_exact_p', float('nan')),
            (c['no_baneling_noninterference'] or {}).get('n'), '通过' if (c['no_baneling_noninterference'] or {}).get('passed') else '未通过', '', c['counterexamples'], '有' if c['markdown'] else '无'))
    L += ['', '问题：%s' % (problems or '无'), '']
    (PARTS / 'l10_cards_index.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))
    return 0 if made and not problems else 1


def prompts():
    frozen = json.loads((ROOT / 'gap_freeze.json').read_text())
    frozen['canonical_sha256'] = hashlib.sha256(json.dumps(json.loads((ROOT / 'gap_summary.json').read_text()), sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode()).hexdigest()
    if (ROOT / 'gap_summary.json').read_bytes() and hashlib.sha256((ROOT / 'gap_summary.json').read_bytes()).hexdigest() != frozen['sha256']:
        problems0 = ['gap_summary.json no longer matches its frozen file hash']
        (PARTS / 'l10_prompts.json').write_text(json.dumps(dict(packs={}, problems=problems0), indent=1) + '\n')
        print('PROBLEM ' + problems0[0])
        return 1
    stale_cards, report, problems = {}, {}, []
    for arm in ARMS:
        card = ROOT / 'cards' / ('%s_g12' % arm) / 'capability_card.json'
        if not card.is_file():
            problems.append('%s: no g12 card' % arm)
            continue
        for mode in ('grounded', 'stale'):
            out = ROOT / 'prompts' / ('%s_%s' % (arm, mode))
            if not out.exists():
                command = [TRAINPY, '-m', 'rl_v4.upper_prompt_contract', '--mode', mode, '--gap', '%s/gap_summary.json' % REL,
                           '--p0', 'rl_v4/schedules/p0_legacy_zerg.json', '--proposal-budget', '3', '--output', '%s/prompts/%s_%s' % (REL, arm, mode)]
                if mode == 'grounded':
                    command += ['--card', '%s/cards/%s_g12/capability_card.json' % (REL, arm)]
                code = run(command, LOGS / ('prompt_%s_%s.log' % (arm, mode)))
                if code != 0:
                    problems.append('%s %s: upper_prompt_contract exit %s' % (arm, mode, code))
                    if out.exists():
                        shutil.move(str(out), str(ROOT / 'prompts' / '_failed' / ('%s_%s_%d' % (arm, mode, int(time.time())))))
                    continue
        bundles = {mode: json.loads((ROOT / 'prompts' / ('%s_%s' % (arm, mode)) / 'prompt_bundle.json').read_text()) for mode in ('grounded', 'stale') if (ROOT / 'prompts' / ('%s_%s' % (arm, mode)) / 'prompt_bundle.json').is_file()}
        if len(bundles) != 2:
            problems.append('%s: a prompt bundle is missing' % arm)
            continue
        g, s = bundles['grounded'], bundles['stale']
        same = {k: g[k] == s[k] for k in ('gap_summary_sha256', 'p0_schedule_sha256', 'proposal_budget', 'prompt_template_sha256')}
        if not all(same.values()):
            problems.append('%s: grounded and stale differ in %s' % (arm, [k for k, v in same.items() if not v]))
        if g['gap_summary_sha256'] != frozen.get('canonical_sha256') or g['context']['gap_summary'] != json.loads((ROOT / 'gap_summary.json').read_text()):
            problems.append('%s: the gap summary in the pack is not the frozen one' % arm)
        grounded_card = json.loads(card.read_text())
        if g['p0_schedule_sha256'] != grounded_card.get('schedule_sha256'):
            problems.append('%s: p0_schedule_sha256 differs from the card' % arm)
        stale_card = s['context'].get('capability_card') or {}
        # the stale pack carries G-9's fixed legacy description: the section keys exist but hold no measurement
        leaks = [k for k in stale_card if k.startswith(('K0_', 'K1_')) or k in ('training_seed', 'overall', 'no_baneling_noninterference', 'paired_sources', 'regression_games_total', 'card_sha256')]
        leaks += [k for k in ('tactical_effects', 'applicability', 'counterexamples', 'trigger_statistics', 'handover_and_failure') if stale_card.get(k)]
        stale_cards[json.dumps(stale_card, sort_keys=True)] = stale_cards.get(json.dumps(stale_card, sort_keys=True), 0) + 1
        if stale_card.get('evidence_role') != 'legacy_description' or leaks:
            problems.append('%s: the stale pack carries K1 data (%s)' % (arm, leaks or stale_card.get('evidence_role')))
        text = (ROOT / 'prompts' / ('%s_stale' % arm) / 'prompt.txt').read_text()
        if any(token and token in text for token in (grounded_card.get('K1_model_sha256'), grounded_card.get('card_sha256'), grounded_card.get('source_sha256'), grounded_card.get('expert_sha256'))):
            problems.append('%s: a hash of the grounded card appears in the stale prompt' % arm)
        report[arm] = dict(gap_summary_sha256=g['gap_summary_sha256'], p0_schedule_sha256=g['p0_schedule_sha256'], proposal_budget=g['proposal_budget'],
                           prompt_template_sha256=g['prompt_template_sha256'], input_card_sha256=dict(grounded=g['input_card_sha256'], stale=s['input_card_sha256']),
                           prompt_sha256=dict(grounded=g['prompt_sha256'], stale=s['prompt_sha256']), prompt_chars=dict(grounded=len(g['prompt']), stale=len(s['prompt'])),
                           stale_card_evidence_role=stale_card.get('evidence_role'), stale_leaks=leaks, stale_card_keys=sorted(stale_card), files=sorted(p.name for p in (ROOT / 'prompts').glob('%s_*/*' % arm) if p.is_file() and p.parent.name.startswith(arm))[:12])
    if len(stale_cards) != 1:
        problems.append('the stale description differs between arms')
    (PARTS / 'l10_prompts.json').write_text(json.dumps(dict(packs=report, problems=problems, frozen_gap_file_sha256=frozen['sha256'], frozen_gap_canonical_sha256=frozen['canonical_sha256']), indent=1, ensure_ascii=False) + '\n')
    L = ['# 提示包索引与配对核验（l10_phase3.py prompts，%s）' % time.strftime('%F %T'), '',
         '冻结的 gap_summary：文件 SHA-256 `%s`（15:57:05 冻结）；提示包里登记的是 G-9 的规范化 JSON 哈希 `%s`（同一个内容对象，`sort_keys` + 紧凑分隔符 + `ensure_ascii`）。' % (frozen['sha256'], frozen['canonical_sha256']), '', '| 臂 | gap_summary_sha256 | p0_schedule_sha256 | proposal_budget | 模板 SHA-256 | stale 的能力卡来源 | stale 是否含 K1 数据 | 提示词字符数 grounded / stale |', '|---|---|---|---:|---|---|---|---|']
    for arm, r in report.items():
        L.append('| %s | %s | %s | %d | %s | %s | %s | %d / %d |' % (arm, r['gap_summary_sha256'][:12], r['p0_schedule_sha256'][:12], r['proposal_budget'], r['prompt_template_sha256'][:12],
                                                                 r['stale_card_evidence_role'], '否' if not r['stale_leaks'] and r['stale_card_evidence_role'] == 'legacy_description' else '是', r['prompt_chars']['grounded'], r['prompt_chars']['stale']))
    L += ['', '问题：%s' % (problems or '无'), '']
    (PARTS / 'l10_prompts_index.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))
    return 0 if report and not problems else 1


def tables():
    L, out = [], {}
    k0 = {seed: games(ROOT / ('dev_k0p0_s%d' % seed)) for seed in (101, 202) if (ROOT / ('dev_k0p0_s%d' % seed) / 'summary.json').is_file()}
    # ---- FM decomposition (seed 101 K0 as the reference)
    fm = [(('(K0, P0) 基准', k0[101]))] if 101 in k0 else []
    for label, name in (('K0 + conditional, 窗口内关 FM（工单指定）', 'fm_k0_cond_nofm'), ('K0 + conditional, 窗口内开 FM（加跑）', 'fm_k0_cond_fm')):
        if 101 in k0 and (ROOT / name / 'summary.json').is_file():
            fm.append((label, games(ROOT / name)))
    L += ['## (K0, P0) 基准与 FM 分解（600 局；净差为后者对 (K0, P0)）', '', '| 调度 | 全部 600：胜 / 救 / 丢 / 净 / p | 有爆虫 233：胜 / 净 / p | 触发子集：局数 / 胜 / 净 / p | 触发局数 |', '|---|---|---|---|---:|']
    if not fm:
        L.append('| （K0 基准尚未采集） | | | | |')
    out['fm'] = []
    for label, g in fm:
        if label.startswith('(K0'):
            row = '| %s | %d | %d | — | %d |' % (label, sum(x['won'] for x in g.values()), sum(x['won'] for s, x in g.items() if not x['cell'].endswith('no_baneling')), sum(bool(x['windows']) for x in g.values()))
        else:
            cells = []
            rec = dict(label=label)
            for name in ('all', 'bane', 'triggered'):
                seeds = subset(k0[101], g, name)
                p = pair(k0[101], g, seeds)
                rec[name] = p
                cells.append('%d / %+d / %.4f%s' % (p['k1_wins'], p['net'], p['p'], '' if name != 'triggered' else '（%d 局）' % p['n']))
            out['fm'].append(rec)
            row = '| %s | %s | %s | %s | %d |' % (label, cells[0], cells[1], cells[2], sum(bool(x['windows']) for x in g.values()))
        L.append(row)
    # ---- BC warm start
    L += ['', '## 窗口 BC 热启动（g00 = S_bane_init，K1 + P0）', '']
    init = ROOT / 's_bane_init/eval_g00'
    if (init / 'summary.json').is_file() and 101 in k0:
        g = games(init)
        row = {name: pair(k0[101], g, subset(k0[101], g, name)) for name in ('all', 'bane', 'triggered')}
        out['init'] = row
        L += ['| 口径 | 局数 | K0 胜 | K1 胜 | 救 / 丢 / 净 | 精确 McNemar p |', '|---|---:|---:|---:|---|---:|']
        L += ['| %s | %d | %d | %d | %d / %d / %+d | %.4f |' % (label, row[name]['n'], row[name]['k0_wins'], row[name]['k1_wins'], row[name]['rescued'], row[name]['lost'], row[name]['net'], row[name]['p'])
              for name, label in (('all', '全部 600'), ('bane', '有爆虫 233'), ('triggered', '触发子集'))]
    # ---- arms
    nofm = games(ROOT / 'fm_k0_cond_nofm') if (ROOT / 'fm_k0_cond_nofm/summary.json').is_file() else None
    L += ['', '## 四个臂的 g06 / g12（K1 + P0）', '',
          '参照一：同种子 (K0, P0)（401/600）。参照二：“窗口内关 FM 的 K0”（`fm_k0_cond_nofm`，384/600）——K1 在窗口内同样不调用 FM，所以对它的配对才是“神经策略对规则动作”的干净比较。三个口径：全部 600 / 有爆虫 233 / 触发子集。', '',
          '| 臂 | 检查点 | 全部 600：胜（Wilson 95% CI） | 对 (K0, P0)：救 / 丢 / 净 / p | 有爆虫 233：胜 / 净 | 触发子集：胜 / 净 / p | 对窗口内关 FM 的 K0：救 / 丢 / 净 / p（触发子集 净） |',
          '|---|---|---|---|---|---|---|']
    out['arms'] = {}
    for arm, seed in ARMS.items():
        for gen in (6, 12):
            block = ROOT / arm / ('eval_g%02d' % gen)
            if not (block / 'summary.json').is_file() or seed not in k0:
                continue
            g = games(block)
            rec = {name: pair(k0[seed], g, subset(k0[seed], g, name)) for name in ('all', 'bane', 'triggered')}
            lo, hi = wilson(rec['all']['k1_wins'], rec['all']['n'])
            rec['wilson95'] = [lo, hi]
            out['arms']['%s_g%02d' % (arm, gen)] = rec
            if nofm:
                rec['vs_nofm'] = {name: pair(nofm, g, subset(nofm, g, name)) for name in ('all', 'bane', 'triggered')}
            a, b, t = rec['all'], rec['bane'], rec['triggered']
            n = (rec.get('vs_nofm') or {}).get('all')
            extra = '—' if not n else '%d / %d / %+d / %.4f（%+d）' % (n['rescued'], n['lost'], n['net'], n['p'], rec['vs_nofm']['triggered']['net'])
            L.append('| %s | g%02d | %d（%.1f%%，%.1f–%.1f） | %d / %d / %+d / %.4f | %d / %+d | %d / %+d / %.4f | %s |' % (
                arm, gen, a['k1_wins'], 100 * a['k1_wins'] / max(1, a['n']), 100 * lo, 100 * hi, a['rescued'], a['lost'], a['net'], a['p'], b['k1_wins'], b['net'], t['k1_wins'], t['net'], t['p'], extra))
    L.append('')
    (PARTS / 'l10_tables.json').write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')
    (PARTS / 'l10_tables.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('cards', 'prompts', 'tables'))
    a = parser.parse_args()
    sys.exit(dict(cards=cards, prompts=prompts, tables=tables)[a.command]())
