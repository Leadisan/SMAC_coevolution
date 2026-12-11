"""Work order #L-10: assemble the main report from what the steps wrote (so that a report exists even offline).

  l10_report.py            writes tz90_20261129/l10_report.md

The hand-written conclusions between the markers '<!-- l10 hand summary -->' and '<!-- l10 auto parts -->' are kept
(the last marker starts the auto parts); everything after it is regenerated: driver step table, the two hard gates,
the (K0, P0) / FM-decomposition / warm-start / arms tables, per-generation arm curves, capability-card index with the
emergent action proportions and the applicability verdicts, the prompt-pack index, the game ledger, the safety receipt.
"""
import json
import time
from pathlib import Path

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
S = TZ.parent / 'protoss95_glm_20261125'
STATE = TZ / 'scripts/l10_state'
PARTS = STATE / 'parts'
ROOT = S / 'rl_v4/runs/l10_bane_loop'
HAND, AUTO = '<!-- l10 hand summary -->', '<!-- l10 auto parts -->'
ARMS = ('s_bane_sparse_s101', 's_bane_sparse_s202', 's_bane_prob_s101', 's_bane_prob_s202')


def part(title, path, missing='（该步骤尚未产出）'):
    path = Path(path)
    if not path.is_file():
        return ['## %s' % title, '', missing, '']
    return ['## %s' % title, '', '来源：`%s`' % path, '', path.read_text().rstrip(), '']


def fmt(x, spec='%.4f'):
    return '—' if x is None else spec % x


def gates():
    L = ['## 两道硬门禁', '', '| 门禁 | 通过 | 局数 | 胜局 | 说明 |', '|---|---|---:|---:|---|']
    any_ = False
    for seed in (101, 202):
        path = PARTS / ('gate_history_s%d.json' % seed)
        if path.is_file():
            g = json.loads(path.read_text())
            any_ = True
            L.append('| (K0, P0) 对历史 BEST_Z_EXPERT（training_seed %d） | %s | %d / %d 核对 | %d（z_dev %d + z_dev2 %d） | 终局血量比对 %d 局、不一致 %d；%s |' % (
                seed, '是' if g['passed'] else '**否**', g['games'], g['checked'], g['wins'], g['z_dev_wins'], g['z_dev2_wins'], g['terminal_hp_compared'], g['terminal_hp_mismatches'], g['mismatches'][:1] or '无差异'))
    path = PARTS / 'gate_nointerference_init.json'
    if path.is_file():
        g = json.loads(path.read_text())
        any_ = True
        L.append('| S_bane_init（K1）在无爆虫局与 (K0, P0) 逐局零差异 | %s | %d 局中 %d 局无爆虫 | K1 全部 %d / 有爆虫 %d（K0 %d） | 被改写的种子 %s；无爆虫局打开的窗口数 %d |' % (
            '是' if g['passed'] else '**否**', g['compared'], g['no_baneling_games'], g['all_games_wins']['K1'], g['baneling_wins']['K1'], g['baneling_wins']['K0'], g['changed_seeds'][:5] or '无', g['windows_opened_in_no_baneling_games']))
    L.append('')
    return L if any_ else ['## 两道硬门禁', '', '（尚未产出）', '']


def curves():
    L = ['## 四个臂的逐代曲线（curve.jsonl）', '',
         '| 臂 | 代 | 开局 | 采样胜局 / 320 | 激活窗口数（有窗口的局数） | 采样秒 | 训练秒 | 受控单位决策 | approx_kl | per_unit_clip_fraction | 策略熵 | reward_hook_abs_sum | 告警 |',
         '|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|']
    any_ = False
    for arm in ARMS:
        path = ROOT / arm / 'curve.jsonl'
        if not path.is_file():
            continue
        any_ = True
        for row in map(json.loads, path.read_text().splitlines()):
            L.append('| %s | g%02d | %d..%d | %d | %d（%d） | %s | %s | %d | %s | %s | %s | %s | %s |' % (
                arm, row['gen'], row['first'], row['first'] + row['openings'] - 1, row['wins'], row['active_windows'], row['games_with_window'],
                fmt(row.get('sample_s'), '%.0f'), fmt(row.get('train_s'), '%.0f'), row.get('controlled_unit_decisions') or 0, fmt(row.get('approx_kl')), fmt(row.get('per_unit_clip_fraction')),
                fmt(row.get('entropy'), '%.3f'), fmt(row.get('reward_hook_abs_sum'), '%.4f'), '；'.join(row.get('warnings') or []) or '—'))
    L.append('')
    return L if any_ else L[:3] + ['（尚未产出）', '']


def cards_detail():
    path = PARTS / 'l10_cards.json'
    if not path.is_file():
        return ['## 能力卡核心发现', '', '（尚未产出）', '']
    data = json.loads(path.read_text())['cards']
    L = ['## 能力卡核心发现', '', '### 涌现动作比例（窗口内受控单位决策的动作分布）', '',
         '| 卡 | K0 / K1 | attack_bane | attack_other | away_move | lateral_move | toward_move | stop | 其他 |', '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    findings = ['', '### 适用表判定（共同首次入口分层；supported / negative / uncertain）与未知区', '', '| 卡 | supported | negative | uncertain | 未知区条目 | 交接与失败（K1） | 回归局数 |', '|---|---|---|---|---:|---|---:|']
    for name, c in sorted(data.items()):
        for side in ('K0', 'K1'):
            counts = ((c.get('tactical_effects') or {}).get(side) or {}).get('action_counts') or {}
            total = sum(counts.values()) or 1
            main = ('attack_bane', 'attack_other', 'away_move', 'lateral_move', 'toward_move', 'stop')
            other = total - sum(counts.get(k, 0) for k in main)
            L.append('| %s | %s | %s | %.1f%% |' % (name, side, ' | '.join('%.1f%%' % (100 * counts.get(k, 0) / total) for k in main), 100 * other / total))
        levels = {}
        for row in c.get('applicability') or []:
            levels[row.get('evidence_level')] = levels.get(row.get('evidence_level'), 0) + 1
        hand = (c.get('handover_and_failure') or {}).get('K1') or {}
        findings.append('| %s | %d | %d | %d | %d | 终止 %s；失败阶段代理 %s | %s |' % (
            name, levels.get('supported', 0), levels.get('negative', 0), levels.get('uncertain', 0), len(c.get('unknown_regions') or []),
            json.dumps(hand.get('termination_counts'), ensure_ascii=False), json.dumps(hand.get('failure_stage_proxies'), ensure_ascii=False)[:120], c.get('regressions')))
    return L + findings + ['']


def main():
    report = TZ / 'l10_report.md'
    head = ''
    if report.is_file():
        text = report.read_text()
        if HAND in text and AUTO in text:
            head = text[text.index(HAND):text.rindex(AUTO)]
    order = [step['name'] for step in json.loads((TZ / 'scripts/l10_plan.json').read_text())]
    markers = {path.stem: json.loads(path.read_text()) for path in (STATE / 'steps').glob('*.json')}
    steps = []
    for name in order + sorted(set(markers) - set(order)):
        s = markers.get(name, dict(name=name, status='pending'))
        steps.append('| %s | %s | %s | %s |' % (name, s.get('status'), ('%.0f s' % s['seconds']) if s.get('seconds') is not None else '—', str(s.get('reason') or s.get('note') or '').replace('|', '/')))
    body = [AUTO, '', '# 附：分阶段结果与核查（l10_report.py 自动汇总，%s）' % time.strftime('%F %T'), '',
            '## 驱动步骤状态', '', '| 步骤 | 状态 | 用时 | 备注 |', '|---|---|---:|---|'] + steps + ['']
    body += gates()
    body += part('(K0, P0) 基准、FM 分解、热启动与四臂评估表', PARTS / 'l10_tables.md')
    body += curves()
    body += part('能力卡索引与核验', PARTS / 'l10_cards_index.md')
    body += cards_detail()
    body += part('提示包索引与配对核验', PARTS / 'l10_prompts_index.md')
    body += part('SC2 对局预算账本', STATE / 'l10_ledger.md')
    body += part('终局安全核查回执', STATE / 'l10_final_check.md')
    hand = head or HAND + '\n（一页结论尚未人工撰写；见下方各阶段的自动汇总。）\n'
    report.write_text(hand + '\n' + '\n'.join(body) + '\n')
    print('report written: %s (%d lines)' % (report, report.read_text().count('\n')))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
