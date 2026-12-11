"""Work order #L-11: assemble the main report from what the steps wrote (so that a report exists even offline).

  l11_report.py            writes tz90_20261129/l11_terran_report.md

The hand-written conclusions between '<!-- l11 hand summary -->' and '<!-- l11 auto parts -->' are kept (the last
marker starts the auto parts); everything after it is regenerated: driver step table, phase-A gate, the phase-B and
phase-C diagnostic tables, the phase-C decision and the frozen-winner selection, the t_val confirmation table, the
game ledger and the safety receipt.
"""
import json
import time
from pathlib import Path

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
STATE = TZ / 'scripts/l11_state'
PARTS = STATE / 'parts'
HAND, AUTO = '<!-- l11 hand summary -->', '<!-- l11 auto parts -->'


def part(title, path, missing='（该步骤尚未产出）'):
    path = Path(path)
    if not path.is_file():
        return ['## %s' % title, '', missing, '']
    return ['## %s' % title, '', '来源：`%s`' % path, '', path.read_text().rstrip(), '']


def gate_a():
    path = PARTS / 'gate_a.json'
    if not path.is_file():
        return ['## 阶段 A：只读核验与全关 0-diff 门禁', '', '（尚未产出）', '']
    g = json.loads(path.read_text())
    base = json.loads((STATE / 'baseline.json').read_text()) if (STATE / 'baseline.json').is_file() else {}
    L = ['## 阶段 A：只读核验与全关 0-diff 门禁', '',
         '只读核验（`l11_state/baseline.json`）：`DELIVERY_G10.json` 登记的 %s 个文件 SHA-256 %s；66 个受保护源码 %s；G-10 登记的 %s 个额外文件 %s。没有运行 `test_terran_v3.py`。' % (
             base.get('g10_receipt_files'), '全部一致' if not base.get('g10_receipt_mismatch') else '**不一致：%s**' % base['g10_receipt_mismatch'],
             '全部未变' if not base.get('protected_mismatch') else '**变了：%s**' % base['protected_mismatch'], base.get('extra_checked'),
             '全部未变' if not base.get('extra_mismatch') else '**变了：%s**' % base['extra_mismatch']), '',
         '| 门禁 | 通过 | 局数 | 救 | 丢 | 逐指令一致 | 问题 |', '|---|---|---:|---:|---:|---:|---|',
         '| `t_v3:`（全关）对 `t_v2_conf_nofm`，t_dev 前 20 局（胜负、步数、双方终局血量与存活数；并与 L-9 的基线轨迹逐拍比对指令） | %s | %d | %d | %d | %d | %s |' % (
             '是' if g['passed'] else '**否**', g['games'], g['rescued'], g['lost'], g['action_identical'], g['problems'][:2] or '无'), '']
    return L


def decision():
    L = ['## 阶段 C：按规则派生的组合臂与冻结选择', '']
    if (STATE / 'phase_c.json').is_file():
        d = json.loads((STATE / 'phase_c.json').read_text())
        L += ['四个单因素在 600 局上的净收益：%s。净收益为正的：%s。' % ('，'.join('%s %+d' % kv for kv in d['single_factor_net'].items()), d['positive_factors'] or '无'), '',
              '| 加跑的臂 | 策略 | 依据 |', '|---|---|---|']
        L += ['| %s | `%s` | %s |' % (a['tag'], a['arm'], a['why']) for a in d['arms']] or ['| （无） | | |']
        L += [x for x in d['skipped']] + ['']
    if (STATE / 'frozen_winner.json').is_file():
        w = json.loads((STATE / 'frozen_winner.json').read_text())
        if w.get('winner'):
            L += ['**冻结的唯一胜出配置 `BEST_T_V3`：`%s`（`%s`，开发集 600 局 %d 胜，Wilson 95%% CI %.1f–%.1f；医疗艇镜像 %d/237）。**' % (
                w['winner']['arm'], w['winner']['tag'], w['winner']['wins'], 100 * w['winner']['wilson95'][0], 100 * w['winner']['wilson95'][1], w['winner']['medivac_wins']), '']
        else:
            L += ['**无胜出候选：没有任何臂在开发集 600 局上严格高于 530，按规则不进入阶段 D，`t_val` 不被触碰。**', '']
        L += ['| 排名 | 臂 | 600 局胜局 | 医疗艇镜像胜局 | 净差 | p | 开关数 |', '|---:|---|---:|---:|---:|---:|---:|']
        L += ['| %d | %s | %d | %d | %+d | %.4f | %d |' % (i + 1, r['tag'], r['wins'], r['medivac_wins'], r['net'], r['p'], r['switches']) for i, r in enumerate(w['ranking'])] or ['| （没有通过零干扰校验的臂） | | | | | | |']
        if w['not_eligible']:
            L += ['', '未通过无医疗艇零干扰校验的臂：%s' % [r['tag'] for r in w['not_eligible']]]
        L.append('')
    return L


def main():
    report = TZ / 'l11_terran_report.md'
    head = ''
    if report.is_file():
        text = report.read_text()
        if HAND in text and AUTO in text:
            head = text[text.index(HAND):text.rindex(AUTO)]
    order = [step['name'] for step in json.loads((TZ / 'scripts/l11_plan.json').read_text())]
    markers = {path.stem: json.loads(path.read_text()) for path in (STATE / 'steps').glob('*.json')}
    steps = []
    for name in order + sorted(set(markers) - set(order)):
        s = markers.get(name, dict(name=name, status='pending'))
        steps.append('| %s | %s | %s | %s |' % (name, s.get('status'), ('%.0f s' % s['seconds']) if s.get('seconds') is not None else '—', str(s.get('reason') or s.get('note') or '').replace('|', '/')))
    body = [AUTO, '', '# 附：分阶段结果与核查（l11_report.py 自动汇总，%s）' % time.strftime('%F %T'), '',
            '## 驱动步骤状态', '', '| 步骤 | 状态 | 用时 | 备注 |', '|---|---|---:|---|'] + steps + ['']
    body += gate_a()
    body += part('阶段 B：六个臂在开发集 600 局上的诊断', PARTS / 'b_tables.md')
    body += decision()
    body += part('阶段 C：组合臂在开发集 600 局上的诊断', PARTS / 'c_tables.md')
    body += part('阶段 D：t_val 600 局一次性独立确认', PARTS / 'val_table.md', '（未执行：没有冻结的胜出配置）')
    body += part('SC2 对局预算账本', STATE / 'l11_ledger.md')
    body += part('终局安全核查回执', STATE / 'l11_final_check.md')
    hand = head or HAND + '\n（一页结论尚未人工撰写；见下方各阶段的自动汇总。）\n'
    report.write_text(hand + '\n' + '\n'.join(body) + '\n')
    print('report written: %s (%d lines)' % (report, report.read_text().count('\n')))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
