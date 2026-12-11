"""Work order #L-9: assemble the main report from the parts the steps wrote (so that the report exists even offline).

  l9_report.py            writes tz90_20261129/l9_report.md

The one-page conclusions of the hand-written summary are kept when the file already starts with the marker line
'<!-- l9 hand summary -->' (the agent writes that part when it is online); everything after the marker
'<!-- l9 auto parts -->' is regenerated here: phase A audit, phase B tables, phase C diagnostics, phase D audit,
the game ledger and the wrap-up safety receipt, plus the step status table of the driver.
"""
import json
import time
from pathlib import Path

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
STATE = TZ / 'scripts/l9_state'
HAND, AUTO = '<!-- l9 hand summary -->', '<!-- l9 auto parts -->'


def part(title, path, missing='（该步骤尚未产出）'):
    path = Path(path)
    if not path.is_file():
        return ['## %s' % title, '', missing, '']
    return ['## %s' % title, '', '来源：`%s`' % path, '', path.read_text().rstrip(), '']


def main():
    report = TZ / 'l9_report.md'
    head = ''
    if report.is_file():
        text = report.read_text()
        if HAND in text and AUTO in text:
            head = text[text.index(HAND):text.rindex(AUTO)]      # the last marker starts the auto parts
    steps = []
    order = [step['name'] for step in json.loads((TZ / 'scripts/l9_plan.json').read_text())]
    markers = {path.stem: json.loads(path.read_text()) for path in (STATE / 'steps').glob('*.json')}
    for name in order + sorted(set(markers) - set(order)):
        s = markers.get(name, dict(name=name, status='pending'))
        note = s.get('reason') or s.get('note') or ''
        steps.append('| %s | %s | %s | %s |' % (name, s.get('status'), ('%.0f s' % s['seconds']) if s.get('seconds') is not None else '—', str(note).replace('|', '/')))
    body = [AUTO, '', '# 附：分阶段结果与核查（l9_report.py 自动汇总，%s）' % time.strftime('%F %T'), '',
            '## 驱动步骤状态', '', '| 步骤 | 状态 | 用时 | 备注 |', '|---|---|---:|---|'] + steps + ['']
    for title, path in (('阶段 A：虫族爆虫局逐拍失败审计', TZ / 'l9_zerg_bane_gap_audit.md'),
                        ('阶段 B1：神族巨像格加权 BC（nat1 1,000 局配对表）', STATE / 'parts/b1_nat1_table.md'),
                        ('阶段 B2：虫族胜局过滤 BC 两臂（600 局四格配对表）', STATE / 'parts/b2_zerg_table.md'),
                        ('阶段 C：G-8 Round 1 评估表与纯行为诊断', TZ / 'logs/l9_round1_diagnostics.md'),
                        ('阶段 D：人族 90% 缺口体检', TZ / 'l9_terran_medivac_gap_audit.md'),
                        ('SC2 对局预算账本', STATE / 'l9_ledger.md'),
                        ('终局安全核查回执', STATE / 'l9_final_check.md')):
        body += part(title, path)
    hand = head or HAND + '\n（一页结论尚未人工撰写；见下方各阶段的自动汇总。）\n'
    report.write_text(hand + '\n' + '\n'.join(body) + '\n')
    print('report written: %s (%d lines)' % (report, report.read_text().count('\n')))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
