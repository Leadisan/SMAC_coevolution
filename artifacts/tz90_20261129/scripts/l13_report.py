"""Work order #L-12: assemble the main report (hand-written conclusions between the two markers are kept)."""
import json, time
from pathlib import Path

TZ = Path('/home/ubuntu/yunpan/RSI-STAR/artifacts/tz90_20261129')
STATE = TZ / 'scripts/l13_state'
HAND, AUTO = '<!-- l13 hand summary -->', '<!-- l13 auto parts -->'


def part(title, path, missing='（该步骤尚未产出）'):
    path = Path(path)
    return ['## %s' % title, '', missing, ''] if not path.is_file() else ['## %s' % title, '', '来源：`%s`' % path, '', path.read_text().rstrip(), '']


def main():
    report = TZ / 'l13_push_report.md'
    head = ''
    if report.is_file() and HAND in report.read_text() and AUTO in report.read_text():
        text = report.read_text(); head = text[text.index(HAND):text.rindex(AUTO)]
    order = [s['name'] for s in json.loads((TZ / 'scripts/l13_plan.json').read_text())]
    markers = {p.stem: json.loads(p.read_text()) for p in (STATE / 'steps').glob('*.json')}
    rows = ['| %s | %s | %s | %s |' % (n, (markers.get(n) or {}).get('status', 'pending'), ('%.0f s' % markers[n]['seconds']) if (markers.get(n) or {}).get('seconds') is not None else '—', str((markers.get(n) or {}).get('reason') or '')) for n in order + sorted(set(markers) - set(order))]
    gates = [json.loads((STATE / ('gate%d.json' % n)).read_text()) for n in (1, 2, 3) if (STATE / ('gate%d.json' % n)).is_file()]
    body = [AUTO, '', '# 附：自动汇总（l13_report.py，%s）' % time.strftime('%F %T'), '', '## 驱动步骤状态', '', '| 步骤 | 状态 | 用时 | 备注 |', '|---|---|---:|---|'] + rows + ['']
    body += part('阶段 1 神族：nat1[0:1000] 四格与 sh1[0:600]', STATE / 'parts/l13_protoss.md')
    body += part('阶段 2 虫族：z_dev12 四点爬升与逐代诊断', STATE / 'parts/l13_zerg.md')
    gates = [json.loads((STATE / ('gate%d.json' % n)).read_text()) for n in (1, 2) if (STATE / ('gate%d.json' % n)).is_file()]
    body += ['## 阶段 3 门槛（预先写死的规则，脚本自动判定）', '', '```', json.dumps(gates, ensure_ascii=False, indent=1), '```', '']
    report.write_text(head + '\n' + '\n'.join(body) + '\n')
    print('report written: %s (%d lines)' % (report, report.read_text().count('\n')))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
