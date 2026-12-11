"""Write the prospective paired-game results together with observable execution."""
from collections import Counter
import json
import os
from pathlib import Path
from statistics import median
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
NAMES={'control':'原令','near_now':'最近帮手立即动','near_wait':'最近帮手晚一拍','backup_now':'第二帮手立即动','backup_wait':'第二帮手晚一拍','learned':'条件树'}
def read(name):
    return json.loads((HERE/name).read_text())
def replay(path):
    return os.path.relpath((ROOT/path).with_name('episode.SC2Replay'),HERE)
def main():
    p=read('protocol.json');development=read('training_result.json');matrix=read('matrix.json')
    val=read('validation_result.json');fresh=read('validation_games.json')
    lines=['# 神族首次受压时的提前补位','','在我方五人均存活时，若至少两名可见敌人的武器范围覆盖同一队员，且其他四人均无法在当前一拍就绪并合法还击其中任何一人，则固定受压者与一名可见威胁。对其他队员到达该威胁射程的时间排序，分别试第一人或第二人。只允许一名队员本拍移动，或先执行一拍原规则再重新核对同一受压者、威胁与队友。其余单位和后续对局由原部署处理。敌方冷却和命令不进入判断。','','## 本轮找到了多少以前没有机会的败局','',
        f"282 个原自然开发开局中的 {p['training_opportunities']} 个出现上述机会。同步纳入的原胜、负、平局分别为 {p['development_outcomes'].get('win',0)}、{p['development_outcomes'].get('loss',0)}、{p['development_outcomes'].get('draw',0)}。上轮残局条件未覆盖的24个原败局中，有 {p['uncovered_24_with_opportunity']} 个出现前排受压机会，{p['uncover_24_actionable']} 个至少能改一条命令，{len(development['recovered_uncovered_24'])} 个至少一支翻胜。归档原始开发开局与历史留出首帧重复的一局只作复演审计，排除于拟合之外。",
        f"从自然开局完成了 {p['physical']} 个能产生实际分歧的干预分支和 {p['controls']} 个原规则复演。每支检查原生初始摘要，并逐拍对齐至首次改令，核对移动方向和执行者。",'',
        '| 固定做法 | 拟合机会原胜／新胜 | 原未胜→胜／原胜→未胜 | 真实改令局 |','|---|---:|---:|---:|']
    for a,m in development['scores'].items():
        changed=sum(a in r['branches'] for r in matrix if r['seed']!=271200033)
        lines.append(f"| {NAMES[a]} | {m['baseline_wins']}／{m['wins']} | {m['rescue']}／{m['cost']} | {changed} |")
    tr=development['tree_fit'];o=development['oof']
    lines.extend(['',f"浅树拟合 {tr['n']} 局，原 {tr['baseline_wins']} 胜、新 {tr['wins']} 胜。按开发来源整组留出时为原 {o['baseline_wins']} 胜、新 {o['wins']} 胜。"])
    for a in ['near_wait','backup_wait']:
        subset=[r['trials'][a]['local'][1] for r in matrix if a in r['trials']]
        move=[x['helper_advance_during_bound_action'] for x in subset if x['helper_advance_during_bound_action'] is not None]
        if subset:
            lines.extend(['', f"{NAMES[a]}的 {len(subset)} 个实际干预中，有 {sum(x['fire_under_first_command'] for x in subset)} 个帮手在等待的原规则一拍真的开了火。补位拍相对绑定敌人原位置的前进距离中位数 {median(move):.2f} 个地图单位。" if move else f"{NAMES[a]}有 {len(subset)} 个实际干预。"])
    lines.extend(['','## 三组全新自然开局','','| 部署 | 各组原胜／新胜，共40局一组 | 新胜／120 | 挽回／丢胜 | 机会／实际改令 | 配对检验 p |','|---|---|---:|---:|---:|---:|'])
    for a in ('learned',development['static']):
        g=val[a];m=g['all'];sub='、'.join(f"{g[s]['baseline_wins']}/{g[s]['wins']}" for s in ('valid1','valid2','valid3'))
        lines.append(f"| {NAMES[a]} | {sub} | {m['wins']}/120 | {m['rescue']}／{m['cost']} | {m['opportunities']}／{m['changed']} | {m['exact_p']:.3g} |")
    m=val['learned']['all']
    lines.extend(['',f"120 局有 {val['distinct']} 个不同的原生首帧，和历史或上一批验证重复 {len(val['initial_overlap'])} 个。"+('条件树在本轮有配对优势，仍待正式验收。' if m['exact_p']<.05 and m['wins']>m['baseline_wins'] else '新自然开局未确认整局改善，继续保留原部署。'),'',
                  '## 原版与新树的逐局胜负分歧','','| 新验证种子 | 步号、谁受压、哪一名敌人 | 计划 | 实际改令 | 原／新结局 | 游戏录像 |','|---|---|---|---|---|---|'])
    for r in fresh:
        a=r['arms']['learned'];b=r['anchor']
        if a['outcome']==r['outcome']:continue
        lines.append(f"| {r['seed']} | 第{b['step']}拍，{b['subject']} 受 {b['target']} 等覆盖 | {NAMES[a['selected']]} | {a['difference']} | {r['outcome']}／{a['outcome']} | [原]({replay(r['path'])}) · [新]({replay(a['path'])}) |")
    lines.extend(['','[公开条件树](tree.json) · [全部原生分支、受压者与冷却证据](matrix.json) · [所有独立对局](validation_games.json)'])
    (HERE/'前排首次受压时的接应复验.md').write_text('\n'.join(lines)+'\n')
