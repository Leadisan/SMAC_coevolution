"""Render all nonwins from the sealed official panel for inspection only."""
import json
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
READ=lambda p:json.loads(p.read_text())
def cmd(a):
    return {0:'无动作',1:'停',2:'北',3:'南',4:'东',5:'西'}.get(a,'攻e'+str(a-6))
def row(r):
    event=r['first_command_change'];duel=r['one_ally_one_visible_enemy']
    if event:
        change='第'+str(event['step'])+'拍 '+ '、'.join(f"{e['actor']} {cmd(e['old'])}→{cmd(e['new'])}" for e in event['orders'])
    else:change='全局相同'
    status='负' if r['outcome']=='loss' else '平'
    compare='胜' if r['old']=='win' else '负' if r['old']=='loss' else '平'
    stage=r['stage'][-1]+' / '+str(r['scene']).zfill(3)
    msg='—' if not duel else f"{duel['step']}拍，{duel['actor']}{duel['own_hp_shield']:.0f} 对 {duel['visible_foe']}{duel['visible_foe_hp_shield']:.0f}"
    link='[轨迹](../'+r['public_trace']+') · [重放](../'+r['replay']+')'
    return f"| {stage} | {compare}→{status} | {change} | {r['dead_enemies']} / {r['final_steps']} | {msg} | {link} |"
def main():
    out=HERE/'reports';data=READ(out/'official_round2_failures.json');short=READ(out/'official_round2.json')
    results=short['total'];our=data['forward_model'];old=data['giant_cover_switch']
    lines=['# 神族四拍预测技能首次正式确认','',
        f"300个独立自然开局，按3个随机种子组各100局复演。原部署赢{results['basewins']}局，四拍预测候选赢{results['newwins']}局（{results['newwins']/3:.2f}%）。{results['gains']}局由负转胜，{results['lost']}局由胜转负，距离285胜还差{285-results['newwins']}局。候选胜率的Wilson 95%区间为84.21%至91.49%。",
        '','| 随机种子组 | 原部署胜 | 四拍预测胜 | 挽回 | 丢胜 |','|---|---:|---:|---:|---:|']
    for s,d in short['splits'].items():
        lines.append(f"| {s[-1]} | {d['basewins']} | {d['newwins']} | {d['gains']} | {d['lost']} |")
    lines+=['','## 34场败局与1场平局','',
        '其中21场击杀4名敌人，11场击杀3名敌人，1场击杀2人，1场击杀1人，1场双方全部阵亡判平。22场曾同时出现仅1名我方存活、仅1名敌人可见。敌人可能仍在视野之外。表中血盾是该窗口出现时的生命与护盾之和，敌方击杀取自终局事件。首个不同命令标记同一前缀的实际分岔。该方案之后仍会继续决策，单拍贡献需要另做只改该拍的开发复演。',
        '','| 组 / 局 | 原→新 | 首个不同命令 | 杀敌 / 总拍 | 首次单人对单可见敌 | 文件 |',
        '|---|---|---|---:|---|---|']
    lines.extend(row(r) for r in our['rows'])
    lines+=['','[全部配对结果与首分歧](test1_forward_model.json) · [原部署与候选全部未胜逐局记录](official_round2_failures.json) · [正式统计](official_round2.json)']
    p=out/'正式300局与全部未胜复盘.md';p.write_text('\n'.join(lines)+'\n')
    for r in our['rows']:
        assert all((HERE/r[k]).is_file() for k in ('replay','public_trace'))
    assert len(our['rows'])==35
if __name__=='__main__':main()
