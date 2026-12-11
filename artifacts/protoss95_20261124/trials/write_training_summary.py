"""Refresh the readable developmental evidence as paired jobs finish."""
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent;R=HERE/'reports'
def get(name):
    p=R/name
    return json.loads(p.read_text()) if p.exists() else None
def main():
    c=get('expanded600_failures.json');x=get('validbig_cross.json');d=get('validbig1_dispatch_216.json');m=get('timing_retry96.json');b=get('hardmenu.json');a=get('acquire_opening.json');tim=get('acquire_timing.json');new=get('valid600_cross.json')
    txt=['# 神族 5v5 · 开发轨迹、技能调度和扩大复测','',
         '开发训练覆盖九个种子批次、600 个不同的自然开局。各部署在同一开局面对相同对手，平局计入分母。正式目标为另外三个种子批次共 300 局至少 285 胜。','',
         '## 600 局里还有哪些失败','',
         '| 部署 | 整局胜场 |','|---|---:|']
    for k,v in c['wins'].items():
        name={'shot_history_safe':'由公开血盾变化估计敌方开火时机，并提高改令门槛','forward_model':'四拍前推','screen_orbit':'前排绕行','giant_cover_switch':'原部署'}[k]
        txt.append(f'| {name} | {v}/600 |')
    txt+=['',f'以公开伤害计时的部署仍有 {c["clock_nonwins"]} 个未胜开局。其他三个核心部署在其中 {c["rescued_by_any_core"]} 局至少有过一次取胜。余下 {c["all_core_nonwins"]} 个四法皆败开局中，17 个为无巨像且至少有三只追猎者，11 个分散出生，6 个聚集出生。39/73 个计时部署未胜局已击倒四敌；四法皆败子组只有 8/27 个达到这一阶段。每个未胜局都配有相似原生胜局、首损和后续减员前命令、射手冷却、可见敌方覆盖、可接火队友与录像。[逐局开发复盘](expanded600_failures.json)','']
    if x:
        txt+=['## 独立 144 局的上下层交叉','',
              '| 调度 | 原四拍执行库 | 计时执行库 |','|---|---:|---:|',
              f'| 原调用规则 | {x["arm_wins"]["p0k0"]}/144 | {x["arm_wins"]["p0k1"]}/144 |',
              f'| 216 开局学出的调用条件 | {x["arm_wins"]["p1k0"]}/144 | {x["arm_wins"]["p1k1"]}/144 |',
              '', '更换底层后，新调度相对原调度的收益额外减少 2 局。按整局分组自助抽样，交互差异的 95% 区间为 −6.25 至 +3.47 个百分点。另一棵允许多个技能先后提出动作的树赢 128/144，原部署 124/144，救回 12 局、失去 8 局。此批候选没有达到 133/144 的正式提名线。[四格逐局交叉](validbig_cross.json) · [多技能树逐局对照](validbig1_dispatch_216.json)','']
    if m:
        txt+=['## 调用后何时重新判断','',f'96 个成对开发开局的原生结果为 {dict(m["totals"])}。允许晚两拍重审、或仅执行三拍即交回的首次不同命令均已逐拍核对。[时机反事实](timing_retry96.json)','']
    if b:txt+=['## 四法皆败的专项再探索','',f'27 个四法皆败开局按原生阵容和位置匹配到 {b["groups"]["matched_win"]} 个不同的实际胜局。五种备选技能让其中 {len(b["rescued_at_least_once"])} 个败局首次出现胜分支。该数描述开发覆盖；选择过程包含难例富集。[逐开局及反例](hardmenu.json)','']
    if a:
        txt+=['## 初次锁定前的单拍错位','',
              '| 方案 | 胜场／适用机会 | 真实改令 | 救回 | 失去 |','|---|---:|---:|---:|---:|']
        for k,v in a['results'].items():txt.append(f'| {k} | {v["wins"]}/{v["n"]} | {v["changed"]} | {v["rescue"]} | {v["lost"]} |')
        txt+=['','三种方案均在开局第一拍选择，另一拍起交回原部署。选入条件只取初始我方阵容、队形和可见敌人数。预计敌人锁定不等同于原生实际攻击指令，机制由离线原生回放另外验证。[单拍方案轨迹](acquire_opening.json)','']
    if tim:txt+=[f'绑定相同的人和方向，立即执行得 {tim["totals"]["immediate"]} 胜、晚一拍 {tim["totals"]["delayed"]} 胜；原部署 {tim["totals"]["base"]} 胜。[延迟对照](acquire_timing.json)','']
    if new:txt+=['## 600 开局拟合后的全新筛验','',f'同一 144 局的旧调度、学习调度与两套可互换库的结果为 {new["arm_wins"]}。[完整交叉](valid600_cross.json)','']
    (R/'600个开发开局与新调度筛验.md').write_text('\n'.join(txt)+'\n')
if __name__=='__main__':main()
