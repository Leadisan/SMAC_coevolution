"""Render the three-race study from completed, audited paired experiments."""
import json
from pathlib import Path
from datetime import datetime
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def summary():
    labels={'P1':('神族','四人残局接替','协同攻击＋巨像射程边缘停驻'),
            'P2':('神族','四人残局接替','加入三追猎者展开射击位置'),
            'P3':('神族','四人残局接替','按首个真实机会释放受击者掩护'),
            'T1':('人族','原人族技能库','开局队形调度'),
            'T2':('人族','原人族技能库','加入支援和受威胁者保护'),
            'T3':('人族','原人族技能库','按队形和医疗机选择四种部署'),
            'Z1':('虫族','原虫族技能库','按队形集结或保持刺蛇火力'),
            'Z2':('虫族','第一轮部署','四拍前推评估，最多改一只单位'),
            'Z3':('虫族','第二轮前推部署','拦截敌爆虫或由刺蛇远射'),
            'Z4':('虫族','第三轮拦截部署','仅在分散出生时改选集结点'),
            'Z4_secondary':('虫族','同一批第三轮部署','预定次要对照，完整侧翼计划'),
            'Z4_R2_primary':('虫族','同一批第二轮前推部署','第四轮主方案'),
            'Z4_R2_secondary':('虫族','同一批第二轮前推部署','第四轮次要方案')}
    q=HERE/'specialist/primary_H3.json'
    if q.exists() and read(q)['arm'] in ('covered_blend','giant_cover_switch'):
        labels['P3']=('神族','四人残局接替','协同攻击、巨像停驻与受击者掩护')
    out=['# 星际争霸 II 三族 5v5 训练与独立复测','',
         '**神族 261/300（87.0%），人族 263/300（87.7%），均达到预先设定的胜率点估计目标。** 神族使用含巨像时才启用的支援组合，人族根据出生间距和有无医疗机选择四种部署。虫族保留四拍前推控制器，后续两轮没有证实新方案有可复现的整局增益。','',
         '共 10 组各 300 个的原生随机开局，正式评估执行 6,600 次完整比赛。每行在指定面板的同一批 300 个开局上比较两个版本。每个开局分别运行两套冻结控制器，核对场景、随机种子、初始状态、轨迹及回放。胜率按 300 局计算，平局计入分母。点估计严格超过 85% 需要至少 256 胜。区间为候选胜率的 Wilson 95% 区间。挽回指同一开局由未胜变胜，丢胜指由胜变未胜。','',
         '| 种族 | 面板及原始审计 | 对照 → 候选 | 对照胜 | 候选胜 | 胜率（95% 区间） | 挽回 / 丢胜 | 配对检验 p |',
         '|---|---|---|---:|---:|---:|---:|---:|']
    for k,(race,b,a) in labels.items():
        path=HERE/'audited'/(k+'.json')
        if not path.is_file():continue
        j=read(path);lo,hi=j['wilson95'];out.append(f"| {race} | [{k}](audited/{k}.json) | {b} → {a} | {j['base'].get('win',0)} | {j['candidate'].get('win',0)} | {j['candidate_rate']:.1%}（{lo:.1%}–{hi:.1%}） | {j['gained']} / {j['lost']} | {j['paired_p_two_sided']:.3g} |")
    out.extend(['','校正与复用：最后四行来自同一批 300 个虫族开局，四个冻结方案各实际运行 300 局。表内 p 为未校正的双侧精确配对检验；预定主、次方案对第三轮部署和对第二轮参照，分别按两项比较做 Holm 校正。'])
    notes=HERE/'study_notes_zh.md'
    if notes.exists():out.extend(['',notes.read_text().strip()])
    (HERE/'三族5v5训练与独立复测.md').write_text('\n'.join(out)+'\n')
if __name__=='__main__':summary()
