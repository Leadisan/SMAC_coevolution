"""Produce the companion mechanistic analysis from raw native comparison outputs."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def read(p):return json.loads((HERE/p).read_text())

def build():
    out=['# 追猎者走位后的同对象接回','',
         '同一次技能调用取第一次出现严格改善方向的决策。先辨认是否给原追猎者下达获接受的冷却移动、其坐标是否改变、两端可见敌人标签是否一致且实际覆盖人数是否下降。再追踪原调用后续各步，核对该追猎者是否能向原目标攻击，是否发出获接受的攻击并在下一观测出现自身冷却重置。局部联合达标要求上述位移、暴露下降和同调用原目标接回同时发生。没有后续机会、未见位移、下一帧原单位死亡及可见名单改变的调用均保留在首次机会总分母中。[实现](joint_outcomes.py)','']
    for split,n,caption in [('development',8,'开发'),('fresh',24,'独立确认')]:
        result=read(f'{split}_joint.json');states=read(f'{split}_common_state_choices.json')
        out.extend([f'## {caption}场景','',f'P1 共 {n} 个不同场景。父策略和人工规则各运行一局／场景。普通 PPO 和引导 PPO 各训练三个头，用相同开局重复评估。主要局部指标采用所有首次改善机会作分母。下表的随后可攻与显式接回在同一次调用内追踪，不要求此前实际暴露已下降。','',
            '| P1 策略 | 总调用 | 首次改善机会 | 确认位移且实际覆盖减少 | 随后原目标可攻 | 随后明确攻击原目标且重置 | 位移且覆盖减少后接回 |',
            '|---|---:|---:|---:|---:|---:|---:|'])
        info=result['plans']['injured']
        for kind,desc in [('parent','冻结原版'),('human','人工方向规则'),('control','普通 PPO'),('revised','反馈引导 PPO')]:
            g=info['counts'][kind]
            fields=('invocations','anchors','actual_safer','bound_return_opportunity','bound_reset','full_chain')
            out.append('| '+desc+' | '+' | '.join(str(g.get(k,0)) for k in fields)+' |')
        c=states['selected_lower'];m=states['opportunities']
        cv='、'.join(str(c.get('control_'+str(s),0)) for s in (171,172,173))
        rv='、'.join(str(c.get('revised_'+str(s),0)) for s in (171,172,173))
        ci=info['paired_differences']['revised_minus_control']['full_chain_per_anchors']
        f=lambda x:f'{x*100:+.1f}'
        out.extend(['',f'冻结原版的 P1 全部原生轨迹逐步重建，共 {states["native_decisions_verified"]} 决策，得到同一批 {m} 个调用首次改善机会。让每个候选的实际推理代码接收相同的动作前合法掩码、观测、循环记忆与四个方向标签。在这些状态上，原版选中改善方向 {c.get("parent",0)} 次，人工规则 {c.get("human",0)} 次；三个普通头为 {cv} 次，三个引导头为 {rv} 次。这个检验仅比较在同一批状态会选什么动作。[共同状态的完整动作]({split}_common_state_choices.json)','',
            f'引导头相对普通头的“位移且覆盖减少后接回”比例差为 {f(ci["estimate"])} 个百分点，固定头种子并按场景成组重采样的 95% 经验区间为 {f(ci["lower"])} 至 {f(ci["upper"])} 个百分点。两臂可能到达不同的后续处境。完整整局配对胜负及单独受伤、路线和返攻指标见主评估。[局部配对核验及分母]({split}_joint.json)',''])
    out.extend(['## 解释范围','','每个单独的即时暴露差都受对方走位影响；当两个分支从相同可见状态、合法掩码和控制器记忆第一次选择不同方向时，才把双方下一帧的实际覆盖直接配对。在两端都能用相同可见标签计数时比较哪个分支下一步被更少敌人覆盖；任一端无法辨认时记为未知。明确攻击后伴随冷却重置不能证明指定目标实际受到该发伤害。',''])
    (HERE/'OUTCOMES.md').write_text('\n'.join(out))
if __name__=='__main__':build()
