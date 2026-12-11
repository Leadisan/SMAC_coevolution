"""Produce the phase-local movement report from completed split aggregates."""
from collections import Counter
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text())


def ratio(c, n, d):
    return f'{c[n]}/{c[d]}'


def build():
    lines = ['# 首次改善路线上的追猎者行为', '',
             '每次调用只取移动前首次出现预测改善方向的那个决策。原地及四个合法候选在同一组可见敌人上比较，改善要求处于敌方武器覆盖内的数量严格下降。预测方向和下一帧实际暴露分别计数。[口径](PROTOCOL.md)', '']
    for split, title in [('development','开发'), ('fresh','独立')]:
        data = read(HERE/f'{split}_routes.json')
        lines.extend([f"## {title}集 · {data['scene_count']} 个独立场景", '',
                     '| 受伤时启动 P1 | 总调用 | 有改善路线时移动 | 有改善路线时移动且确认位移 | 有改善路线时选择改善方向 | 选中改善方向后确认暴露下降 | 无改善路线时移动/冷却决策 | 冻结动作差异/走位期冷却决策 |',
                     '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'])
        for arm,label in [('injured_parent','冻结父策略'),('injured_control','普通续训返回头（3 个种子合计）'),('injured_revised','反馈引导返回头（3 个种子合计）')]:
            c = Counter(data['by_group'][arm]['counts'])
            lower = 'calls_with_lower_route'
            entries = [label,str(c['invocations']),ratio(c,'first_lower_opportunity_move',lower),
                       ratio(c,'first_lower_opportunity_move_displaced',lower),
                       ratio(c,'first_lower_opportunity_chosen_lower',lower),
                       ratio(c,'first_lower_chosen_lower_observed_lower','first_lower_opportunity_chosen_lower')+f"（未知 {c['first_lower_chosen_lower_observed_unknown']}）",
                       ratio(c,'cold_move_on_no_improving','candidate_no_improving'),
                       ratio(c,'shadow_cold_mismatch','shadow_compared_cold')]
            lines.append('| '+' | '.join(entries)+' |')
        lines.extend(['','| 受伤时启动 P1 | 已实际位移且随后能攻击原目标的调用 | 其中明确回攻且冷却重置 | 无论动作、其中曾观察到冷却重置 | 含冷却移动的调用 / 总调用 | 路线未知 / 走位期冷却决策 |',
                      '| --- | ---: | ---: | ---: | ---: | ---: |'])
        for arm,label in [('injured_parent','冻结父策略'),('injured_control','普通续训返回头'),('injured_revised','反馈引导返回头')]:
            c=Counter(data['by_group'][arm]['counts'])
            entries=[label,str(c['eligible_after_displacement']),ratio(c,'reset_in_eligible_after_displacement','eligible_after_displacement'),
                     ratio(c,'any_reset_after_displacement','eligible_after_displacement'),
                     ratio(c,'moved_calls','invocations'),ratio(c,'candidate_unknown','pre_move_cold_decisions')]
            lines.append('| '+' | '.join(entries)+' |')
        lines.append('')
    lines.extend(['实际位移以移动命令之后一帧同一追猎者存活且位置改变为准。整局中无路可改善时可能仍有移动，评价没有要求它在这种情况下必须移动。统计单位是一次调用或一个冷却期决策，百分比区间按整局场景聚类；三组头种子共享同一父策略。按上层计划、训练种子、场景拆分的数值、区间与轨迹例证见 [开发集](development_routes.json) 和 [独立集](fresh_routes.json)。',''])
    (HERE/'REPORT.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    build()
