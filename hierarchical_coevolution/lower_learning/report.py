"""Render a completed independently audited lower-learning pilot; never rerun it."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .audit import read, require, sha


def pct(value):
    return f"{100*value:.2f}%"


def interval(values, *, points=False):
    suffix = " 个百分点" if points else "%"
    return f"[{100*values[0]:.2f}, {100*values[1]:.2f}]" + suffix


def checked_audit(path):
    data = read(path)
    require(data["status"] == "complete", "report requires complete successful final audit")
    require(data["training_environment_steps"] == 6144 and data["total_evaluation_games"] == 112
            and data["unique_evaluation_scenarios"] == 16, "report requires the whole preregistered matrix")
    require(data["audit_source_sha256"] == sha(Path(__file__).with_name("audit.py")), "auditor source changed after audit")
    for name, digest in data["artifact_sha256"].items():
        require(Path(name).is_file() and sha(name) == digest, "audited artifact changed or missing: " + name)
    return data


def render(data, audit_path):
    study = Path(data["study"])
    evaluation, paired = data["evaluation"], data["paired_guided_minus_none"]
    mean = data["mean_guided_minus_none"]
    action_diagnostics = data["paired_training_action_diagnostic"]
    identical_batches = sum(row["identical_collection"] for row in action_diagnostics)
    changed_training_actions = sum(row["different_joint_actions"] for row in action_diagnostics)
    exploration_observation = ("已有不同的参数更新，尚不能声称 LLM 引导改变了实际训练探索轨迹。"
                               if changed_training_actions == 0 else
                               "动作差异只描述本轮训练采样行为，仍需由独立对战评价其收益。")
    observation = "平均胜率更高" if mean > 0 else "平均胜率更低" if mean < 0 else "平均胜率相同"
    lines = ["# 底层技能学习与 LLM 奖励引导：首轮对照结果", "",
             f"本轮完成真实 SC2 训练与独立确认评价：6 组训练共 6144 个环境步，7 组策略共 112 场完整对战。LLM 辅助奖励组相对零辅助奖励组{observation}，三个训练种子的平均差为 **{100*mean:+.2f} 个百分点**。这是短预算启动实验，不能据此判断训练收敛或跨地图算法优越性。", "",
             "## 实际进行了什么", "",
             "已有规则控制器继续承担常规对战。满足共同启动条件时，每局至多调用一次最长 8 步的‘低血量单位撤离、其余单位掩护’选项；选项内共享神经 actor 直接输出 SMAC 离散原始动作。选项结束后交回规则控制器。", "",
             "两组共享角色、目标绑定、输入、起止条件、网络、初始参数、场景序列、环境交互预算和 PPO 设置。none 只使用环境奖励；guided 加入 LLM 在研究者预先实现的三项奖励模板中选择的权重。LLM 没有编写新行为代码，也没有生成或修改共同任务结构。", "",
             "训练采用共享 actor、集中式 critic 的最小 PPO 实现，独立导出可执行 checkpoint 和 NumPy 推理权重；并非官方 MAPPO 复现。训练目标只覆盖该有限选项内的回报，最终比较依据完整对战胜负。", "",
             "## 主要比较：guided − none", "",
             "| 训练种子 | none 胜局 / 16 | guided 胜局 / 16 | 新增胜 / 丢失胜 | 胜率差 | 配对差保守 95% 区间 |",
             "| --- | --- | --- | --- | --- | --- |"]
    for seed, comparison in paired.items():
        left,right = evaluation[f"{seed}/none"],evaluation[f"{seed}/guided"]
        lines.append(f"| {seed} | {left['wins']}/16（{pct(left['win_rate'])}） | {right['wins']}/16（{pct(right['win_rate'])}） | {comparison['gains']} / {comparison['losses']} | {100*comparison['win_rate_difference']:+.2f} 个百分点 | {interval(comparison['paired_difference_95_conservative_interval'],points=True)} |")
    mean_none = sum(evaluation[f"{s}/none"]["win_rate"] for s in paired)/3
    mean_guided = sum(evaluation[f"{s}/guided"]["win_rate"] for s in paired)/3
    rule = evaluation["rule"]
    lines += ["", f"三个训练种子的平均胜率：none **{pct(mean_none)}**，guided **{pct(mean_guided)}**。原规则参考为 **{rule['wins']}/16（{pct(rule['win_rate'])}）**，Wilson 95% 区间 {interval(rule['wilson_95_interval'])}。原规则作为次要参考；加入神经选项同时包含选项执行及交回规则时重置规则记忆的影响。", "",
              "所有组复用同一组 16 个新场景，逐场初态哈希一致。48 场/arm 是 3 个训练种子在 16 场景上的重复评价，不是 48 个独立场景；均值只总结这三个训练种子。表中区间按每个种子的 16 对场景，通过新增胜和丢失胜率的 Clopper–Pearson 区间与 Bonferroni 合并计算，较保守。", "",
              "## 真实学习与预算", "",
              "| 种子 / 组 | 全部环境步 | 可训练选项步 | 活跃 actor 样本 | actor / critic 优化器步 | 最终策略版本 |",
              "| --- | --- | --- | --- | --- | --- |"]
    for label, run in data["training"].items():
        updates, rollouts = run["updates"],run["rollouts"]
        lines.append(f"| {label} | {run['summary']['env_steps']} | {sum(r['trainable_transitions'] for r in rollouts)} | {sum(r['active_actor_samples'] for r in rollouts)} | {sum(u['actor_optimizer_steps'] for u in updates)} / {sum(u['critic_optimizer_steps'] for u in updates)} | {updates[-1]['policy_version']} |")
    if "additional_posthoc_diagnostic" in data:
        lines += ["", f"附加[最终策略在共享训练状态上的事后诊断]({data['additional_posthoc_diagnostic']['path']})另行保存；它不属于独立评价胜率，也不用于选择奖励或 checkpoint。该诊断文件仅纳入留档哈希，数值不计入本审计的核心复算结论。"]
    lines += ["", "每组固定 4 批 × 256 个环境步；规则前缀、后续规则执行以及末尾未完成回合均计入预算。只在选项实际激活时收集 PPO transition，死亡单位不参与 actor 损失。相同更新调用数和 minibatch 规则不意味着各组的实际活跃样本数与优化器步数必然相同。", "",
              f"每次实际更新均核验输入 checkpoint 与 rollout 哈希、旧策略 log-prob/value 的数值一致性、参数变化及导出文件，并独立从前后网络权重重算参数差。两组第 1 批使用相同初始策略，transition 除辅助奖励及其合计外逐项一致。后续理论上可以产生不同轨迹；本轮 3 个种子 × 4 批的 {len(action_diagnostics)} 对 collection 日志中，{identical_batches} 对完全相同，同索引联合动作差异共 {changed_training_actions} 次。{exploration_observation}", "",
              "选项内正常转移继续 GAE；死亡、目标不可用或 8 步固有终止时价值 bootstrap 为 0；仍激活的批次或时间上限截断保留下一状态价值但切断 GAE 轨迹。actor 的附加角色和目标消息均从团队可见信息重算核对，全局状态只进入集中式 critic。", "",
              "## LLM 的实际作用", ""]
    llm = data["llm"]
    lines += [f"实际模型请求 **{llm['provider_requests']} 次**；输入 {llm['usage'].get('input_tokens',0)} tokens，输出 {llm['usage'].get('output_tokens',0)} tokens。模型在训练前生成奖励权重；对战中没有逐步调用 LLM。上层 LLM 参数未微调。选定权重：", "",
              "| 已实现的奖励项 | 权重 | 测量含义 |", "| --- | --- | --- |"]
    meanings = {"withdraw_distance_gain":"与绑定可见目标的距离增量，几何代理量", "cover_target_attack_choice":"掩护单位提交合法目标攻击的比例，不等同实际造成伤害", "withdraw_health_loss":"被保护单位生命与护盾比例损失的负值"}
    for key,value in llm["selected_weights"].items():
        lines.append(f"| `{key}` | {value:g} | {meanings[key]} |")
    lines += ["", "本轮已经发生底层神经参数训练；尚未自动将候选选项纳入已有技能库，尚未用底层结果更新上层模型参数或重新编译上层选择计划。因此完成的是‘LLM 奖励引导 → 底层学习 → 冻结评价’对照环节，尚未完成上下层反复协同演化。", "",
              "## 审核与解释范围", "",
              "审核通过：冻结协议和执行源码、与历史场景和 SC2 seed 不重叠、任务/奖励来自实际 LLM 输出、每步预算和事件一致、训练参数链、原始终局反馈重算、各场 replay、112 场评价与初态配对。原始 SMAC mask 是动作探索边界；攻击选择奖励只表示动作提交，不证明 SC2 已开火或造成伤害。", "",
              "本轮仅一个 SMACv2 神族 5v5 地图族、三个训练种子、一个 LLM 提案和每组 1024 环境步。当前角色/目标身份 one-hot 固定对应 5v5，actor 输入 124 维、critic 输入 151 维、11 个动作；尚未验证 checkpoint 向 `3m`、`2s3z` 或不同队伍规模迁移。没有手工奖励对照，故不能分离‘辅助奖励本身’与‘LLM 比人工设计更好’；没有官方 MAPPO/QMIX 等等预算基线。胜率未提升时也不能据此认定已有技能库已达到上限。", "",
              "下一阶段应先根据训练与完整对战轨迹判断选项是否真正学会预期行为，再设立独立的新预算和未用评价场景，检验更充分训练、人工奖励对照以及‘底层结果反馈 → 上层选择改变’。不能用本轮确认集反复选奖励或挑 checkpoint。", "",
              f"可核验文件：[完整审计]({Path(audit_path).resolve()})、[冻结协议]({study/'protocol.json'})、[LLM 任务]({study/'tasks/response.json'})、[训练结果]({study/'train'})、[独立评价]({study/'evaluation'})。预跑与维度探测不混入上述正式训练/评价数字。", ""]
    return "\n".join(lines)


def generate(audit_path, output):
    output = Path(output)
    require(not output.exists(), "refusing to overwrite report")
    data = checked_audit(audit_path)
    text = render(data,audit_path)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",encoding="utf-8") as stream:
        stream.write(text)
    return {"status":"complete","report":str(output.resolve()),"audit_sha256":sha(audit_path),"report_sha256":sha(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(generate(args.audit,args.output),ensure_ascii=False))


if __name__ == "__main__":
    main()
