# A0：Skill 行为可靠性验收

研究顺序为 A0 行为验收 → H1 时机学习 → H2 角色协作 → H3 轨迹 RSI。胜率是结果指标，方法有效性需通过控制变量、机制对照和公平预算验证。A0 本身是实验基础，不能替代方法创新证据。

本模块复用冻结的第三轮执行器，独立记录验收协议与结果；不改变旧实验门槛，不训练触发树，不替换默认策略。当前范围是 `cooldown_kite`、`shot_commit`、`precision_volley`，不外推到整个 Skill 库。

四层证据分别报告：

1. 最终动作是否合法、是否与提案一致、环境是否接受。
2. 实际位移、攻击目标订单、冷却重启代理及结束原因。
3. 局部战术效果是否可确认。几何预测不等于伤害减少，攻击订单不等于命中。
4. 完整对局胜负。小规模验收的胜率用于描述，不作有效性或晋升结论。

`study.py prepare` 固定 8 个新 Protoss 5v5 场景、4 个分支，共 32 局。场景与此前实验清单的场景哈希和 SC2 seed 检查互斥；执行代码、环境和地图文件保存哈希。运行串行使用本机 SC2 回环端口，并拒绝与已有 SC2 实例并发。

从项目根目录运行，结果目录需为新实验目录：

```bash
SMAC_skills/sc2_skill_adapter/.venv/bin/python skill_evolution/behavior_acceptance/study.py prepare --output artifacts/skill_behavior_acceptance_NEW
SMAC_skills/sc2_skill_adapter/.venv/bin/python -u skill_evolution/behavior_acceptance/study.py batch --study artifacts/skill_behavior_acceptance_NEW
SMAC_skills/sc2_skill_adapter/.venv/bin/python skill_evolution/behavior_acceptance/analysis.py --runs artifacts/skill_behavior_acceptance_NEW/fresh --output artifacts/skill_behavior_acceptance_NEW/fresh_analysis.json --label fresh_acceptance
```

复用 `round3_experiment` 事件字段以进行已验证的动作/窗口/配对审计；`behavior_acceptance` 元数据和新协议明确这是 A0，并非第三轮筛选或确认。分析器不访问模拟器，只读取完整运行记录，可单独分析历史开发数据；历史与新数据分开保存。

分析保留未触发对局、无下一帧、目标失见、受阻与中止，按单位步、调用、对局分别计数，不将相关单位步伪装为独立场景。退出原因与最后一个动作之后的反馈分开：达到调用预算并不保证动作失败，冷却代理出现也不保证命中。

若需要修复执行器，另建版本和复验协议。后续 H1 固定验收后的执行器；同时改变执行器与触发方法时，需要交叉对照解释收益来源。
