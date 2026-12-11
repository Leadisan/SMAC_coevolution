# 第三轮：改进候选行为与触发事件

本机 `round3_v1_20261109` 已完成 138 局。筛选 BASE 14/32 胜，走位 14/32，攻击承诺 15/32，属性伤害集火 12/32；最好候选净增1胜，低于冻结的净增2胜门槛。没有开启确认或训练。完整证据见 [第三轮报告](../../Skill行为与触发事件_第三轮实测报告_20261109.md)。

本轮先验证 Skill 行为包的完整对局收益，不训练调用树。独立代码沿用当前环境、原始基线和既有合法观察接口，前两轮源码与结果保持冻结。

| 候选 | 新行为 | 结束条件 |
|---|---|---|
| cooldown_kite | 高冷却远程攻击单位改为严格降低可见威胁、仍保留目标射程的移动 | 原受控单位都不再满足条件，或达到步数上限 |
| shot_commit | 一个单位固定攻击原目标，跨过内部 Skill 重选边界等待冷却重启 | 冷却重启代理、目标失效、单位死亡或步数上限 |
| precision_volley | 仅当前攻击组按属性加成与护盾处理重新计算集火分配 | 不再改变动作、攻击组出现范围外新单位或步数上限 |

每局至多 3 次调用，每次至多 4 步，窗口之间至少 2 个纯基线步；单次固定受控单位，每局窗口总量不超过 12 步。合法攻击被接受、伤害模型预算和冷却重启均不等于真实命中。

走位的威胁降低与射程保持是当前合法观察上的几何预测，不是仿真结束后已经证实的安全收益；收益仍由配对完整对局决定。

先在前两轮已使用的 48 个开发场景上精确重放基线，独立预演新候选，要求每类覆盖至少 12 场且行为不同。离线审查只检查覆盖和实现，不能给出候选胜率。

真实实验上限 234 局：2 场原策略/BASE/3候选 smoke（10局）；32 场 BASE/3候选筛选（128局）；唯一入选候选在48场新场景 BASE/候选确认（96局）。筛选要求净增至少2胜。确认要求净增至少2胜、两阶段合计至少6胜且无干预命令失败，才通过探索性重复正收益门槛。确认集单侧精确 McNemar p≤0.05 是另外的更强证据条件。确认失败后不在同批数据尝试第二名。

每个场景只有一条开启整个行为包的终局收益标签。重复调用后到达的状态由策略决定，不能把整局胜负差复制到各个调用，伪装成逐次调用的因果标签。调用树需要下一步单独的数据与评估设计。

从项目根目录运行，使用新的结果目录：

```bash
PY=SMAC_skills/sc2_skill_adapter/.venv/bin/python
$PY skill_evolution/round3/offline.py --output artifacts/skill_evolution/new_round3_coverage.json
STUDY=artifacts/skill_evolution/new_round3_study
$PY skill_evolution/round3/study.py prepare --output "$STUDY" --coverage artifacts/skill_evolution/new_round3_coverage.json
$PY skill_evolution/round3/study.py batch --study "$STUDY" --stage smoke
$PY skill_evolution/round3/study.py batch --study "$STUDY" --stage screen
$PY skill_evolution/round3/study.py batch --study "$STUDY" --stage confirmation
```

SC2 需要本机回环端口。运行串行进行，遇到现有 SC2 实例停止；所有结果独占创建。源码、程序、场景及门槛在采集前冻结。

```bash
$PY -m unittest skill_evolution.round3.test_executors \
  skill_evolution.round3.test_runtime skill_evolution.round3.test_audit \
  skill_evolution.round3.test_study -v
```
