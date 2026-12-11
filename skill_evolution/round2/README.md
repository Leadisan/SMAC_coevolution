# 第二轮：先形成有益候选，再学习调用

本机结果：`round2_v1_20261108` 完成 92 局，筛选 BASE/四候选均 14/16 胜，零胜负翻转；因无正收益候选停止，没有实际拟合或最终测试。详见 [第二轮报告](../../Skill形成与调用学习_第二轮实测报告_20261108.md)。

独立于首轮冻结源码和上游策略。候选在基线首次准备撤退时出现，每局至多一次；所有运行使用新场景。

| 候选 | 作用对象 | 持续上限 |
|---|---|---:|
| local1 | 首次机会中可合法改为攻击的撤退单位，其余动作及分配不变 | 1 步 |
| local2 | 同一批初始单位；后续仍撤退且可合法攻击时才覆盖 | 2 步 |
| global1 | 整队切换已有集中火力 Skill | 1 步 |
| global2 | 整队切换已有集中火力 Skill | 2 步 |

一决策步为 8 SC2 loops；原 Skill 结束会提前终止窗口。局部执行在管理器提交角色、撤退计数和目标历史之前替换分配，避免记住未执行的动作。整队切换仍包含目标记忆重置，不能把全局与局部之差解释成纯粹作用单位数量的效果。

阶段顺序：2 组 smoke → 16 组四候选筛选 → 最优正收益候选的 24 组独立复验 → 若过门槛，仅用复验数据训练浅树 → 32 组最终 BASE/ALWAYS/MODEL 三臂评估。完整协议写入 `protocol.json`，总预算上限 236 局。未通过门槛时停止，不改门槛、不继续训练。

复验门槛：筛选与复验各自净增胜局大于 0，合计至少净增 3 胜，至少 12 条特征完整的独立干预样本，所选候选两阶段均无干预命令执行失败。该门槛是探索性筛选条件，不等于统计显著或部署许可。树固定为深度 1、每叶至少 6 组、8 个特征，标签为完整对局胜负差。

从项目根目录运行：

```bash
PY=SMAC_skills/sc2_skill_adapter/.venv/bin/python
STUDY=artifacts/skill_evolution/round2_v1_20261108
$PY skill_evolution/round2/study.py prepare --output "$STUDY"
$PY skill_evolution/round2/study.py batch --study "$STUDY" --stage smoke
$PY skill_evolution/round2/study.py batch --study "$STUDY" --stage screen
$PY skill_evolution/round2/study.py batch --study "$STUDY" --stage replication
$PY skill_evolution/round2/study.py batch --study "$STUDY" --stage final
$PY skill_evolution/round2/diagnostics.py --study "$STUDY"
```

SC2 需要本机回环端口。运行串行进行；检测到其他 SC2 实例时停止，所有结果独占创建，源码哈希不匹配时拒绝继续。重现请创建新的结果目录。

验证命令：

```bash
PYTHONPATH=skill_evolution/round2 "$PY" -m unittest \
  skill_evolution.round2.test_audit \
  skill_evolution.round2.test_executors \
  skill_evolution.round2.test_features \
  skill_evolution.round2.test_runtime \
  skill_evolution.round2.test_study -v
```

主指标包括所有完整对局。命令失败保留实际终局标签；无机会对局保留在胜率分母。审计失败使整阶段比较无效，不通过删掉不利样本补救。缺失特征样本仅不进入拟合，候选比较仍保留；模型运行时回退基线。最终调用价值还须比较 MODEL 与 ALWAYS，而非只比较 MODEL 与 BASE。

RSI 诊断提取预先固定的生命值、冷却、撤退威胁变化和兵种分组，以及所有改变胜负案例的触发前一步至后四步。它们用于下一轮假设，不用于改写本轮冻结模型。新 seed 是同分布复验，不是跨种族或规模泛化。
