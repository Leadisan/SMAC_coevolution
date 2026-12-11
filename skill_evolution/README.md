# Skill 形成与调用学习：实验入口

2026-11-09 第三轮完成 138 局，三个新的行为候选已出现正负胜负信号。攻击承诺为 15/32 胜，对照 14/32 胜，净增 1 胜低于预定准入门槛；未开启确认或训练。见 [第三轮实测报告](../Skill行为与触发事件_第三轮实测报告_20261109.md) 与 [round3 运行入口](round3/README.md)。

第二轮完成 92 局：四候选与基线在 16 个筛选场景上均为 14/16 胜，逐局胜负相同。按冻结门槛停止，未训练新树、未开启复验或最终评估。见 [第二轮实测报告](../Skill形成与调用学习_第二轮实测报告_20261108.md) 与 [round2 代码和运行方法](round2/README.md)。

以下保留首轮的协议和复现入口。

2026-11-08：正式 134 局与训练评估已完成，独立留出 BASE/MODEL 均 17/32 胜，未晋级。完整结论见 [首轮实测报告](../Skill调用学习_首轮实测报告_20261108.md)。下列目录已存在；重新运行需使用新的实验目录。

这项试验围绕三个问题组织：形成什么 Skill、什么时候调用、怎样从执行轨迹修订。

首轮复用已有 `adaptive_focus_fire` 和 `focus_fire_budget`，保持它们的源码不变。在基线首次安排撤退、集中火力能给出不同合法动作的时刻，对比继续基线与切换集中火力最多四步；随后继续同一自适应控制器。每局只有一个机会。树学习的是这个机会下“是否调用”，还没有学习任意时刻、多次切换或自动发现新 Skill。

执行程序位于 RSI-STAR 独立目录，未修改 `SMAC_skills` 与 `smacv2` 源码。它通过进程内适配器复用原运行器，保留原始日志、合法动作校验、终局统计与回放；不启用 `tree_skills`、教师或外部模型服务。

## 固定实验

- 环境：SC2 4.10，当前可见性修补后的 SMACv2，Protoss 5v5，native 单位协议，8 loops/步。
- 基线：current，balanced，四步窗口；开启窗口火力、保持攻击机会的移动评分、目标评分；其他增强、空间调度、种族扩展保持关闭。
- Smoke：2 个场景，原策略、影子记录、强制候选各 2 局，共 6 局。
- 开发：32 个独立场景，BASE/CANDIDATE 各 32 局，共 64 局。
- 留出：另外 32 个场景，模型冻结后 BASE/MODEL 各 32 局，共 64 局。
- 总计计划 134 局；不根据留出胜负修改模型。
- 学习目标：候选胜利指示减去基线胜利指示。环境 reward 差仅用于诊断。
- 模型：最大深度 2、每叶至少 4 个场景；至少 12 个合格独立干预样本才能拟合；预测胜利增益大于零才切换。
- 第一轮不自动替换活动策略，即便点估计有改善也保留小样本不确定性。

全部源文件及 SC2 二进制哈希、场景、参数在 `protocol.json` 固定。代码发生变化时必须准备新实验目录。SC2 只串行运行；现有其他 SC2 实例不会被关闭或接管。

## 运行

```bash
cd /home/ubuntu/yunpan/RSI-STAR
export PYTHONNOUSERSITE=1
SMAC_skills/sc2_skill_adapter/.venv/bin/python skill_evolution/pilot.py prepare \
  --output artifacts/skill_evolution/pilot_v2_20261108
SMAC_skills/sc2_skill_adapter/.venv/bin/python -u skill_evolution/batch.py \
  --study artifacts/skill_evolution/pilot_v2_20261108 --stage smoke
SMAC_skills/sc2_skill_adapter/.venv/bin/python -u skill_evolution/batch.py \
  --study artifacts/skill_evolution/pilot_v2_20261108 --stage development
SMAC_skills/sc2_skill_adapter/.venv/bin/python -u skill_evolution/batch.py \
  --study artifacts/skill_evolution/pilot_v2_20261108 --stage holdout
```

已有目录拒绝覆盖；复现实验需使用新目录，依次通过各阶段。运行 SC2 需要允许本地回环端口绑定。`development` 自动进行配对审核和拟合，`holdout` 要求模型已经生成并与协议一致。

## 结果文件

- `protocol.json`：预先固定的方案和实现身份。
- `smoke_identity.json`：原控制器与影子记录的完整观察、动作和回报一致性。
- `development_comparison.json`：开发配对结果、训练样本、拒收原因。
- `model/model.json`：收益树；`router_export.py`：自动导出的 Python if/else。
- `holdout_comparison.json`：独立完整对局胜率差、获益/退化场景、配对区间。
- 各 split/mode 目录：原运行器的事件、summary、episodes 和回放。
- `logs/`：每个子任务的日志与错误；失败不静默退回基线。

配对数据核对干预前可见观察、动作、反馈及策略记忆。它属于独立重跑的 `matched_observed_prefix`，不证明 SC2 隐藏内部状态的完全一致。无机会的对局仍进入整体胜率，但不编造零收益标签。非法动作使运行失败；引擎对命令的拒绝保留并阻止该条干预作为合格标签。

## 本轮与 RSI 的关系

本轮的 Skill 假设由离线分析提出，数值分支由实际数据拟合。后续 RSI 应从成功/失败配对中定位“机会太早、切换范围过大、持续期不合适、特征缺失”等具体问题，再冻结新候选、重新采集和验证。旧实验的留出集一旦用于设计新方案就转为开发数据，下一轮需要新的留出场景。

本程序没有微调 LLM，没有自动修改 Skill 库，也没有声称已完成多轮 RSI。它提供的是形成候选、学习调用和从轨迹反馈的一次可审查闭环。
