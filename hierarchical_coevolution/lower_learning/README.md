**底层学习首轮：LLM 战术奖励引导消融**

日期：2026-11-17。冻结研究目录为 [lower_guidance_v1_20261117](../../artifacts/lower_guidance_v1_20261117/protocol.json)。环境为 SC2 4.10、native SMACv2 Protoss 5v5，每个环境步 8 loops。

本轮由研究者固定“撤退＋掩护”任务，LLM 在训练前选择一次辅助奖励权重。它没有自主创造角色、目标或训练任务，也未微调参数。本消融检验辅助奖励引导的效果；没有人工奖励设计对照，因此不能据此证明 LLM 优于人工设计奖励。

**共同任务与两个实验组。**

| 项目 | 冻结设置 |
|---|---|
| 启动 | 每局最多一次；至少 2 个友军存活、最低 HP＋护盾比例 ≤0.8、至少 1 个可见敌人、至少 1 个友军可合法攻击 |
| withdraw | 启动时 HP＋护盾比例最低的存活友军，平局按数值 ID |
| cover | 启动时其余存活友军；调用期间角色固定 |
| 目标 | 启动时距 withdraw 最近的团队当前可见敌人，平局按数值 ID；调用期间目标固定 |
| 控制 | 所有存活友军直接选择原始移动、攻击等动作，仅使用物理合法性掩码 |
| 终止 | withdraw 死亡、目标死亡或不可见、真实对战终止，或执行满 8 步 |
| `none` | 原 SMAC 环境奖励，全部辅助权重为 0 |
| `guided` | 同一环境奖励，加上 LLM 选择的辅助奖励 |

两组共享角色、目标、观察、策略架构、同种子的初始化、启动/终止条件、训练场景清单和环境步预算。轨迹分化后，访问状态与实际可训练样本数可能不同，须分别记录。

Actor 使用局部 SMAC 观察、自身冷却、前一动作、广播的角色与可见目标/受保护单位信息、两种身份 one-hot 和剩余时长；124 维。训练 critic 另用全局状态及任务信息，151 维；全局状态不进入 actor。当前 5 个智能体、每单位 11 个动作。

**辅助奖励与代理含义。**

\[
r_t^{train}=r_t^{SMAC}+w_d c_t^{distance}+w_a c_t^{attack}+w_h c_t^{health}.
\]

| 分量 | 实际计算 | 当前 LLM 冻结权重 |
|---|---|---:|
| `withdraw_distance_gain` | withdraw 与固定可见目标的相邻距离增量除以 2，截断到 [-1,1]；缺少目标观察或 withdraw 已死时为 0 | 0.01 |
| `cover_target_attack_choice` | 当前存活 cover 中，提交固定目标合法攻击动作的比例；无存活 cover 时为 0 | 0.025 |
| `withdraw_health_loss` | withdraw 相邻 HP＋护盾比例差，截断到 [-1,0]；恢复不加分 | 0.025 |

距离增量是几何代理；攻击选择是动作代理，不证明开火、命中、伤害或成功压制。每项权重只能取 0、0.01、0.025、0.05，总和 ≤0.1；允许 LLM 全选 0。实际响应与权重见 [任务文件](../../artifacts/lower_guidance_v1_20261117/tasks/response.json)、[编译任务](../../artifacts/lower_guidance_v1_20261117/tasks/guided.json)。

**学习目标与实现范围。**

使用独立实现的最小共享 actor、集中训练分散执行（CTDE）PPO：两层 64 单元 MLP、CPU 训练、NumPy 导出推理。这不是官方 MAPPO 的复现，不宣称已复现其论文性能。

只对 option 活动期间的当前策略轨迹更新。目标是最多 8 步内的折扣环境及辅助奖励，不估计之后规则续战的价值。真实 option 终止时 bootstrap 为 0；option 仍活动但批次或时间上限截断时，使用实际下一状态 critic，优势递推在边界停止。

初始 checkpoint 已按种子生成，同一种子的两组从相同参数开始。候选可按“启动条件＋策略 checkpoint＋固定终止条件”接在规则执行器之间；结束后恢复规则控制并重置规则记忆。原始规则参考组保持原执行路径。初始 checkpoint 只提供可执行接口；候选是否改善胜率、是否进入技能库，由独立评价决定。

**冻结预算与比较。**

- 训练种子：1701、1702、1703；每组每种子 4 批 ×256 环境步＝1024 步，共 **3×2×1024＝6144** 步。
- 前缀、规则续战及最后不完整回合的步数都计入预算，不能只统计 option 活动步。
- 固定使用第 4 批后的最终 checkpoint，不根据留出结果挑选 checkpoint 或追加训练。
- 评价为 6 个最终策略加 1 个原始规则参考，各 16 局，共 **7×16＝112 局**。
- 全部评价共用 **16 个独立场景**；112 局不是 112 个独立场景，单组跨种子的 48 局也不是 48 个独立场景。
- 主比较为每个训练种子的 `guided−none` 完整对局胜率；训练辅助回报、动作覆盖和损失用于诊断。

这是短预算、单地图家族的启动实验，不代表收敛或跨地图优势。无自动技能入库和上层模型权重更新。

**运行入口。**

在 RSI-STAR 根目录运行。以下变量只指向已有冻结研究；已有结果拒绝覆盖，SC2 必须串行运行，不重复启动仍在运行的任务。`all` 跳过已有完整结果，不自动恢复或覆盖半写的训练目录。

```bash
cd /home/ubuntu/yunpan/RSI-STAR
SIM_PY=SMAC_skills/sc2_skill_adapter/.venv/bin/python
STUDY_DIR=artifacts/lower_guidance_v1_20261117

# 按缺失的完整结果顺序运行训练、冻结和评价；不重新调用 LLM
"$SIM_PY" -m hierarchical_coevolution.lower_learning.study all --study "$STUDY_DIR"

# 单个训练或评价入口；需满足前置冻结条件
"$SIM_PY" -m hierarchical_coevolution.lower_learning.study train --study "$STUDY_DIR" --seed 1701 --arm none
"$SIM_PY" -m hierarchical_coevolution.lower_learning.study freeze-training --study "$STUDY_DIR"
"$SIM_PY" -m hierarchical_coevolution.lower_learning.study evaluate --study "$STUDY_DIR" --seed 1701 --arm guided
"$SIM_PY" -m hierarchical_coevolution.lower_learning.study evaluate --study "$STUDY_DIR" --arm rule
```

准备新研究时使用新的输出目录和不重叠场景。`prepare --dimensions`、`propose --attempt 1`、`initialize` 是训练前入口；本轮已完成这些步骤，重新准备不能覆盖当前研究。维度输入采用 [dimensions_v1.json](../../artifacts/lower_guidance_preflight_v0_20261117/dimensions_v1.json)，不是旧的 114 维版本。训练解释器由 `study.py` 固定调用 `/home/ubuntu/yunpan/miniconda3/envs/competition/bin/python`，与仿真解释器分离。

源文件：[公共任务与奖励](contract.py)、[LLM 合同验证](task_spec.py)、[采样器](sampler.py)、[PPO 学习器](learner.py)、[NumPy 推理](inference.py)、[独立审计](audit.py)。执行源码、任务、场景及初始化均有冻结哈希，修改执行逻辑需要新研究版本。

离线验证（在 RSI-STAR 根目录，保留 `-t .` 以解析包内导入）：

```bash
/home/ubuntu/yunpan/miniconda3/envs/competition/bin/python -m unittest discover -s hierarchical_coevolution/lower_learning -t . -p 'test_*.py' -q
```
