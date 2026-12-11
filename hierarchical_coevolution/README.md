# 上下层协同探索：首轮运行入口

本轮正式目录为 `artifacts/coevolution_start_v2_20261116`，以其 [protocol.json](../artifacts/coevolution_start_v2_20261116/protocol.json) 为执行依据。中文说明见 [首轮冻结协议](../上下层协同探索_首轮实验协议_20261116.md)。本文给出运行步骤，不表示各阶段已经完成；完成情况以终局产物和审计为准。

首轮验证的是：**固定规则技能库时，LLM 生成的条件调用计划，以及利用开发反馈修改后的计划，是否改变行为和完整对局胜率。** LLM 在对局外生成最多四条条件规则，运行时根据合法观察执行这些规则；不是每步调用 LLM，也不学习分组角色。本轮没有训练底层执行器或 LLM 参数，没有新神经技能 checkpoint，不自动替换默认策略。

## 对照与预算

环境固定为 SC2 4.10、native SMACv2 Protoss 5v5、每步 8 loops。规则执行器为 `skills/current`，四步窗口、balanced 基线，开启已有窗口火力、保留攻击机会的移动评分和目标评分；teacher 与 pair 模型通道关闭。实际完整开关及源码/地图/二进制哈希保存在 protocol。

| 阶段 | 新场景数 | 分支 | 对局数 |
|---|---:|---|---:|
| smoke | 2 | plain、A、B | 6 |
| development | 8 | A、B | 16 |
| confirmation | 16 | A、B、C | 48 |
| 合计 | **26** |  | **最多 70** |

- `plain`：未包装的原规则运行器，只用于 smoke。
- `A`：增加记录包装但委派原规则，用 plain/A 完整轨迹一致性验证没有改变基线。
- `B`：初始 LLM 条件技能计划，生成时不提供对局结果。
- `C`：同一 LLM 根据 A/B 开发结果修改计划，保持相同计划容量和执行器。

主确认比较为 C−A；B−A 和 C−B 为次比较。B/C 在任意确认对局之前冻结，确认开始后禁止再调用提案模型。26 个新场景彼此独立并与准备时核查的历史清单不重叠，同场景多个分支不能算多个独立样本。

LLM 使用协议固定的模型与推理设置，预期成功请求为三次：初始计划、开发反馈修订、下一阶段探索任务。每种请求最多两次尝试，总请求上限六次（含重试）。探索任务仅标为 `proposal_only`，不参与本轮对战。

## 实际 CLI 顺序

以下记录本轮命令。v2 已经制备；已有目录和结果拒绝覆盖，不应重新运行 `prepare` 或覆盖审计。SC2 必须串行，不接管已有其他 SC2 进程。

```bash
cd /home/ubuntu/yunpan/RSI-STAR
export PYTHONNOUSERSITE=1
COEV_STUDY=artifacts/coevolution_start_v2_20261116
COEV_PY=SMAC_skills/sc2_skill_adapter/.venv/bin/python
```

制备命令（已执行的历史入口）：

```bash
"$COEV_PY" hierarchical_coevolution/study.py prepare --study "$COEV_STUDY"
```

生成初始 LLM 计划，运行原基线与包装基线，并审计恒等性：

```bash
"$COEV_PY" hierarchical_coevolution/study.py propose --study "$COEV_STUDY" --phase initial --attempt 1
"$COEV_PY" hierarchical_coevolution/study.py run --study "$COEV_STUDY" --split smoke --arm plain
"$COEV_PY" hierarchical_coevolution/study.py run --study "$COEV_STUDY" --split smoke --arm A
"$COEV_PY" hierarchical_coevolution/audit.py --identity \
  --runs "plain=$COEV_STUDY/smoke/plain" --runs "A=$COEV_STUDY/smoke/A" \
  --output "$COEV_STUDY/smoke_identity.json"
"$COEV_PY" hierarchical_coevolution/study.py run --study "$COEV_STUDY" --split smoke --arm B
"$COEV_PY" hierarchical_coevolution/audit.py \
  --runs "A=$COEV_STUDY/smoke/A" --runs "B=$COEV_STUDY/smoke/B" \
  --output "$COEV_STUDY/smoke_audit.json"
```

plain 基线不依赖初始 LLM 计划，可以先于初始提案运行；A/B 后续阶段仍须满足上述审计条件。

开发阶段通过后生成修订计划和下一阶段探索任务：

```bash
"$COEV_PY" hierarchical_coevolution/study.py run --study "$COEV_STUDY" --split development --arm A
"$COEV_PY" hierarchical_coevolution/study.py run --study "$COEV_STUDY" --split development --arm B
"$COEV_PY" hierarchical_coevolution/audit.py \
  --runs "A=$COEV_STUDY/development/A" --runs "B=$COEV_STUDY/development/B" \
  --output "$COEV_STUDY/development_audit.json"
"$COEV_PY" hierarchical_coevolution/study.py propose --study "$COEV_STUDY" --phase revised --attempt 1
"$COEV_PY" hierarchical_coevolution/study.py propose --study "$COEV_STUDY" --phase exploration --attempt 1
```

执行独立确认并生成配对审计：

```bash
"$COEV_PY" hierarchical_coevolution/study.py run --study "$COEV_STUDY" --split confirmation --arm A
"$COEV_PY" hierarchical_coevolution/study.py run --study "$COEV_STUDY" --split confirmation --arm B
"$COEV_PY" hierarchical_coevolution/study.py run --study "$COEV_STUDY" --split confirmation --arm C
"$COEV_PY" hierarchical_coevolution/audit.py \
  --runs "A=$COEV_STUDY/confirmation/A" \
  --runs "B=$COEV_STUDY/confirmation/B" \
  --runs "C=$COEV_STUDY/confirmation/C" \
  --output "$COEV_STUDY/confirmation_audit.json"
```

真实模型请求失败后，只能在协议预算内以 `--attempt 2` 重试；不能手工编写一个计划冒充 LLM 响应。执行源码变化会使本轮停止。新的独立研究需新源码身份、新场景种子和新目录；仅更改目录名不足以通过历史场景排重。

## 产物与日志含义

| 文件 | 内容 |
|---|---|
| `protocol.json`、`historical_manifest_hashes.json` | 冻结设置、运行源码身份和历史排重依据 |
| `smoke.json`、`development.json`、`confirmation.json` | 固定场景清单 |
| `plans/initial.json`、`plans/revised.json` 及对应 freeze 文件 | 真实 LLM 计划、哈希和来源 |
| `llm/*/` | 请求、响应、模型运行元数据及状态；不保存凭证 |
| `exploration_task.json` | 下一阶段探索提案，状态为 `proposal_only` |
| `<split>/<arm>/` | 原运行器的事件、summary、episodes、初始化审计与回放 |
| `*_audit.json` | 完整性、配对结果、动作差异、获益/退化场景和区间 |

运行器原有 `skill_started` 表示它向包装层提交的请求，可能仍写 `adaptive_focus_fire`。**实际选择以 `skill_step.coevolution.choice`、`selected_skill`、`posture` 和 `decision_boundary` 为准**；原执行器的 `skill_step.skill` 与最终 `step.actions` 可核对实际执行。`online_llm_calls=0` 表示运行期只执行已冻结条件计划，不否认对局外确实调用过 LLM。

输入是团队合法可见信息的汇总，不是隐藏全局状态。`visible_hp_ratio` 只比较友方与当前可见敌方的 HP+护盾，无可见敌人时可能达到截断上限，不能解释成已知真实兵力优势。

v1 的初次 LLM 输入在请求发出前因 tuple 不符合严格 JSON 约束而停止，已完成的 plain 两局保留在 `artifacts/coevolution_start_v1_20261116`。v2 修复输入后更换了全部场景种子并重新冻结源码；这两局预跑独立记录，不计入 v2 的 70 局。若 v2 全部完成，本次工作共运行 72 局，但正式结果仍只使用 v2 的对应分支。

底层训练依赖与下一阶段路线见 [LOWER_TRAINING_READINESS.md](LOWER_TRAINING_READINESS.md)。普通沙箱中 NVML/CUDA 不可见，但主代理在主机只读上下文已确认 4 张 RTX 4090；观测时显存大部分被占用，本轮不接管这些现有任务。两种执行上下文的结果及设备统计见 [host_gpu_probe.json](../artifacts/coevolution_start_v2_20261116/host_gpu_probe.json)，不能把沙箱探测失败写成主机没有 GPU。

本轮观察到胜率差异也只能解释为固定技能条件调用与反馈修订的初步证据，不能代替新技能学习、LLM 微调或多地图优势验证。
