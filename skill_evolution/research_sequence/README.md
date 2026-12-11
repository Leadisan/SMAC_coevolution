# A0 行为修复、H1 时机学习与 H2/H3 研究入口

本模块执行已有研究路线中的有界阶段。方法有效性需要公平对照支持，完整对局胜率是结果指标。当前不改变默认策略，所有旧研究源码及产物保持冻结。

2026-11-09 本轮已完成 491 局、29,752 个环境步及 491 份回放，见 [研究汇总](../../研究推进_A0_H1_H2_H3_20261109.md) 和 [最终完整性审计](../../artifacts/research_sequence_v1_20261109/final_audit.json)。A0 有有限执行改善，H1 尚无充分方法优势，H2 有待独立确认的交互信号；H3 仅完成案例准备。

## A0

复用原 BASE 和 `cooldown_kite`，新增独立的 `behavior_repair/runtime.py`：只有真实提交的 kite 移动取得相邻观测和匹配接受反馈后，才判断实际前进；无进展方向短期禁用四个控制步，可选其他方向或回 BASE。BASE 本身不受过滤，这不是完整寻路器。

先做已知失败场景的 3 臂回归，再做 16 个新场景的 BASE/旧版/修复版，共 51 局。旧场景只用于机制回归，新场景独立统计。实际失败、被抑制候选、回退、继续尝试与胜负分别记录，不能仅靠删除失败动作提高表面完成率。

```bash
SMAC_skills/sc2_skill_adapter/.venv/bin/python skill_evolution/research_sequence/study.py prepare --phase a0 --output artifacts/research_sequence_NEW/a0
SMAC_skills/sc2_skill_adapter/.venv/bin/python -u skill_evolution/research_sequence/study.py batch --study artifacts/research_sequence_NEW/a0 --split regression
SMAC_skills/sc2_skill_adapter/.venv/bin/python skill_evolution/behavior_repair/audit.py --study artifacts/research_sequence_NEW/a0 --split regression
SMAC_skills/sc2_skill_adapter/.venv/bin/python -u skill_evolution/research_sequence/study.py batch --study artifacts/research_sequence_NEW/a0 --split fresh
SMAC_skills/sc2_skill_adapter/.venv/bin/python skill_evolution/behavior_repair/audit.py --study artifacts/research_sequence_NEW/a0 --split fresh
```

## H1

使用冻结的攻击承诺执行体。每局以首次 BASE 产生合法攻击承诺机会为共同锚点，固定一个单位和目标，只允许一次实验调用。四个采集分支为 SKIP、立即、延迟 2 步、延迟 4 步；等待期间 BASE 正常运行，到点只检查物理可行性，不重用原血量/冷却策略门槛，不换单位或顺延。之后各分支回到 BASE，并响应各自的新战况直到终局。

触发器只读取焦点单位自身信息与其合法攻击菜单目标特征。锚点选择、目标绑定、BASE 和执行器仍使用共享观察，因此这是限定事件下的局部输入触发试验，不是严格分散执行或任意更早时机搜索。

预算：2 场景 × 4 臂 smoke；32 开发场景 × 4 臂（前 24 训练、后 8 验证）；32 新测试场景 × 5 臂（SKIP、最佳固定、配对收益树、匹配意图频率随机、成功轨迹模仿），上限 296 局。

配对收益树深度最多 2，叶子至少 4 个训练场景；成功模仿不读配对差标签；最佳固定允许选择 SKIP；随机策略匹配验证集中的 SKIP/0/2/4 选择分布，不按未来是否存活或能否启动匹配。全部模型和随机种子在 holdout 前冻结。

```bash
SMAC_skills/sc2_skill_adapter/.venv/bin/python skill_evolution/research_sequence/study.py prepare --phase h1 --output artifacts/research_sequence_NEW/h1
SMAC_skills/sc2_skill_adapter/.venv/bin/python -u skill_evolution/research_sequence/study.py batch --study artifacts/research_sequence_NEW/h1 --split smoke
SMAC_skills/sc2_skill_adapter/.venv/bin/python skill_evolution/timing_study/learning.py --runs artifacts/research_sequence_NEW/h1/smoke --output artifacts/research_sequence_NEW/h1/smoke_audit.json --audit-only
SMAC_skills/sc2_skill_adapter/.venv/bin/python -u skill_evolution/research_sequence/study.py batch --study artifacts/research_sequence_NEW/h1 --split development
SMAC_skills/sc2_skill_adapter/.venv/bin/python skill_evolution/timing_study/learning.py --runs artifacts/research_sequence_NEW/h1/development --output artifacts/research_sequence_NEW/h1/model.json
SMAC_skills/sc2_skill_adapter/.venv/bin/python -u skill_evolution/research_sequence/study.py batch --study artifacts/research_sequence_NEW/h1 --split holdout
SMAC_skills/sc2_skill_adapter/.venv/bin/python skill_evolution/timing_study/learning.py --runs artifacts/research_sequence_NEW/h1/holdout --output artifacts/research_sequence_NEW/h1/holdout_evaluation.json --model artifacts/research_sequence_NEW/h1/model.json
```

这是小规模 H1 试验，不保证能检出几个百分点的提升。全 SKIP、最佳固定相当、覆盖不足和宽置信区间均如实报告。H1 未显著不等于 H2 不存在；执行或标签问题应先修复，H2 的独立诊断在 H1 完成后开展，不将继续研究写成 H1 已通过。

## H2：已实现的固定子技能八臂诊断

共同锚点为首次原 `cooldown_kite` 与 `shot_commit` 均合格且演员集合不重叠的 BASE 帧。A 保留完整原 kite 控制组及无进展反馈修复；组成员固定，目标随各分支当前 BASE 攻击分配更新。B 固定锚点 actor/target，延迟 0/2/4 步启动，到点只复查物理可行性，不换人、换目标或顺延。每个角色最多调用一次、最多四个控制槽，二者动作合并后才提交 BASE 历史。等待、结束和未受控单位仍由各分支 BASE 决策。

八臂为 `skip, a, b0, b2, b4, ab0, ab2, ab4`。预算为 **2 个 smoke 场景 × 8 臂 + 16 个开发场景 × 8 臂 = 144 局**。环境为 native Protoss 5v5、8 loops/步、teacher 关闭。这里仅诊断共享观察条件下固定子技能的交互，没有学习协作、自由调度对照或确认测试集，不宣称优于自由调度或全面验证 H2。

运行门禁要求上游 H1 的 `holdout_execution_status.json` 完成，且 `holdout_evaluation.json` 中审计和评估均完成；不要求 H1 正收益，也不使用其测试胜负选择 H2 候选或延迟。H2 开发采集另要求同协议的 smoke 审计及命令接受检查通过。

```bash
SMAC_skills/sc2_skill_adapter/.venv/bin/python skill_evolution/collaboration_study/study.py prepare --output artifacts/research_sequence_NEW/h2 --h1-study artifacts/research_sequence_NEW/h1
SMAC_skills/sc2_skill_adapter/.venv/bin/python -u skill_evolution/collaboration_study/study.py batch --study artifacts/research_sequence_NEW/h2 --split smoke
SMAC_skills/sc2_skill_adapter/.venv/bin/python skill_evolution/collaboration_study/audit.py --study artifacts/research_sequence_NEW/h2 --split smoke
SMAC_skills/sc2_skill_adapter/.venv/bin/python -u skill_evolution/collaboration_study/study.py batch --study artifacts/research_sequence_NEW/h2 --split development
SMAC_skills/sc2_skill_adapter/.venv/bin/python skill_evolution/collaboration_study/audit.py --study artifacts/research_sequence_NEW/h2 --split development
```

命令从仓库根目录运行，输出目录应为新目录；已有结果不覆盖。审计输出 `<split>_audit.json`，逐延迟报告 `W(AB) - W(A) - W(B) + W(BASE)`、组合对各单臂的配对差和探索性场景组区间，不挑最佳延迟晋级。无锚点场景仍保留在总体分母，另报共同锚点条件子集。

零锚点 smoke 标记为 `unexercised_no_joint_anchor`，仅说明未干预时的 BASE 等价运行，不能说明组合行为已验收。结构和命令检查通过后可继续预声明的开发采集；若仍零锚点，应报告覆盖不足，在下一轮新协议研究事件，不事后改本轮触发器。

## H3：当前为案例与训练条件建设

当前只有一个走位反馈修复的机制验证案例；多条轨迹和多局复验不等于多个独立修改案例。没有真实训练后的 proposer，不能声称 H3 已完成或模型已经通过 RSI 提升。

下一步先版本化记录“问题—原始提案—补丁—独立验证—反例—预算”，为新问题生成有界候选，并用未参与提案的场景验证补丁标签。按问题族隔离训练、开发及最终测试；量化重复度和标签不确定性，不能以拆帧或改写案例制造样本量。没有预设“必须 100 例”等任意门槛，但必须有独立支持的多样训练目标，并能保留不参加训练和选择的问题用于验证。

条件具备后实际训练 SFT/适配器并保存数据、配置和 checkpoint 哈希，再比较冻结模型 F、同模型加检索 R、真实训练模型加相同检索 T。三者使用共同案例池和同等模型调用/候选预算、仿真步数上限；R/T 收到相同案例内容，失败与重试计入预算，实际成本另报。最终测试不能用于选补丁后再当测试复用。缺少真实 T 时只报告数据或 F/R 流程结果。

已生成 [开发轨迹案例索引](../../artifacts/research_sequence_v1_20261109/rsi_cases/h1_development_cases.json)：32 场景、128 分支，保留原训练 24 / 验证 8；验证案例不进入训练检索，H1 留出数据不参与构建。它支持案例检索，尚不提供补丁质量训练标签。构建入口为 [build_rsi_case_index.py](build_rsi_case_index.py)。

完整行为合同、覆盖预览、统计范围与后续独立调用/自由调度对照要求见 [H2/H3 协议](H2_H3_PROTOCOL.md)。实验协议在相应结果产生前冻结；本页开头的实际完成概述以已完成采集和审计产物为准。

## 最终完整性检查

全部阶段完成并生成各自审计后，可运行：

```bash
SMAC_skills/sc2_skill_adapter/.venv/bin/python skill_evolution/research_sequence/final_audit.py --study artifacts/research_sequence_NEW
```

脚本核对协议、来源哈希、原始终局与步数、回放、场景隔离及 H3 未验证边界，写入该目录的 `final_audit.json`，拒绝覆盖已有结果。它检查证据完整性，不替代 H1/H2/H3 的有效性分析。
