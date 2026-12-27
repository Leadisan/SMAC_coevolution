# BiCoSkill 论文工作稿

[阅读 16 页论文稿](BiCoSkill.pdf) · [编辑正文](paper.md) · [文献对照](literature.md) · [BibTeX](references.bib)

**研究问题**　一个多智能体团队如何利用大语言模型的知识决定下一步学什么，又如何利用实际学到的能力突破原先的战术设想，进而产生新的学习方向？

**题目**　BiCoSkill：多智能体协作中大语言模型与技能库的协同演化

*BiCoSkill: Co-Evolving LLM-Guided Team Strategies and Multi-Agent Skill Libraries*

这里的上层学习体现在语言模型依据经验改变战术与能力需求，模型参数冻结。下层通过实际交互获得控制策略。本文讨论的能力扩充包括新任务第一次有了可执行策略、已有策略覆盖更多情境两种情况，实验分别记录。只有在明确的角色、目标和能力接口内，才能把当前原型的表现归因于该机制。

## 主图和行文主线

![上层提出能力需求，下层探索习得，重组战术引出下一项学习目标](figures/figure1.svg)

| 版本 | 可编辑矢量图 | 通栏插图 | 快速预览 |
|---|---|---|---|
| 中文 | [SVG](figures/figure1.svg) | [PDF](figures/figure1.pdf) | [PNG](figures/figure1.png) |
| 英文 | [SVG](figures/figure1_en.svg) | [PDF](figures/figure1_en.pdf) | [PNG](figures/figure1_en.png) |

**图 1 读法**　先看左侧两个问题。上层判断需要学会什么，底层用交互回答现在可以怎样配合。右侧给出一次假想演化。团队从“总是来不及会合”出发，练习移动中的会合。新能力允许一部分成员先到位，这又使先到者如何独立维持进度成为值得研究的课题。图 3 将来再用真实训练分叉展示第二个目标是否确实来自新的战术。不要把示意过程当作已经复现的完整实验链。

**英文摘要草案**

Multi-agent teams must decide both how to use their current skills and which capabilities to develop next. These decisions are interdependent. A team strategy exposes gaps in what agents can do, while newly acquired skills can make previously infeasible strategies viable and create new learning needs. We present BiCoSkill, a hierarchical approach that co-evolves team strategies proposed by a large language model (LLM) and a library of learned control skills. Given the current situation, team objectives, and evidence of skill performance, the LLM identifies limitations that can be addressed by recombining existing skills and proposes learning goals for those that require new capabilities. Agents use reinforcement learning or policy search to acquire or improve these skills. Their experience reveals when each skill works, what it costs, and how it affects teammates. The LLM uses this evidence to revise role assignments, skill combinations, and activation conditions. Executing the revised strategy informs the next round of skill discovery. Pilot studies in cooperative multi-agent control document both goal-directed skill acquisition and feedback-driven changes to team strategies. Our experimental design examines whether the two processes reinforce one another over repeated rounds under matched interaction budgets.

## 摘要中两项先导观察来自哪里

下表供作者核查。各行的实验设置与分母各自独立，不能串接成同一次训练的学习曲线。正式稿的第 6 节仍保留空表。

| 先导材料 | 直接观察 | 可以写到哪一步 |
|---|---|---|
| [指定局部目标的 PPO](../runs/llm_goal_regroup_20261210_v2/REPORT.md) | 相同随机初始化，各训练 32,768 步。独立 48 个开局中，含目标进展奖励完成 39 次，移除进展项后完成 0 次。 | 给定目标可以转化为可学的策略。目标由会话模型参考既有策略经验提炼。未单独检验模型自主选题的优势。 |
| [P2 模型提出的修订](../runs/bicoskill_v5_p2_s1230/contract_D1_revised.json) · [训练分叉](../runs/bicoskill_v5_p2_s1230/P2_REPORT.md) · [验收复核](../reviews/20261213_v5_causal_audit/REVIEW.md) | 模型根据失败记录修改训练条件。同一父策略分叉，固定部署下旧、新方案分别胜 70/120 和 80/120。 | 已有证据驱动续训的实例。触发、奖励和探索参数同时变化，原局部验收还存在可见性问题。不能把差别单独归因于目标选择。 |
| [P0/P1 固定库反馈干预](../runs/bicoskill_v5_p01_s1230/REPORT.md) | 开发选择集上，首个实测报告方案为 158/200，无报告先验为 142/200，112 局改变调度与动作。收缩选择器为 160/200。 | 上层会依据技能表现改变实际执行。联合判据未通过，语言模型优于同信息非语言方法的证据不足。 |
| [P3 第 2 轮](../runs/bicoskill_v5_p3_s1230/branches/F11/round2_P_D.json) · [第 3 轮](../runs/bicoskill_v5_p3_s1230/branches/F11/round3_P_D.json) · [最终计划](../runs/bicoskill_v5_p3_s1230/branches/F11/final_plan.json) | 模型决定追加集结训练并培养特定阵容的专精策略，最终根据实测结果关闭集结，保留专精路由。 | 说明模型既能要求发展能力，也会撤回自己曾经支持的战术。第 2、3 轮的在训分工相同，最后的关闭发生在续训结束后。尚缺一次由此次战术变化引发新目标并完成续训的对照。 |

**为什么不能把两项观察合并成净收益结论。** [P3 盲测复核](../reviews/20261213_v51_readiness/REVIEW.md)中，双向分支和仅更新战术分支在 5 对 5 分别为 205/300、217/300，在 6 对 6 分别为 105/150、112/150。单次训练的差异区间包含零，未证明双向方法优于单向方法，也没有证明等效。[原开发测量](../reviews/20261213_v5_causal_audit/REVIEW.md)中，局部达标与整局价值反向变化值得追踪。[新开发面板](../runs/bicoskill_v51_stage1_s1310/V51_STAGE1_REPORT.md)中，按部署门槛可触发的起点有限，不能把此前的反转写成普遍规律。

## 最重要的待验证问题

1. **选择目标是否有价值。** 现有 [P3 提案范围](../coev_v5_loop/p3_closed_loop.py#L54) 以给定技能与专精位置为主。论文第 5.3 节增加共同候选目标下的选择对照，用统一需求集判断模型能否选到值得学的能力。仅调已有目标的奖励不能证明创造了新的技能类别。
2. **能力变化能否产生有用的新战术。** [顺序组合](../coev_v51/stage1_compatibility.py)与[多角色组合](../coev_v51/stage2_multirole.py)可提供局部机制材料。相同接口做计划与库交叉，新类别单独做移除后重规划。必须区分改用权重和真正改变分工。
3. **新战术是否带来更有用的下一项能力。** 在新旧战术首次产生实际行为差异处复制同一父库，分别收集经历、让上层选择目标、等预算训练，再给相同重规划机会。[已有下行分叉](../coev_v51/stage3_downward_fork.py#L672) 取首个非空模式，需与逐情境执行原计划的实验区分。这一项直接关系到“持续协同演化”的结论。
4. **可选扩展。** 质量多样性搜索、长期遗忘、跨任务迁移和 RWARE 第二环境属于研究设计。没有相应证据时，不在摘要宣称这些方向已取得收益。

## 编辑和复现

[早期稿](paper_draft_v1.md)、[原实验构想](paper_experiments_design.md) 和 [原研究复核](paper_REVIEW) 仅作为历史材料。当前主稿是 [paper.md](paper.md)。主图源文件为两份 SVG。正文文献显示顺序与 [references.bib](references.bib) 一致。

在 RSI-STAR 仓库根目录执行 `python3 -B paper_coev/manuscript/build.py`。构建仅做离线排版，核对文献编号、顺序、网址和公式分隔符，生成正文 PDF 与插图。需要 Python 3.10 以上版本、pypandoc_binary 1.17、typst 0.15.2 和 Noto CJK 字体。当前工作区依赖位于 `paper_coev/.cache/manuscript_libs`，无需启动环境、训练或调用外部模型。
