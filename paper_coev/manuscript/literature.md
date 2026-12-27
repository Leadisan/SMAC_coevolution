# BiCoSkill 的文献依据与研究定位

[回到正文](paper.md) · [先导实验与写作说明](README.md) · [文献库](references.bib)

## 从已有结论走到研究问题

**为什么要让规划者决定学什么。** 在协作任务里，两个成员同时改变行为才可能取得收益，单个成员的尝试却可能失败。语言模型可以从任务目标出发，先提出值得联合尝试的行为，降低盲目搜索的成本。是否节约了环境交互，要与同预算的非语言目标选择比较。

**为什么还要让技能学习改变规划者。** 语言模型提出的配合可能对当前成员过于困难，也可能在训练后过于保守。下层实际探索出的速度、适用范围和协作方式提供了修正先验的依据。技能一旦改变，某些原来要求多人参与的工作可能由一个角色完成，团队于是有机会把另一名成员用于新的任务。

**为什么需要再走一轮。** 新战术会改变各角色遇到的局势。这个变化能否让团队找到更有用的下一项能力，是本文与一次性技能训练、末轮重新规划之间最值得检验的差别。

## 经典多智能体方法的局限应当怎样表述

| 问题 | 一手文献与证据 | 对论文的约束 |
|---|---|---|
| 训练一定困难吗 | [QMIX，ICML 2018](https://proceedings.mlr.press/v80/rashid18a.html) 通过价值分解处理联合决策。[MAPPO，NeurIPS 2022](https://papers.nips.cc/paper/2022/hash/9c1535a02f0ce079433344e14d910597-Abstract-Datasets_and_Benchmarks.html) 在多类协作任务上显示出有竞争力的样本效率。 | 训练成本取决于任务、实现和超参数。主比较需要训练充分的基线。 |
| 为什么需要引导联合探索 | [MAVEN，NeurIPS 2019](https://proceedings.neurips.cc/paper_files/paper/2019/file/f816dc0acface7498e10496222e9db10-Paper.pdf) 第 3 节分析特定收益结构与价值表示限制下的探索问题。[多智能体自动课程，ICLR 2020](https://openreview.net/pdf?id=SkxpxJBKwS) 展示了竞争产生新策略与新学习压力。 | 将动机落在协调所需的联合行为难以被发现。即使有稠密奖励，这一问题仍可能出现。 |
| 是否难以迁移 | [DT2GS，NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/f7d3cef7ff579f2f903c8f458e730cae-Paper-Conference.pdf) 第 4.2 节检验未微调的任务迁移。[HiSSD，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/18374cc223b6c8141f5d5fd08436499c-Abstract-Conference.html) 区分共享与特有技能。[BiKT，NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/b7a55b1fa8f2500299e1af3562a1191d-Abstract-Conference.html) 同时迁移个体技能与团队战术。 | 跨任务可复用性已有实证。可以进一步问，当已有技能及其组合仍无法满足新需求时，怎样主动获取缺失能力。 |
| 是否存在灾难性遗忘 | [RPG，IJCAI 2025](https://ijcai.org/proceedings/2025/759) 在顺序学习中研究旧任务能力随新任务训练下降的问题。 | 未见新场景上表现差属于泛化问题。经过新任务训练再测旧任务，才有条件讨论遗忘。应同时回测原有控制器与现行调度策略。 |
| SMAC 能否直接证明泛化 | [SMAC，AAMAS 2019](https://www.ifaamas.org/Proceedings/aamas2019/pdfs/p2186.pdf) 聚焦局部观测下的协作控制。[SMACv2，NeurIPS 2023](https://papers.neurips.cc/paper_files/paper/2023/hash/764c18ad230f9e7bf6a77ffc2312c55e-Abstract-Datasets_and_Benchmarks.html) 指出旧基准部分任务可用仅与时间相关的策略取得一定成绩，引入程序化生成。 | 未见随机实例、训练前留出的结构、跨领域独立重训分别报告。 |

## 语言模型能为技能学习带来什么

- [Voyager，TMLR 2024](https://openreview.net/pdf/625b7da181479e7642abce270739da66290f0fa3.pdf) 展示了根据进展安排任务、积累代码技能以及在新世界复用。图 9 与附录 B.3 单独替换代码生成模型。它给出了模型选择会影响探索效果的具体例子。
- [ELLM，ICML 2023](https://proceedings.mlr.press/v202/du23f/du23f.pdf) 让模型依据观测建议目标并以目标达成引导探索。附录 D、表 4 和图 11 表明提示变化影响建议的合适程度，建议质量与学习表现之间并非简单对应。[Sclar 等，ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/6c0e99d736da621403018ca7b32b1a4d-Abstract-Conference.html) 的提示格式敏感性实验属于少样本语言任务，不能直接外推控制任务的效应大小。
- [BOSS，CoRL 2023](https://proceedings.mlr.press/v229/zhang23a/zhang23a.pdf) 第 4.2.1 节、表 3 和图 6 给出关键反例。随机串联扩库速度更快，最终任务表现却落后。对 BiCoSkill，优先观察新能力是否解决反复出现的团队困难，比统计技能条目数更有解释力。
- [Language Guided Skill Discovery，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/dae30ba63ca043588cdf804bbba295ed-Abstract-Conference.html) 用提示限定语义探索空间。人给定的目标范围、模型在范围内选择的任务、强化学习自主发现的策略需要分别说明来源。

## 哪些相近方法已经有反馈

| 工作 | 经验实际改变什么 | 本文需要单独验证什么 |
|---|---|---|
| [Eureka，ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/70c26937fbf3d4600b69a129031b66ec-Abstract-Conference.html) 与 [LLM-ALSO，预印本](https://arxiv.org/abs/2605.29293) | 训练反馈用于迭代奖励或修订学习信号，后者包含多智能体学习的候选验证。 | 在奖励模板固定时，改变下一项能力目标本身是否有价值。 |
| [L2M2，IJCAI 2025](https://www.ijcai.org/proceedings/2025/0012.pdf) 与 [Hösch 等，预印本](https://arxiv.org/abs/2606.20014) | 前者结合子任务分派与多智能体执行，校验格式及可用性并反馈。后者让上层调度预训练的团队策略。 | 一个合法子任务仍可能超出当前能力。需要比较重排已有能力和投入交互学习新能力。 |
| [MaestroMotif，ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/2dc5a0faac8102fd47363795f71126ee-Abstract-Conference.html) 与 [Agentic Skill Discovery，Robotics and Autonomous Systems 2026](https://doi.org/10.1016/j.robot.2025.105248) | 已涉及语言指定技能、学习局部控制、组合或逐步增加能力。 | 某个角色新学到的能力是否改变队友的任务，使团队需要学习此前不紧迫的互补技能。 |
| [SCALAR，预印本](https://arxiv.org/abs/2603.09036) 与 [CODE-SHARP，公开稿](https://arxiv.org/abs/2602.10085v4) | 前者在 Craftax 用 RL 轨迹反向修正符号技能规格。后者通过层次奖励程序复用前置技能，持续发展技能集合。 | 在同时行动的多个成员之间，技能的适用性还取决于队友策略与机会成本。需验证团队重组对下一轮学习目标的影响。 |
| [COMPASS，公开稿](https://arxiv.org/abs/2502.10148v3) 与 [SkillMAS，预印本](https://arxiv.org/abs/2605.09341) | 前者在 SMACv2 用视觉语言模型、代码技能与通信闭环修订计划。后者共同调整语言智能体的可复用流程和组织。 | 比较在相同信息下改写上层程序和让团队用交互学习新控制能力。区分组织调整、控制能力增强及两者的持续耦合。 |

## 建议如何陈述贡献

最接近的竞争解释有三个。只要保持下层持续训练，最后重排一次就够了。只要给出实测表格，一个统计选择器就能找到同样的战术。只要迭代奖励，固定学习方向也能取得同样效果。正文第 5 节为每种解释设置了对照。只有相应对照支持后，才可以把观测到的改善归因于持续协同演化、语言模型的特定贡献或主动选择学习方向。
