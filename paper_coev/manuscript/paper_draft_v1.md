# BiCoSkill: Bidirectional Co-Evolution of Grounded LLM Planners and Goal-Conditioned Multi-Agent Skill Libraries

> **中文暂定题名**：**BiCoSkill：面向合作多智能体控制的接地大模型规划器与目标条件技能库双向协同演化**  
> **文档性质**：论文正文初稿（v1，含摘要、引言、相关工作缺陷对比、形式化定义、完整算法 Pipeline 与伪代码，并与 [paper_experiments_design.md](file:///home/ubuntu/.gemini/antigravity/brain/4f6b13c9-bfdc-4164-ae98-efa06be5899e/paper_experiments_design.md) 的双层实验设计无缝衔接）  
> **核验重点**：请重点检查本文对**“上层诊断提目标/奖励 → 底层 PPO/QD 探索局部战术子技能并独立准入 → 能力卡反哺上层重规划 → 最终体现为整局协同胜率跃升”**这一核心逻辑链条的理解是否完全准确。

---

## Abstract（摘要）

### 中文精炼版

在高度随机且部分可观测的合作多智能体控制环境（如 SMACv2）中，现有方法普遍面临两难困境：纯多智能体强化学习（MARL）试图直接从稀疏且高方差的整局胜负信号中端到端学习完整对局策略，样本效率低且难以泛化至未见布局与规模；而现有大模型与强化学习结合（LLM+RL）方法多为**单向开环引导**，既误将底层 RL 当作整局黑箱求解器，又缺乏底层真实执行能力的定量回传，导致上层规划器盲目调用不可靠行为或反复生成脱离物理微操约束的空泛规则。

针对上述问题，本文提出 **BiCoSkill**——一种将**冻结大模型上层规划器**与**底层目标条件技能探索引擎（PPO / Quality-Diversity）**深度耦合的**双向协同演化框架**。BiCoSkill 的核心思想在于解耦“局部战术技能学习”与“整局战略组合”：
1. **向下探索（Upper $\to$ Lower）**：上层 LLM 不要求底层直接赢下整局，而是从残余败局统计中诊断具体战术短板，签发结构化的**子技能探索合同**（明确定义启动条件、局部战术目标、专属短视界奖励函数与终止交回条件）；底层利用置换等变实体注意力网络，通过目标条件 PPO 与质量-多样性（QD）搜索在短视界内专攻该子技能，并挖掘同一目标下的多风格帕累托变体（如“快速集结”与“低损集结”）。
2. **独立准入与向上反馈（Lower $\to$ Upper）**：新探索出的候选技能首先在独立子任务指标（目标成功率、交接步数、血量代价与失败边界）上接受严格准入验收，避免低质技能污染技能库；通过验收的技能连同其结构化**实证能力卡（Empirical Capability Card）**回传上层。
3. **接地重规划与零延迟执行**：上层 LLM 依据实证能力卡与可验证证据指针修订整局技能组合与阶段交接方案，并在运行时编译为**零在线 API 调用、零全局状态泄漏**的确定性分层调度器（配合 Shadow-GRU 状态同步实现平滑交接）。

在 SMACv2 多族基准上的双层验证协议（Tier-1 子技能探索与准入验证 + Tier-2 严格配对整局胜率、2×2 因果交互矩阵、等 Token 接地消融与严格留出 OOD 泛化评测）表明，BiCoSkill 能够在统一真实交互步预算下稳定学出高成功率、可组合的战术子技能，并通过双向闭环在整局胜率与结构泛化上显著超越单 LLM 规划、单 LLM+BC、单向 LLM+RL 及主流 MARL 基线。

### English Draft (Submission-Ready Style)

Cooperative multi-agent control in procedurally generated, partially observable domains such as SMACv2 requires both high-level tactical decomposition and high-frequency decentralized micro-control. Pure multi-agent reinforcement learning (MARL) learns end-to-end policies directly from noisy whole-episode battle outcomes, suffering from severe sample inefficiency and poor structural generalization. Conversely, existing LLM-guided RL approaches typically operate in an *open-loop, one-way* manner: they either treat low-level RL as a monolithic whole-game solver or deploy static symbolic skills without grounded feedback on what low-level controllers can actually achieve, at what cost, and under which failure boundaries.

We propose **BiCoSkill**, a **bidirectional co-evolution framework** that tightly couples a frozen upper-level LLM planner with a lower-level goal-conditioned skill discovery engine powered by PPO and Quality-Diversity (QD) search. Rather than tasking low-level RL/QD with winning full episodes in isolation, BiCoSkill separates *local tactical option discovery* from *whole-battle strategic composition*: (1) **Upper $\to$ Lower:** the LLM diagnoses residual failure modes from empirical battle logs and emits structured **Skill Exploration Contracts** specifying an initiation condition, a short-horizon sub-goal, a task-specific reward function, and a termination/handover predicate; lower-level entity-equivariant PPO and QD explore this sub-task to discover high-performing policies and Pareto-diverse trade-off variants (e.g., fast vs. low-damage regrouping). (2) **Admission & Lower $\to$ Upper:** candidate skills are independently verified on sub-goal success rate, handover latency, resource cost, and failure boundaries before admission into the skill library, returning a compact **Empirical Capability Card** with verifiable evidence pointers. (3) **Grounded Re-Planning & Zero-API Execution:** the frozen LLM revises its whole-battle composition and phase-handover schedule using the grounded capability card, compiling into a deterministic decentralized-obs runtime controller with Shadow-GRU state synchronization and zero online LLM calls. Under a strict equal-budget, paired two-tier evaluation protocol on SMACv2, BiCoSkill demonstrates genuine sub-skill acquisition, super-additive bidirectional synergy, and strong OOD and zero-shot scale generalization over single-LLM planning, LLM+BC, one-way LLM+RL, and state-of-the-art MARL baselines.

---

## 1. Introduction（引言）

### 1.1 问题背景：合作多智能体即时控制的双重挑战

在即时战略微操基准 **SMACv2**（*Ellis et al., NeurIPS 2023*）中，每局游戏的兵种配比、初始出生几何（如镜像分散 `reflect` 与包围 `surrounded`）均程序化随机生成，且每个智能体仅能获取有限视野内的局部观测。要在这类环境中取得高胜率，多智能体团队必须同时驾驭两个截然不同时间尺度的决策层次：
- **宏观战术层（低频、结构化）**：根据开局阵型与兵种构成决定阶段性战术目标——例如分散出生时应先低损集结再接敌，而非分批送死；面对范围溅射单位（如巨像）时需错位散开；交战进入残局阶段需切换集火与拉扯节奏。
- **底层微操层（高频、连续/离散精细配合）**：在每个决策拍内协同完成精确走位、冷却期拉扯、卡射程输出、集火转靶与防卡位——这类高频多体动力学耦合极难用手工或大模型直接写死为静态规则代码。

### 1.2 现有路线的三大核心断层

当前尝试攻克这一难题的两大主流路线均存在根本局限：

1. **纯 MARL / 世界模型 / 无监督角色发现的“端到端整局负担”**：无论是经典 CTDE 算法（QMIX、MAPPO），还是近期顶会 SOTA 如基于动态模型的角色多样化方法 **R3DM**（*ICML 2025*）与解耦多智能体世界模型 **DMAWM**（*ICML 2026*），都要求神经网络在稀疏或高方差的整局胜负信号下一次性学完“开局集结 + 阵型保护 + 交火微操 + 残局收割”全部知识。这不仅导致 400K 步内经典 MARL 胜率徘徊在 15%–20%，而且学出的单一扁平策略缺乏模块化结构，一旦遇到未见出生几何、罕见兵种组合或队伍扩编（5v5 $\to$ 6v6/8v8）便急剧退化。
2. **现有 LLM + RL 的“目标错配”与“单向盲飞”**：
   - 一类工作（如 **COMPASS**, *AAMAS/ICLR 2026*）让 VLM/LLM 直接合成可执行代码技能并在线闭环规划，但在高频复杂微操上触碰了符号代码的天花板（例如在 Zerg 5v5 上仅 16% 胜率），且伴随高昂的在线模型调用与通信开销。
   - 另一类工作（如 **Eureka**, *ICLR 2024*；**L2M2**, *IJCAI 2025*）用 LLM 生成奖励函数或高层子目标来引导底层 RL，但普遍陷入两个误区：其一，**目标尺度错配**——仍让底层 RL 在整局原生战斗奖励上端到端刷胜率，把 LLM 降格为“整局调参器”；其二，**单向开环盲飞**——上层 LLM 提出假设后，底层训练完的技能到底在哪些场景成功率高、耗时多少、掉多少血、在什么边界下会彻底失败，这些实证能力并没有以结构化形式反哺上层，导致上层规划器继续基于先验臆断调用技能。
3. **探索机制的“无质量多样性”与“单一模式坍缩”**：传统无监督技能发现（如 DIAYN）容易产生大量“行为不同但毫无战术价值”的冗余技能（mixed-quality dilemma）；而仅针对单一奖励做常规 PPO 微调又极易坍缩到单一策略模式，无法发掘同一战术目标下的互补权衡（例如：敌远时“低损慢集结”最优，敌逼近时“边打边收拢的快集结”才不至于溃败）。

### 1.3 本文的核心洞察与方法概览

本文提出一个简洁而根本的范式转换：**底层 RL/QD 不应被要求单打独斗去赢下整局，而应作为上层 LLM 的“受控技能探索与能力锻造器”。**

在 **BiCoSkill** 框架下，上层冻结 LLM 与底层神经技能库形成严格的**双向协同演化闭环**：
- **Upper $\to$ Lower（假设提出与局部合同签发）**：上层 LLM 审阅当前系统的整局残余败局统计，精准识别出“靠已有规则/策略解决不了的具体战术缺口”，将其形式化为一份**子技能探索合同** $\omega = \langle \mathcal{I}_\omega, \mathcal{G}_\omega, R_\omega, \beta_\omega \rangle$——指定何时触发、局部目标是什么、纯面向该目标的短视界奖励函数（剥离整局胜负噪声）以及何时交回控制权。
- **Lower Exploration（目标条件 PPO + QD 权衡搜索）**：底层基于置换等变实体注意力网络，在短视界（如 15–24 步）内用 PPO 快速攻克该局部目标，并结合 QD 档案在关键战术权衡维度（如`交接耗时 × 血盾保留率`）上探索多个帕累托非支配变体，补齐 LLM 无法预先精确编码的高频微操知识。
- **Admission Gate & Lower $\to$ Upper（独立准入与实证能力卡反哺）**：每个新探索出的候选技能必须先通过**独立子技能验收**（验证其目标成功率、耗时、血损与适用边界），未达标者被拒收或触发合同修订；达标者准入技能库 $\mathcal{K}_t$，并将其全维实证表现封装为紧凑的**实证能力卡（Empirical Capability Card）**回传上层。
- **System-Level Emergence（接地重规划与整局胜率涌现）**：上层 LLM 读取不断丰富的技能库与实证能力卡，重新编排整局条件路由与阶段交接方案 $P_t$（并编译为零在线 API 调用的本地确定性路由器），使多轮演化后的**整局系统级胜率**显著超越任何单层或单向方法。

### 1.4 本文主要贡献

1. **双层目标子技能协同演化范式（BiCoSkill）**：首次在部分可观测多智能体即时控制（SMACv2）中建立“上层残余败因诊断与子技能合同 $\leftrightarrow$ 底层目标条件 PPO/QD 探索与独立准入 $\leftrightarrow$ 实证能力卡接地重规划”的完整双向闭环，从根本上解决整局端到端 RL 样本低效与单向 LLM-RL 开环盲飞问题。
2. **面向局部战术目标的 QD 帕累托技能发现与独立准入机制**：将 QD 探索从空泛的整局行为网格重构为“同一子技能目标下的代价-效能帕累托权衡搜索”，配合独立子技能验收闸门与失败边界审计，过滤无效探索并向 LLM 注入其先验知识所缺失的精细微操权衡。
3. **可审计的实证能力卡接地与零在线 API 分层执行架构**：提出带 RFC-6901 证据指针校验的紧凑能力卡协议、基于统计显著性闸门的防退化规划综合，以及支持 5v5 $\to$ 6v6/8v8 零样本扩编的置换等变实体网络 + Shadow-GRU 无缝交接执行器（运行时零 LLM 调用、零全局状态读取）。
4. **严格双层配对验证体系与实证发现**：建立涵盖 **Tier-1（子技能目标成功率与 QD 帕累托覆盖）** 与 **Tier-2（严格初态哈希配对整局胜率、2×2 双向因果交互矩阵、等 Token `Grounded vs. Stale` 上层消融及严格留出 OOD 评测）** 的系统评测框架，全面验证双向协同演化相对单 LLM、单 LLM+BC、单向 LLM+RL 及 2025–2026 主流 MARL 基线的显著优势。

---

## 2. Related Work & Comparative Analysis（相关工作与动机对比）

本节围绕四条最紧密相关的研究脉络，严格梳理**历史工作（含 2025–2026 最新顶会）存在的具体缺陷**，并说明这些缺陷如何直接催生了 **BiCoSkill** 的每一项核心设计。

### 2.1 合作 MARL、多智能体世界模型与角色多样性

- **代表工作**：经典 CTDE 值分解与策略梯度方法 **QMIX**（*Rashid et al.*）、**MAPPO**（*Yu et al.*）；置换等变与结构化表示网络 **UPDeT**、**HPN**；以及 2025–2026 顶会前沿——通过动态模型最大化角色-未来轨迹互信息的 **R3DM**（*ICML 2025*）、引入状态建模与对抗探索的 **SMPE**（*ICML 2025*）以及解耦多智能体世界模型 SOTA **DMAWM**（*ICML 2026*）。
- **历史工作缺陷**：
  1. **端到端整局耦合**：所有方法都在整局层面学习扁平策略或隐式角色，缺乏显式可组合的时间抽象（temporal abstraction），面对长程阶段转换（如“先集结 $\to$ 后交战 $\to$ 防溅射”）时信度分配困难；
  2. **无先验冷启动与结构僵化**：在 400K 真实环境步内，无先验的模型无关方法（QMIX/MAPPO）在 SMACv2 上胜率极低（~15%–20%）；即便强如 DMAWM 依赖大量潜在空间想象步与固定维度状态建模，仍难以在无重训情况下零样本泛化到 6v6/8v8 或解释失败原因。
- **本文为何这样设计**：BiCoSkill 保留 CTDE 实体注意力网络的局部微操与零样本扩编优势，但不再让底层从零硬啃整局，而是由上层 LLM 把整局分解为高密度奖励的短视界战术子技能，大幅降低底层 RL 的信度分配难度。

### 2.2 LLM/VLM 引导的强化学习与多智能体规划

- **代表工作**：演化式奖励代码生成 **Eureka**（*ICLR 2024*）；结合 LLM 高层战略规划与 MARL 执行的 **L2M2**（*IJCAI 2025*）；以及直接在 SMACv2 上通过 VLM 闭环规划与代码技能合成实现突破的 **COMPASS**（*AAMAS/ICLR 2026*）。
- **历史工作缺陷**：
  1. **纯符号代码技能的微操天花板与在线开销（COMPASS 等）**：LLM/VLM 生成的规则或代码技能难以刻画复杂多体连续几何配合（如 COMPASS 在 Zerg 5v5 上仅 16%），且在线推理与多跳通信带来极高执行延迟；
  2. **单向奖励整形的目标错配（Eureka / L2M2 等）**：仅在整局层面一次性注入奖励或静态子目标，底层训练结束后缺乏把“技能真实成功率、交接耗时、血损代价和失败边界”回传上层的结构化通道，上层无法据此修正自己的战术调度假设。
- **本文为何这样设计**：BiCoSkill 让 LLM 专注做其最擅长的**战局归因、子技能目标/奖励定义与高层编排**（仅在演化轮次间离线调用，运行时 0 API 延迟），把高频复杂微操交给底层神经网络子技能，并建立强制审计的**实证能力卡**闭环连接上下层。

### 2.3 层次强化学习、LLM 驱动 Option 发现与技能库协同演化

- **代表工作**：经典 **Options Framework**（*Sutton et al.*）；2025–2026 新兴的 LLM 子技能与分层 RL 工作——利用 LLM 为可复用子技能生成稠密奖励与终止条件的 **Skill Discovery Using Language Models** 与 **LDSC**（*2025–2026*）、面向长程多轮任务的双时间尺度规划-执行框架 **HiPER**（*ICML 2026*）、通过递归蒸馏与准入门槛让策略与技能库共同演化的 **SkillRL / SkillBank**（*NeurIPS 2026*）、**SAGE** 与强调因果验证及回滚的 **A2SE**（*2025–2026*）。
- **历史工作缺陷**：
  1. **多集中于单智能体或离散文本环境**：SkillRL、HiPER、SAGE 等主要验证于单智能体文本/网页环境（ALFWorld、WebShop），尚未解决多智能体局部观测协同、高频即时物理交接（隐状态跳变）与高随机对抗环境中的技能组合难题；
  2. **缺少严格的向上反馈因果验证**：多数技能库演化工作只汇报端到端总分，未能通过等 Token 控制实验（`Grounded vs. Stale`）与 2×2 交互矩阵严格证明“上层确实因读懂了底层实证能力而变强”。
- **本文为何这样设计**：BiCoSkill 将 Option 合同 formalization 引入多智能体 SMACv2，设计 **Shadow-GRU 隐状态同步**消除多智能体技能切换跳变，设立**独立 Tier-1 子技能准入闸门**，并以等 Token 能力卡对照和 2×2 因子实验提供顶会级因果证据。

### 2.4 Quality-Diversity (QD) 与层次技能探索

- **代表工作**：**MAP-Elites**、**PGA-MAP-Elites**（*Nilsson & Cully*）；近期将 QD 行为档案与 RL 结合的前沿——将外部行为好奇心注入策略梯度的 **EBC**（*ICML 2025*）以及针对层次技能库解决“混合质量困境”的 **QDOS**（*2025–2026*）。
- **历史工作缺陷**：
  1. **直接把 QD 用于整局策略容易发生行为坍缩或无效多样性**：在复杂多智能体对抗中，用整局平均统计划网格往往导致所有高胜率策略挤在极少数格子里，或者填满“行为不同但必输”的低质格子；
  2. **探索出的技能库与高层语义规划脱节**：传统 QD 输出一堆无语义标签的策略权重，高层规划器仍需从零学一个黑箱元策略去选技能。
- **本文为何这样设计**：BiCoSkill 将 QD 精准锚定在**上层 LLM 给出的单个子技能合同内部**，沿具有明确战术语义的权衡轴（如`完成速度 × 血盾代价`）搜索帕累托精英变体，直接产出带语义标签与实证边界的变体档案供上层 LLM 精准调用。

### 2.5 系统定位对比总表

| 维度 | 纯 MARL (`QMIX/MAPPO/DMAWM/R3DM`) | 在线 VLM 代码规划 (`COMPASS`) | 单向 LLM+RL (`Eureka/L2M2`) | 文本代理技能演化 (`SkillRL/HiPER`) | **BiCoSkill (Ours)** |
|---|---|---|---|---|---|
| **底层学习目标** | 端到端赢整局 | 静态代码/规则 | 端到端赢整局（整形奖励） | 单智能体子任务/提示技能 | **多智能体短视界战术子技能（Option）** |
| **高频微操能力** | 强（但样本低效） | 弱（Zerg 仅 16%） | 中（受整局稀疏信号拖累） | 非实时微操 | **强（实体注意力神经子技能 + PPO）** |
| **底层多样性探索** | 隐式角色（R3DM）或无 | 无 | 无 | 文本经验聚类 | **目标内 QD 帕累托变体搜索** |
| **独立子技能准入闸门** | 无 | 弱/无 | 无 | 有（阈值晋级） | **有（成功率/耗时/代价/失败边界多维审计）** |
| **向上反馈机制 ($\text{L}\to\text{U}$)** | 无 | 原始视觉/轨迹 | 无（单向开环） | 轨迹反思文本 | **紧凑实证能力卡 + RFC-6901 证据指针** |
| **运行时 LLM API 开销** | 0 | 高（在线逐局/多跳） | 0 | 高（在线推理） | **0（离线重规划，运行时确定性路由）** |
| **零样本规模泛化 (5v5$\to$6v6/8v8)** | 多数不支持 | 部分支持 | 取决于网络 | 不适用 | **原生支持（置换等变实体架构）** |

---

## 3. Problem Formulation（问题形式化）

### 3.1 Dec-POMDP 与严格信息边界

我们将合作多智能体即时控制建模为分散式部分可观测马尔可夫决策过程（Dec-POMDP）：$\mathcal{M} = \langle \mathcal{N}, \mathcal{S}, \{\mathcal{A}_i\}_{i=1}^N, P, r_{\text{env}}, \{\mathcal{O}_i\}_{i=1}^N, O, \gamma \rangle$。在每个决策步 $t$，智能体 $i \in \{1,\dots,N\}$ 仅接收局部观测 $o_t^i \in \mathcal{O}_i$ 与合法动作掩码 $m_t^i$；训练阶段集中式 Critic 可使用全局状态 $s_t \in \mathcal{S}$（CTDE），但**执行阶段任何底层技能 Actor 严禁读取 $s_t$**。上层调度器仅读取由所有存活友军局部观测聚合而成的**公开友军摘要** $\phi_{\text{pub}}(\mathbf{o}_t)$（绝不读取隐藏敌方全局真值）。

### 3.2 目标条件多智能体子技能（Goal-Conditioned Option）

区别于传统“整局策略组合”，BiCoSkill 中的每一个底层技能被正式定义为一个六元组多智能体 Option：

$$\omega = \langle \mathcal{I}_\omega,\; \mathcal{G}_\omega,\; R_\omega,\; \beta_\omega,\; \pi_\omega,\; \mathcal{C}_\omega \rangle$$

- **启动条件 $\mathcal{I}_\omega(\phi_{\text{pub}}) \in \{0,1\}$**：定义该技能何时被上层激活（例如开局 5 友军存活且最大间距 $\ge 7$）；
- **显式目标绑定 $\mathcal{G}_\omega(\phi_{\text{pub}}) \mapsto g_\omega$**：激活瞬间由公开友军状态绑定局部战术目标向量 $g_\omega$（如集结点坐标 $(x_g, y_g)$ 与剩余期限比例），作为目标条件输入送入底层神经策略；
- **子技能专属奖励 $R_\omega(\mathbf{o}_t, \mathbf{a}_t, \mathbf{o}_{t+1}; g_\omega)$**：由上层 LLM 在受审计 AST 沙箱内给出的短视界稠密奖励函数，**刻意剥离整局原生战斗胜负奖励（$\alpha_{\text{native}} = 0$）**，专注于高质量完成局部战术目标；
- **终止与交回条件 $\beta_\omega(\phi_{\text{pub}}, \tau) \in \{\text{continue}, \text{success}, \text{fail}\}$**：在有限视界 $H_\omega$ 内，一旦达成目标（如全队连续 2 步进入半径 3.5 且均值血盾 $\ge 0.85$）或触发安全失败/超时，立即终止并将控制权无缝交回上层规划器；
- **分布式神经策略（或 QD 变体集）$\pi_\omega(a_t^i \mid o_{\le t}^i, g_\omega)$**：由底层 PPO/QD 在短视界子任务环境 $\mathcal{M}_\omega$ 中训出的权重集合；
- **实证能力卡 $\mathcal{C}_\omega$**：在独立验证子任务面板上实测得到的定量能力画像（分场景成功率、交接步数分布、血盾代价、安全违约率、失效边界条件）。

### 3.3 双向协同演化双层优化目标

在第 $r \in \{1,\dots,R\}$ 轮演化中，BiCoSkill 交替求解两个耦合优化问题：
1. **底层技能探索与帕累托档案最大化（Inner Problem, Fixed Contract $\omega$）**：在子任务 MDP $\mathcal{M}_\omega$ 中最大化子技能期望回报与 QD 行为档案总分：
   $$\max_{\Pi_\omega}\; \text{QD-Score}(\Pi_\omega;\, \mathcal{M}_\omega) = \sum_{b \in \mathcal{B}_\omega} \mathbb{I}[\text{Succ}(\pi_b) \ge \tau_{\text{admit}}] \cdot Q(\pi_b)$$
   其中 $\mathcal{B}_\omega$ 为该子技能的战术权衡行为空间（如`交接步数 × 血盾保留率`），$\tau_{\text{admit}}$ 为独立准入成功率门槛。
2. **上层接地组合重规划与下轮合同签发（Outer Problem, Fixed Admitted Library $\mathcal{K}_r$）**：冻结 LLM 读取技能库实证能力卡集合 $\mathcal{C}(\mathcal{K}_r)$，生成可执行调度器 $P_r = \mathcal{F}_{\text{LLM}}(\mathcal{C}(\mathcal{K}_r), \mathcal{D}_{\text{dev}})$ 以最大化未见分布下的整局期望胜率，并针对 $(P_r, \mathcal{K}_r)$ 的残余败局分布 $\mathcal{L}_r$ 签发下一轮探索合同 $\Omega_{r+1}$：
   $$\max_{P_r \in \mathcal{P}(\mathcal{K}_r)}\; \mathbb{E}_{\xi \sim \mathcal{D}}\big[\mathbb{I}\big(\text{Win}(P_r, \mathcal{K}_r; \xi)\big)\big]$$

---

## 4. Methodology: The BiCoSkill Pipeline（本文算法全流程详解）

### 4.1 整体架构流程图

```mermaid
flowchart TD
    A["Round r Whole-Game Evaluation on dev_200<br/>(Current Planner P_r + Admitted Library K_r)"] --> B["Residual Failure Diagnosis<br/>(Per-Regime Losses, Multi-Drop, Spread, Early Attrition)"]
    B --> C["Upper-Level Frozen LLM<br/>Synthesizes Structured Skill Contract w = (I, G, R, beta)"]
    C --> D["AST Sandbox & Schema Audit<br/>(Public Obs Only, Bounded Horizon H, Zero Global State)"]
    D --> E["Lower-Level Goal-Conditioned Exploration<br/>(EntityCTDE Actor-Critic + PPO / QD Trade-off Archive)"]
    E --> F{"Tier-1 Independent Skill Admission Gate<br/>(Success Rate, Handover Steps, HP Cost, Safety)"}
    F -- "Rejected / Suboptimal" --> G["Failure Boundary Log<br/>(Feeds Back to Revise Contract / Avoid Pitfalls)"]
    G --> C
    F -- "Admitted (Single or QD Pareto Variants)" --> H["Update Skill Library K_(r+1)<br/>& Build Empirical Skill Capability Card C_(r+1)"]
    H --> I["Upper-Level Frozen LLM Grounded Re-Planning<br/>(RFC-6901 JSON Pointer Verification + Fisher Gate)"]
    I --> J["Compile Zero-API Executable Planner P_(r+1)<br/>(Opening Rules + Phase Handover + Shadow-GRU Sync)"]
    J --> K["Next Round Whole-Game Rollout / Final Paired Test"]
    K -. "Iterative Co-Evolution (r -> r+1)" .-> A
```

---

### 4.2 Stage 1 — 上层残余败因诊断与子技能合同签发（Upper $\to$ Lower）

在每轮演化开始前，系统在冻结开发面板 `dev_200` 上运行当前闭环系统 $(P_r, \mathcal{K}_r)$，汇总所有败局的**纯公开可观测统计**：按开局几何（`compact` / `spread`）、罕见高价值单位数量（`rare0` / `rare1` / `rare2p`）、近远程配比（`melee_heavy` / `balanced` / `ranged_only`）以及时间切片指标（如前 20 拍减员数、首次接敌前队形散度、多单位同时掉血 `multi_ally_drop`）。

冻结 LLM 根据上述诊断报告，指出当前技能库最紧迫的局部战术缺口，并输出严格 JSON 格式的**子技能探索合同**（以首个典型合同 `low_damage_regroup` 为例）：
- **启动条件 $\mathcal{I}_\omega$**：己方 5 单位存活且初始最大距集结点距离 $\ge 7$；
- **目标绑定 $\mathcal{G}_\omega$**：在调用瞬间按友军质心在安全区裁剪得到集结点 $(x_g, y_g)$，固定直至终止；
- **短视界专属奖励 $R_\omega$**（AST 白名单沙箱校验，严禁引用隐藏敌方真值，原生战斗奖励权重 $= 0$）：
  $$R_{\text{regroup}}(t) = \alpha_D (D_{t-1} - D_t) - \alpha_H \max(0, H_{t-1} - H_t) - c_{\text{step}} + r_{\text{succ}} \mathbb{I}_{\text{succ}} - r_{\text{fail}} \mathbb{I}_{\text{fail}}$$
  其中 $D_t$ 为全队距目标半径 $r_0=3.5$ 的超额均值距离，$H_t$ 为全队固定分母归一化血盾均值；
- **终止与超时语义 $\beta_\omega$**：连续 2 步全员进入半径 3.5 且 $H_t \ge 0.85$ 判为**成功交回**；任意单位阵亡、$H_t < 0.85$ 或达到最大视界 $H=24$ 判为**失败终止**（严格 `done=1, bootstrap=0` 截断价值引导，防止跨任务内存污染）。

---

### 4.3 Stage 2 — 底层目标条件 PPO 与 QD 帕累托技能探索（Lower-Level Exploration）

#### 1. 置换等变目标条件实体网络（Goal-Conditioned `EntityCTDEActorCritic`）
为同时兼顾高样本效率、兵种置换不变性与跨规模零样本泛化（5v5 $\to$ 6v6/8v8），底层策略采用共享权重的敌我实体编码器 + 跨实体注意力池化 + GRU 循环骨干：
- **Actor 输入**：单体局部观测 $o_t^i$ + 压缩后的上一动作摘要（7 维定长）+ **上层绑定的目标相对几何特征** $(\Delta x_g, \Delta y_g, x_g, y_g, \tau_{\text{rem}}/H)$；共享 per-enemy 攻击打分头保证对敌方槽位排列严格置换等变且输入维度与单位总数 $N$ 解耦。
- **Critic 输入**：仅在训练期接入全局状态 $s_t$ 与目标向量 $(x_g, y_g, \tau_{\text{rem}}/H)$，配以 `ValueNorm` 归一化与 Huber 截断价值损失。

#### 2. 面向子技能目标的 PPO 优化（摆脱整局稀疏与遗忘陷阱）
与直接用原生奖励微调整局策略不同，子技能 PPO 在**短视界（15–24 步）高频稠密目标奖励 $R_\omega$** 上运行：
- 取消会人为压垮探索轨迹的不可学习低温度缩放锁定（避免 `logit_scale` 锁死在极小值引发采样坍缩）；
- 若子技能从基础策略热启动（而非纯从零训练），引入**退火式 KL 锚定正则**防止早期探索冲毁基础移动/开火能力；若为纯新机动子技能（如 `low_damage_regroup`），则直接从干净初始化按目标奖励快速收敛；
- 定期在独立子任务验证面板上评估确定性目标成功率并保留最佳 checkpoint（而非盲取最后一步权重）。

#### 3. 合同内质量-多样性（QD）帕累托技能探索
为了解决 LLM 事先无法精确预知“速度 vs 血损 / 进攻 vs 稳健”最优折中的问题，BiCoSkill 在单个子技能合同内部运行**真正带搜索闭环的 QD-PPO**：
- **战术语义行为描述符（Task-Specific BD）**：不再使用粗糙的整局平均值，而是按子技能本身的核心权衡定义 2D 行为空间（例如对集结技能采用 $\mathbf{b} = (\text{Normalized Handover Steps},\; \text{HP/Shield Retention})$；对拉扯/防溅射技能采用 $\mathbf{b} = (\text{Effective Attack Rate},\; \text{Ally Dispersion})$）。
- **父代选择-变异-好奇心驱动循环**（借鉴 *PGA-MAP-Elites* 与 *EBC, ICML 2025*）：
  1. 从当前子技能档案的已占格子中按“高质量 + 邻域稀疏度”选择父代权重；
  2. 对合同奖励权重向量（如调整距离进度权重 $\alpha_D$ 与保血权重 $\alpha_H$ 的比例）或叠加轻量档案新颖度好奇心奖励（鼓励轨迹落入未占据的权衡格子），执行短预算 PPO 演化；
  3. 在同一子任务验证面板评测后，仅当新候选在对应格子的目标成功率高于现有精英且满足安全下限时替换入档。
- 最终输出的不是一个黑箱策略，而是一组**覆盖多个战术生态位的帕累托精英变体**（例如 `regroup_fast`：平均 9 步到位、血损 7%；`regroup_safe`：平均 14 步到位、血损仅 2%）。

---

### 4.4 Stage 3 — 独立准入闸门与实证能力卡（Admission Gate & Lower $\to$ Upper）

所有底层探索产物在进入主技能库前，必须通过**Tier-1 独立技能准入审计**：
1. **硬性准入条件**：独立子任务验证面板上目标成功率 $\ge \tau_{\text{admit}}$（且统计显著优于未训练/基础策略），平均代价（血损、安全违约率）不超过合同红线；
2. **拒收与负向反馈**：若某合同在规定预算内无法训出合格技能（或只在极窄条件下有效），闸门将其标记为 `REJECTED / REVISED`，并自动提取其失败边界特征回传上层 LLM（迫使上层放弃不切实际的战术幻想或收紧启动条件，而非强行上线导致整局退化）；
3. **实证能力卡（Empirical Capability Card）构建**：对所有通过准入的新技能及 QD 变体，在 `dev_200` 上补充评测其局部子任务表现与接入基础策略后的整局边际配对表现（救回/丢失局、按开局分桶的胜率与 Wilson 95% CI），打包为固定 Token 预算的紧凑 JSON 能力卡 $\mathcal{C}_r$，并为每个数值字段提供可机器解析的 **RFC-6901 JSON 指针**（如 `#/skills/regroup_safe/by_regime/spread_with_rare`）。

---

### 4.5 Stage 4 — 接地重规划与 Shadow-GRU 零延迟执行（Grounded Re-Planning & Execution）

- **证据接地重规划**：冻结 LLM 仅读取实证能力卡 $\mathcal{C}_r$，输出声明式可执行调度器 $P_r$，包含：
  - **开局条件路由规则（Opening Regime Rules）**：如当开局满足 `spread` 且无巨像近压时调用 `regroup_safe`，敌近压时调用 `regroup_fast`；
  - **局中阶段交接规则（Phase Handover Rules）**：当激活子技能触发终止条件 $\beta_\omega$（成功或超时/危急中止）时，按公开状态交接至下一战术阶段（如战斗/风筝/防溅射子技能或基础策略）；
  - **双保险审计防幻觉与防过拟合**：(1) 所有路由规则引用的 RFC-6901 JSON 指针必须 100% 在能力卡中解析有效；(2) 所有偏离默认策略的路由分支必须通过开发集上的 **Fisher 精确检验与最小净胜差门槛**，避免在噪声小样本上乱切技能。
- **运行时零 API 调用与 Shadow-GRU 无缝交接**：编译后的调度器 $P_r$ 为纯本地确定性状态机，每拍耗时 $<2\text{ ms}$，**零在线大模型请求**。在多智能体技能切换时，执行器维护 **Shadow-GRU 状态同步**：库中各常驻技能的循环隐状态随实际观测与已执行团队动作同步前推，确保从 `low_damage_regroup` 交接至战斗微操技能的那一拍不会出现隐状态归零导致的顿挫与误操作。

---

### 4.6 完整算法伪代码

```text
Algorithm 1: BiCoSkill — Bidirectional Co-Evolution of Grounded Planners and Multi-Agent Skill Libraries
---------------------------------------------------------------------------------------------------------
Input:
  SMACv2 environment M; frozen LLM F_LLM; total real env step budget B_total;
  frozen disjoint panels D_dev (diagnosis & cards) and D_test (unseen final eval);
  number of co-evolution rounds R; admission threshold tau_admit.
Output:
  Admitted skill library K_R and grounded executable planner P_R.

1:  Initialize base policy S_0 (transparent local-obs prior + BC + base RL, deducting demo steps from B_total)
2:  Initialize K_0 <- {S_0}, P_0 <- DefaultPlanner(S_0), used_budget <- B_init
3:  for round r = 0 to R - 1 do
4:      // Step A: Whole-game evaluation & residual failure diagnosis on dev panel
5:      E_dev <- EvaluatePaired(P_r, K_r, D_dev)
6:      Card_r <- BuildEmpiricalCapabilityCard(K_r, E_dev)          // includes RFC-6901 pointers & residual losses
7:
8:      // Step B: Upper -> Lower: LLM proposes targeted sub-skill exploration contract(s)
9:      Omega_(r+1) <- F_LLM.ProposeSkillContracts(Card_r)          // each w = <I_w, G_w, R_w, beta_w>
10:     VerifySchemaAndASTSandbox(Omega_(r+1))                      // strictly public local obs, bounded horizon
11:
12:     // Step C: Lower-level Goal-Conditioned PPO / QD Exploration (Tier-1)
13:     K_(r+1) <- K_r
14:     for each contract w in Omega_(r+1) do
15:         Allocate step budget B_w <= B_total - used_budget
16:         Archive_w <- ExploreSubSkill_QD_PPO(M_w, w, B_w)        // optimizes R_w over short horizon H_w
17:         used_budget <- used_budget + B_w
18:
19:         // Tier-1 Independent Skill Admission Gate (sub-goal success, handover steps, HP cost, failure bounds)
20:         (Admitted_w, AuditReport_w) <- VerifyAndAdmitSkills(Archive_w, w, D_subtask_val, tau_admit)
21:         if Admitted_w is non-empty then
22:             K_(r+1) <- K_(r+1) U Admitted_w                     // add verified skill(s) / QD Pareto variants
23:         end if
24:         RecordSkillAuditAndFailureBounds(Card_r, w, AuditReport_w)
25:     end for
26:
27:     // Step D: Lower -> Upper: Empirical capability card & grounded planner revision
28:     Card_(r+1) <- UpdateCapabilityCardWithNewSkills(K_(r+1), D_dev)
29:     P_(r+1) <- F_LLM.SynthesizeGroundedPlanner(Card_(r+1), K_(r+1))
30:     AssertValidJSONPointersAndFisherGate(P_(r+1), Card_(r+1))   // reject ungrounded / noisy routing rules
31: end for
32: return (P_R, K_R)                                               // final unbiased Tier-2 evaluation on D_test & OOD
```

---

## 5. Experiments & Verification Blueprint（实验验证与结果分析衔接）

本文的实验验证严格遵循**双层架构**，完整实验方案、全部表格模板（Table 1–Table 7）、图表规范、统计检验协议与 2025–2026 基线对照详情见独立文档 [paper_experiments_design.md](file:///home/ubuntu/.gemini/antigravity/brain/4f6b13c9-bfdc-4164-ae98-efa06be5899e/paper_experiments_design.md)。核心验证逻辑与正文第 4 节一一对应：

1. **Tier-1 子技能学习与准入验证（对应 4.2–4.4 节）**：
   - 验证底层 PPO 与 QD 是否真正学会了上层 LLM 提出的局部战术子技能（以独立目标成功率、交接步数、血盾代价、QD 帕累托变体覆盖率及准入/拒收记录为准，不与整局胜率混为一谈）。
2. **Tier-2 主实验整局胜率对比（对应整篇核心目标）**：
   - 在严格同一总真实交互步预算与冻结配对面板上，对比五组核心方法：**BiCoSkill（全方法）** vs **单 LLM 规划** vs **单 LLM+BC** vs **单向 LLM+RL** vs **主流 MARL 基线（QMIX、MAPPO、R3DM ICML'25、DMAWM ICML'26，附 COMPASS AAMAS'26 参考）**。
3. **双向因果与核心机制消融（对应 1.3–1.4 节核心论点）**：
   - **2×2 因子交互矩阵** $(P_0, P_t) \times (K_0, K_t)$ 证明超加性协同交互项 $\Delta_{\text{int}} > 0$；
   - **等 Token 接地消融**（同技能库下 `Grounded` 实证能力卡 vs `Stale` 先验意图卡）证明向上反馈的真实因果增益；
   - **关键范式消融**：`w/o Sub-Skill Goal Rewards (Whole-Game Native Reward Only)` 直接对比“子技能拆解训练再组合”与“端到端原生奖励硬训整局”；外加 `w/o QD Repertoire`、`w/o Admission Gate`、`w/o Shadow-GRU Sync` 与跨 LLM 底座泛化验证。
4. **严格留出 OOD 与零样本扩编泛化**：
   - 在训练前严格剔除目标分布的 **OOD-Spawn**、**OOD-Roster** 与 **零样本 5v5 $\to$ 6v6 / 8v8** 上检验模块化神经子技能组合的结构泛化优势。
