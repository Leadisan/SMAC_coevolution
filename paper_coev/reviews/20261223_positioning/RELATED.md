# BiCoSkill 文献定位与对照矩阵

[定位与实验证据](README.md) · [方法与公式](METHOD.md) · [BibTeX](references.bib)

## 范围与检索方式

检索记录日期为 2026 年 12 月 23 日。采用有针对性的范围综述，交叉查阅 arXiv 题录、支持全文搜索的论文索引、出版社或会议网站、OpenReview 与项目页。从原周报与已有调研列出的工作起步，向前追溯课程学习、分层协作和伙伴适应，向后检索 LLM 指导的合作训练、可执行程序和技能共同演化。纳入能直接改变下述至少一项判断的工作，重复版本合并，环境论文只用于核对实验范围。检索并非穷尽，不据此宣称首创。

|检索方向|代表性英文检索词|
|---|---|
|课程何时变|multi-agent reinforcement learning, LLM coach, adaptive curriculum, trajectory feedback, learning progress|
|训练对象如何变|cooperative MARL, reward design, action priors, policy shaping, executable code, parameterized controllers|
|上下层如何相互作用|LLM planning, reinforcement learning, bidirectional skill learning, skill-policy co-evolution|
|如何测团队价值|partner competence, teammate curriculum, complementary skills, multi-agent option discovery, skill validation|
|实验载体|Craftax-Coop, MA-Craftax, SMACv2, Overcooked, multi-robot coordination|

表内 41 条 arXiv 记录采用核对过的版本，年份按首次提交计，不代表正式发表时间。另核对 NeurIPS 的 HMASD、ReMAC 项目和 LEHCA、STAR-MARL 的可检索原文片段，共 45 项。提供 42 条可导入题录，其余三项只给出处。重点方法查阅了下文列出的原文段落，其余以论文摘要及可取用的原文为限。检索片段用于辨识相邻研究，不用于推断论文没有做某项实验。没有按不同论文的成功率跨任务排榜。

## 最接近的原文证据

1. [SCALAR §3.2、§4](https://arxiv.org/html/2603.09036v1) 明确描述双向技能闭环，还维护可行性前沿。引用它时应承认单体技能执行证据可以反过来改变后续学习。P5 的“出现频率提高”没有测量数学意义上的可达集合变化。
2. [CRAFT §4、§5](https://arxiv.org/html/2509.14380v3) 涵盖子任务课程、生成可执行奖励、用训练和视觉反馈修订奖励。其分阶段训练与固定奖励对照十分相关。P5 同时让程序提供影响动作打分的候选特征。
3. [LLM-ALSO §3.4–3.5](https://arxiv.org/html/2605.29293v1) 由当前检查点复制分支，比较更新与不更新并决定哪个分支进入下一阶段。P5 的同池排序在试训前锁定，诊断结果不决定主线。不能把“同起点检验”单列为首创。
4. [VIP §5](https://arxiv.org/html/2607.08193v1) 已对比视频、文本与标量引导课程，也允许继续练同一任务。换题从来不应当是判断上层是否有效的必要条件。P5 没有直接拆开轨迹样例与汇总统计的贡献。
5. [COMPASS 方法部分](https://arxiv.org/html/2502.10148v3) 将多模态计划与可执行策略代码结合。[MAESTRO 方法部分](https://arxiv.org/html/2511.19253v2) 在训练阶段共同调整交通环境与奖励。[GARDEN §III–V](https://arxiv.org/html/2610.37926v1) 明确研究跨场景共享奖励程序。由此看，P5 更值得检验的是动态更新的程序如何改变后续 PPO，以及哪些更新可以跨队共享。

## 文献矩阵

### 核心近邻，优先在正文逐项比较

|文献|研究重心|对 BiCoSkill 的含义|
|---|---|---|
|[SCALAR](https://arxiv.org/abs/2603.09036v1) · 2026|根据 RL 轨迹修正符号技能前提与效果，学习神经选项，按可达前沿扩展技能图，在 Craftax 验证。|承认双向技能闭环先例。P5 在合作团队内重写可叠加的动作特征与训练信号，检验比推迟反馈多学到什么。|
|[CRAFT](https://arxiv.org/abs/2509.14380v3) · 2025|分解多机器人协调任务，为子任务生成奖励，用视觉反馈和学习曲线迭代修订，比较有无分阶段训练等变体。|最接近的“教练”工作之一。P5 在相同完整任务内改变谁在什么条件下学习哪些动作关系，同时改变策略表示。|
|[LLM-ALSO](https://arxiv.org/abs/2605.29293v1) · 2026|稀疏回报和行为证据驱动分阶段诊断，提出势函数塑形方案，从同检查点与不变分支短训对比，按门槛晋升。|已覆盖持续诊断、反馈和同起点干预。P5 直接将程序写入可学习策略，额外分支仅用于前瞻判断的离线审计。|
|[VIP](https://arxiv.org/abs/2607.08193v1) · 2026|VLM 从 SMAC 视频推荐下一训练任务，与文本和标量信号比较。留出任务有继续微调。|不能把利用丰富轨迹出题当首创。P5 主要改变程序和训练信号，主要组保持开局采样分布不变。|
|[MAESTRO](https://arxiv.org/abs/2511.19253v2) · 2025|交通控制里由模型按表现生成场景及奖励，底层 MADDPG，部署不需 LLM。|训练期课程与奖励共设计已有先例。应讨论持久保留的条件动作特征及其对执行的影响。|
|[COMPASS](https://arxiv.org/abs/2502.10148v3) · 2025|SMACv2 中用多模态规划、通信和动态代码技能库生成与选择可执行战术。|已有动态代码战术。P5 生成特征及奖励，特征的权重由全员 PPO 在环境中学习。|
|[YOLO-MARL](https://arxiv.org/abs/2410.03997v2) · 2024|在 MARL 训练前一次生成策略、状态解释与规划函数，训练后不用 LLM。|是静态指导的直接参照。P5 的预定组是内部同接口对照，不能写成已复现 YOLO-MARL。|
|[GARDEN](https://arxiv.org/abs/2610.37926v1) · 2026|根据环境、训练和行为证据开发跨情景可迁移的共享奖励程序，在 Overcooked、SMAX 评估。|通用程序本身可能有价值。第五轮同阶段异队重放的强表现值得与之并列讨论。|

### 从课程、奖励到程序对策略的影响

|文献|研究重心|对 BiCoSkill 的含义|
|---|---|---|
|[Teacher–Student Curriculum Learning](https://arxiv.org/abs/1707.00183v2) · 2017|教师根据学生表现选择任务，包括退步的任务。|反馈驱动教学的基础参照。|
|[MAGELLAN](https://arxiv.org/abs/2502.07709v3) · 2025|在扩展的目标空间中预测能力和学习进展，据此优先选目标。|P5 以继续训练后团队成功率评价需求，未显式训练进展预测器。|
|[Skilled Population Curriculum](https://arxiv.org/abs/2302.03429v1) · 2023|依据学生策略设计多智能体课程，结合分层技能、跨人数通信及上下文老虎机。|随策略变化选课程已有非语言参照，应保留强非 LLM 教师。|
|[Eureka](https://arxiv.org/abs/2310.12931v2) · 2023|语言模型迭代搜索奖励代码，用 RL 得到控制策略。|不能把可执行奖励生成作为唯一创新。|
|[Incentive-Aware Reward Design](https://arxiv.org/abs/2603.24324v5) · 2026|固定诊断工具测个体激励和信用分配，LLM 修订奖励，按任务回报选取。|可比较奖励和状态动作结构两条影响路径。|
|[Hierarchical Task Environments](https://arxiv.org/abs/2509.04731v3) · 2025|提出由 LLM 构造分层任务环境以引导探索与学习的框架。|将概念性分层任务设计与实证的训练时反馈分开。|
|[ULPS](https://arxiv.org/abs/2606.06673v1) · 2026|按不确定性调节语言模型动作建议与 PPO 策略的融合。|策略层注入先验已有研究。P5 的系数可学、可正可负，且训练与部署均无需逐步调用语言模型。|
|[HuGo](https://arxiv.org/abs/2609.30594v2) · 2026|用数值轨迹、图像修订高层策略代码，低层全身控制器冻结。|检验持续学习的执行器和只改高层代码的差别。|
|[Code to Control](https://arxiv.org/abs/2609.38733v1) · 2026|模型设计反应式程序结构，用环境反馈做无导数参数搜索。|结构与参数分工也有先例。P5 通过 PPO 联合更新基础策略与程序特征权重。|

### 队友、技能发现、协作和控制

|文献|研究重心|对 BiCoSkill 的含义|
|---|---|---|
|[Hierarchical Cooperative MARL with Skill Discovery](https://arxiv.org/abs/1912.03558v3) · 2019|底层发现可区分技能，高层依团队回报选择互补潜技能。|跨队友技能互补本身已有直接研究。|
|[IARO](https://arxiv.org/abs/2512.24827v3) · 2025|利用智能体间的相对表示与同步性发现协调的多智能体选项。|P5 不具有离散选项的独立持续执行和终止机制。|
|[LDSC](https://arxiv.org/abs/2503.19007v1) · 2025|语言子目标、选项学习与复用、动作策略分层。|不能把子目标与技能复用直接当成新贡献。|
|[Hierarchical Control in Multi-Agent Games](https://arxiv.org/abs/2606.20014v3) · 2026|由 LLM 为团队调度预训练 RL 专用技能。|比较用现有技能与为下一批训练创造学习结构。|
|[TERIM](https://arxiv.org/abs/2612.00471v1) · 2026|预设四个专家解码器，奖励课程训练后由高层选择，SMACv2 中记录实际选择。|明确 P5 没有四槽，但有固定观测、角色、动作和表达式原语。|
|[Curriculum Learning for Cooperation](https://arxiv.org/abs/2312.11768v1) · 2023|在 Overcooked 中比较不同熟练程度队友及其课程对个体和团队学习的作用。|队友能力影响学习已有先例。P5 测固定搭档替换后某个特定训练干预的增量。|
|[Adaptively Coordinating with Novel Partners](https://arxiv.org/abs/2511.12754v1) · 2025|学习搭档策略的潜在表示，在交互中推断并适应其行为。|区分部署时适应与轮间再训练收益。|
|[Other-Play](https://arxiv.org/abs/2003.02979v3) · 2020|利用对称性减少自博弈约定导致的跨伙伴失配。|重放另一队训练程序不等于直接与陌生搭档组队。|
|[SayCan](https://arxiv.org/abs/2204.01691v2) · 2022|用已学技能价值判断自然语言计划的可执行性。|能力影响部署可行性。P5 问题是能力如何影响下一段训练的回报。|
|[Voyager](https://arxiv.org/abs/2305.16291v2) · 2023|自动课程、可执行程序库与反馈改进结合。|程序积累已有前例，需说明网络在交互中具体学什么。|

### 协同演化与技能价值的相邻工作

|文献|研究重心|对 BiCoSkill 的含义|
|---|---|---|
|[SkillRL](https://arxiv.org/abs/2602.08234v2) · 2026|经验蒸馏为分层技能库，结合自适应检索与语言策略的递归演化。|不能笼统说现有 LLM 技能学习缺少双向演化。|
|[COSPLAY](https://arxiv.org/abs/2604.20987v1) · 2026|决策代理学习行动和检索，技能库代理从轨迹提炼、修订技能与契约。|P5 的执行者是直接作用于环境的多个神经策略。|
|[HACE](https://arxiv.org/abs/2610.16078v1) · 2026|专用模型与语言代理借助已验证提升相互训练，调整交互方式。|区分双方参数均学与冻结模型持续改写外部程序。|
|[HiMAC](https://arxiv.org/abs/2603.00977v2) · 2026|语言代理长程任务中宏观蓝图与微观执行交替适应。|不能以分层或交替更新本身主张新颖性。|
|[ACE](https://arxiv.org/abs/2506.02522v1) · 2025|LLM 对 RL 轨迹修订动作和信用分配，RL 生成经验反向微调 LLM。|使用 LLM 与 RL 双向演化术语时需交代上层究竟改了什么。|
|[Co-Evolving Skill Generation and Policy Optimization](https://arxiv.org/abs/2606.08755v1) · 2026|在同一任务和检索语境下比较增加候选技能前后的回报，验证技能增量。|区分当下提供信息的价值与相同后续训练预算下的团队学习价值。|
|[ReSkill](https://arxiv.org/abs/2606.01619v2) · 2026|根据失败改写有条件触发的技能，组内比较版本，并自适应选取。|条件化和版本比较均有先例。|
|[SPyCE](https://arxiv.org/abs/2607.13854v2) · 2026|多模态轨迹提炼为分层技能，在强化学习中更新技能库与策略。|技能库和策略同时变化这一概念并不独有。|
|[CODA](https://arxiv.org/abs/2610.20845v1) · 2026|检验技能库改动后共同训练策略的脆弱性。|解释为什么还要保留版本交叉和重放。|
|[EvoTeam](https://arxiv.org/abs/2610.39813v2) · 2026|用执行经验共同调整语言代理的团队组织、交互规则与个体技能。|把差别落在环境中全员策略学习和受控的训练价值检验。|
|[CoEvolve](https://arxiv.org/abs/2610.33539v1) · 2026|用反事实轨迹协调记忆和多智能体协作的变化。|轨迹反事实本身已有研究，P5 用实际重新训练分支衡量训练收益。|

### 实验载体与外推边界

|文献|研究重心|对 BiCoSkill 的含义|
|---|---|---|
|[Craftax](https://arxiv.org/abs/2402.16801v2) · 2024|面向开放式强化学习的高吞吐基准。|提供任务背景，不能直接与本实验制剑率比较。|
|[Multi-Agent Craftax](https://arxiv.org/abs/2511.04904v1) · 2025|引入多智能体及 Craftax-Coop 的异构角色和交易。|P5 使用其引擎上的定制任务，不能写为整个官方基准的总体成绩。|
|[SMACv2](https://arxiv.org/abs/2212.07489v2) · 2022|程序化场景和部分可观测性挑战。|区分同分布新开局、结构变化和跨任务泛化。|

### 补充的四个直接参照

|文献与核对范围|可确认的关联|应保留的区别|
|---|---|---|
|[HMASD，NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/c276c3303c0723c83a43b95a44a1fcbf-Abstract-Conference.html)，会议摘要|分层发现团队和个体技能，上层顺序分配技能。|P5 以显式特征和门控表达候选协作行为。|
|[ReMAC，作者项目页](https://remac-manicraft.github.io/)|上层优化个体和团队奖励群体，下层 MARL 学控制。|仅有上下层优化与多智能体奖励还不够。|
|[LEHCA，Scientific Reports](https://www.nature.com/articles/s41598-026-54971-6)，论文检索片段|语义子目标、奖励和动作掩码引导 QMIX。|P5 合法掩码由环境接口确定，程序在可行动作上增加可学习分数。|
|[STAR-MARL，OpenReview 稿](https://openreview.net/pdf?id=iffKu4q0xr)，论文检索片段|用子任务树、课程奖励和训练轨迹估计候选改进。|P5 另按同样实际训练预算验证前瞻判断。|

## 可用于论文的相关工作小结

分层多智能体学习已研究团队与个体技能发现及协同选择。大模型进一步支持从表现生成课程、修订奖励、更新代码库，并可用 RL 执行证据纠正高层技能规格。针对这些重叠，我们聚焦一个更具体的问题。在既定交互预算下，执行证据在训练的哪个阶段进入上层设计过程，会怎样影响后续团队表现？我们将角色条件、动作特征和训练奖励写在同一套可修改程序中，由多个执行者在共享任务中持续学习。通过预定课程、仅末轮更新、连续更新和跨队重放，分别研究反馈时机与反馈来源。再以固定搭档替换和等预算重训检验能力变化如何影响某项训练的团队价值。

