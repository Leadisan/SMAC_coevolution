**SMAC 上下层协同研究：近期相似工作与本轮实验定位**

检索日期：2026-11-17；范围：2024 年至检索日可取得的论文原文、arXiv 与作者仓库。以下为针对本研究的近期检索，不是系统综述；表中实验是论文报告结果，不是本地复现。

当前最直接的奖励接口近邻是 Regime-Conditional Stabilisation；SMAC 战术指导近邻是 LEHCA；技能库闭环近邻是 COMPASS。三者分别研究奖励权重、战术指导、代码技能，不能视为同一种上下层协同演化。[Regime 原文](https://arxiv.org/html/2607.04470v1)、[LEHCA 原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13434813/)、[COMPASS 原文](https://arxiv.org/html/2502.10148v3)

**六篇工作对照。**

| 工作与日期 | 真实实验平台及底层 | 反馈闭环与上层更新 | 对本研究的启示 |
|---|---|---|---|
| Regime-Conditional Stabilisation；2026-07-05 | SMAC `3m`、MPE、LBF；QMIX，另有探索性 VDN | 人工固定特征，LLM 输出有界 JSON 权重；比较动态、分阶段冻结、EMA 更新，明确冻结 LLM 参数 | 与有限奖励模板权重接口最接近；重点是奖励更新稳定性，不是发现可组合技能。[原文 §4.1](https://arxiv.org/html/2607.04470v1) |
| LEHCA；2026-05-25 | 原生 SMAC；QMIX | 周期性生成子目标、奖励规则及动作约束；随可见态势重规划，未报告上层参数训练或技能库增生实验 | “LLM 战术引导底层 MARL”已有直接先例，需进一步证明新技能与高层适应的独立作用。[原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13434813/) |
| GARDEN；2026-10-27 | **SMAX，不是原生 SC2 SMAC**；MAPPO | LLM 检查代码、训练记录和行为，迭代奖励程序，再冻结奖励用于新场景；未报告 LLM 参数更新 | 已有底层训练反馈驱动奖励搜索；迁移对象是奖励程序，不是已训练技能库。[原文 §III–IV](https://arxiv.org/html/2610.37926v1) |
| VIP；2026-07-09 | 原生 SMAC；MAPPO | 底层训练→策略视频与胜率→VLM 推荐下一任务→继续训练；算法更新策略与课程，未报告 VLM 参数更新 | 已有训练课程闭环；未见地图结果包含后续训练，不能称为零样本泛化。[原文 Algorithm 1、§5.2](https://arxiv.org/html/2607.08193v1) |
| COMPASS；初版 2025-02-14，v3 为 2026-05-05 | SMACv2；Python 技能代码执行 | 执行反馈→反思→生成或修改代码技能→重新调用；未报告 LLM 参数训练 | 有技能库与规划闭环，但不是通过底层 PPO 学习神经控制技能。[原文 §4](https://arxiv.org/html/2502.10148v3) |
| SkillRL；初版 2026-02-09，v2 为 2026-10-07 | **非 SMAC**：ALFWorld、WebShop、搜索任务 | 失败轨迹触发语言技能库更新，决策 LLM 经 SFT、GRPO 更新 | 同时演化技能知识与 LLM 策略，但技能是语言知识，不是 SMAC 原始动作控制策略。[原文 §3](https://arxiv.org/html/2602.08234v2) |

**已核对的实验范围。**

LEHCA 正式发表于 Scientific Reports 16, 23832，DOI 为 10.1038/s41598-026-54971-6；正文报告 5 个随机种子、8 张 SMAC 地图对比 QMIX。QPLEX、MAVEN、MAPPO 对照只覆盖 4 图，规则指挥／人工奖励／GRU 指挥的 LLM 隔离对照只覆盖 3 图；不能写成 8 图全面胜过其他算法。[出版社页面](https://www.nature.com/articles/s41598-026-54971-6)、[正文表 1、4、6](https://pmc.ncbi.nlm.nih.gov/articles/PMC13434813/)

LEHCA 在 `2s3z` 的最终胜率低于 MAVEN，在 `2m_vs_1z` 低于 QPLEX；学习效率和最终胜率必须分别比较。其数据声明承诺公开代码，但本次未从正文核实到仓库链接。[正文表 4 与数据声明](https://pmc.ncbi.nlm.nih.gov/articles/PMC13434813/)

GARDEN 使用 JaxMARL 的 SMAX 重实现，不能把搜索镜像中的“SMAC”直接当成原生 SC2 实验；论文比较的是冻结奖励在新场景中从头训练策略的效果。其候选与探测预算相同，但不同奖励设计条件的 LLM 调用数不同，不能称为所有成本完全相同。[原文 §IV、表 V](https://arxiv.org/html/2610.37926v1)

Regime-Conditional Stabilisation 的冻结／平滑结论针对其离策略 QMIX 奖励更新设置，不能直接推断本轮固定权重、同策略 PPO 的性能；两者的控制器和奖励构造均不同。[原文 §4](https://arxiv.org/html/2607.04470v1)、[本轮实现](README.md)

**完整书目信息与代码出处。**

1. **Regime-Conditional Stabilisation of LLM-Augmented Cooperative Multi-Agent Reinforcement Learning**。
   作者：Faid Keddouri, Sohaib Houhou, Aissa Boulmerka, Nadir Farhi。
   日期：2026-07-05；arXiv 预印本，本次未核验会议接收。[论文](https://arxiv.org/abs/2607.04470)

2. **A hierarchical multi-agent reinforcement learning framework with high-level guidance from large language models**。
   作者：Jinyin Bai, Wei Zhu, Xiangchen Wang, KaiYang Kou, Shiluo Guo, Shuhong Liu, Dong Li, Tianjin Ni, Jinji Zhou, Yihao Zhong。
   日期：2026-05-25；Scientific Reports 正式期刊论文。[论文](https://www.nature.com/articles/s41598-026-54971-6)、[公开全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13434813/)

3. **GARDEN: Generalist Autonomous Reward Design Through Evidence Navigation for Cooperative Multi-Agent Reinforcement Learning**。
   作者：Dogan Urgun。
   日期：2026-10-27；arXiv 预印本，本次未核验会议接收。[论文](https://arxiv.org/abs/2610.37926)、[作者仓库](https://github.com/DoganUrgun/GARDEN)

4. **Open-ended Multi-agent Autocurricula via Visual Inspection of Policies with Multi-modal LLMs**。
   作者：Lorenzo Pantè, Andrea Fanti, Roberto Capobianco。
   日期：2026-07-09；arXiv 预印本，本次未核验会议接收。[论文](https://arxiv.org/abs/2607.08193)

5. **Closed-Loop Vision-Language Planning for Multi-Agent Coordination**。
   作者：Zhiyuan Li, Wenshuai Zhao, Joni Pajarinen。
   日期：初版 2025-02-14；本文比较 v3，2026-05-05；本次不据 arXiv 页面认定主会接收。[论文](https://arxiv.org/abs/2502.10148)
   论文所链项目页存在，但本次未从其 Code 链接核实到可用仓库，不以项目页代替代码公开证据。[作者项目页](https://stellar-entremet-1720bb.netlify.app/)

6. **SkillRL: Evolving Agents via Recursive Skill-Augmented Reinforcement Learning**。
   作者：Peng Xia, Jianwen Chen, Hanyang Wang, Jiaqi Liu, Kaide Zeng, Yu Wang, Siwei Han, Yiyang Zhou, Xujiang Zhao, Haifeng Chen, Zeyu Zheng, Cihang Xie, Huaxiu Yao。
   日期：初版 2026-02-09；v2 为 2026-10-07。arXiv 与作者仓库标注 NeurIPS 2026，本次未核验官方会议论文集，不将作者标注写成独立核验的会议接收。[论文](https://arxiv.org/abs/2602.08234)、[作者仓库](https://github.com/aiming-lab/SkillRL)

**当前实验完成什么，还缺什么。**

本轮由研究者固定撤退掩护任务、角色、目标和终止条件，LLM 在训练前一次选择三个有限奖励模板的权重，底层 PPO 学习最多 8 步的原始动作策略；对照组权重为零。它检验辅助奖励引导，不等同于 LLM 自主提出新任务，也尚无新技能入库和高层更新实验。[本轮实现与合同](README.md)

当前三个辅助量是距离、合法攻击选择、健康损失代理，不能由代理回报提高直接推断整局胜率提高；它们也不是 Regime 文中的完整势函数奖励构造，不能借用其策略不变性论证。[本轮奖励定义](README.md)、[Regime §3–4](https://arxiv.org/html/2607.04470v1)

“LLM 给奖励＋底层 RL”本身已有直接先例。本轮可作为可追溯的小预算消融起点，尚不能据此主张新的完整协同演化算法。[LEHCA](https://pmc.ncbi.nlm.nih.gov/articles/PMC13434813/)、[Regime](https://arxiv.org/html/2607.04470v1)、[本轮实现](README.md)

更有区分度的候选方向是“识别现有技能不足→生成训练任务→学习并独立验证新技能→更新技能描述→高层重新组合技能”，但这一闭环的作用尚待实验证明。应与已有代码技能闭环、课程闭环和语言技能演化分别比较，而不是只改变方法名称。[COMPASS](https://arxiv.org/html/2502.10148v3)、[VIP](https://arxiv.org/html/2607.08193v1)、[SkillRL](https://arxiv.org/html/2602.08234v2)

下一步实验应补充人工奖励／等权或随机权重对照，区分“奖励有用”和“LLM 选得更好”；再固定底层比较技能反馈前后的高层部署，固定高层比较新旧底层能力，并测试历史技能保持、跨地图迁移和相同预算下的整局胜率。这是本研究的后续设计建议；LEHCA 已使用人工奖励与非 LLM 指挥对照。[LEHCA 表 6](https://pmc.ncbi.nlm.nih.gov/articles/PMC13434813/)

无需微调 LLM 也可以研究通过技能描述、课程或持久知识更新形成的上层适应；是否形成协同演化，要看反馈是否使上层后续决策持续改进，以及双方增益是否经过分离验证。一次固定权重调用尚未提供这种证据，参数冻结也不等于不存在知识更新。[VIP Algorithm 1](https://arxiv.org/html/2607.08193v1)、[COMPASS §4](https://arxiv.org/html/2502.10148v3)、[本轮实现](README.md)
