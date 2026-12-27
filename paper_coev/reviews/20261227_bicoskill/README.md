# BiCoSkill 论文定位、证据与后续实验

2026-12-27。本文档使用本地实验存档与论文原文，区分已有结果、事后分析和待验证方案。所有新文件均在独立复核目录。没有改动既有草稿、已封存结果或训练任务。

- [11 页 PDF](BiCoSkill.pdf) 和 [可编辑 Markdown](BiCoSkill.md) 含摘要、相关研究、P9 的数学描述与伪代码、两份真实提案、主表、负结果与实验方案。正文第 8、10 节是新提案。
- [复核摘要](summary.json) 和 [复核脚本](evidence.py) 按现有逐局记录重新配对分组，不替代主实验的预先指定检验。
- [制剑 24,576 对](craft_pairs.csv) 与 [先锋分离 1,440 对](smac_pairs.csv) 中 F 为完整反馈，open 为只见起点。delta 为前者减后者。Craft 的时间以动作前初态为 0，未出现的事件记 −1。SMAC 的 link 要求五人存活且先锋距离最近队友不超过 6，intact 表示首次击杀所在步开始时己方五人存活。
- [双波 3 × 720 对](wave_pairs.csv) 的 compare 列分别为 noD、open、noT。phase 记录首次联合动作差异在第二波前、第二波出现后或全程相同。触发增援的动作计入第一波。首个分歧的时点不能单独识别后续贡献。汇总中二位状态标签前一位指完整组，后一位指对照组。OOD 截取原方案每队前 60 局。
- [第二轮可行性核对](exchange.csv) 中 dev 是参加过规划的开发样本。SMAC 只比较两组都已完局的开局。**开发分数不属于新测试结果。**
- [分支组合清单](exchange_plans.jsonl) 与 [生成脚本](prepare_exchange.py) 包含两环境共 120 条记录，existing_node 为空的 60 条仍需补训。清单包括程序、父权重哈希及训练计划标识，后续执行需另建目录并核对运行环境、数据和父节点。清单本身不启动训练。

## 本地证据入口

| 问题 | 直接证据 |
|---|---|
| 原始设想 | [12 月 14 日周报](../../../BiCoSkill周报_20261214.md) · [12 月 21 日周报](../../../weekly_report_曹梓豪_20261221.pdf) · [早期论文稿](../../manuscript/paper.md) · [P5 方法稿](../20261223_positioning/METHOD.md) |
| P5 队友替换、P6 反馈时机、P7 方案消融 | [P5](../../runs/craft_coop_p5/REPORT.md) · [P6](../../runs/craft_coop_p6/REPORT.md) · [P7 Craft](../../runs/craft_coop_p7/REPORT.md) · [P7 SMAC](../../runs/smac_p7/REPORT.md) |
| Gemini P8 的证据范围 | [SMAC 校正复核](../20261224_p8_smac/REPORT.md) · [Craft 中断说明](../../runs/P8_CROSS_ENV_REPORT.md) |
| P9 统一主实验 | [事前协议](../../runs/bicoskill_p9/PROTOCOL.md) · [总表](../../runs/bicoskill_p9/REPORT.md) · [独立复算](../../runs/bicoskill_p9/recheck.py) · [Craft](../../runs/bicoskill_p9/craft/REPORT.md) · [SMAC](../../runs/bicoskill_p9/smac/REPORT.md) |
| P9 方法与执行 | [接口](../../p9/contract.py) · [上层](../../p9/plan.py) · [Craft 部署](../../p9/craft/craft_rules.py) · [Craft 策略](../../p9/craft/adapt.py) · [SMAC 部署](../../p9/smac/features.py) · [SMAC 策略](../../p9/smac/play.py) · [SMAC 学习](../../p9/smac/train.py) |
| Craft 32101 第三轮 | [模型输入](../../runs/bicoskill_p9/craft/32101/calls/113/try_0/prompt.txt) · [输出](../../runs/bicoskill_p9/craft/32101/calls/113/try_0/response.json) · [执行计划](../../runs/bicoskill_p9/craft/32101/plans/113.json) · [结果](../../runs/bicoskill_p9/craft/events.csv) |
| SMAC 31101 第三轮 | [模型输入](../../runs/bicoskill_p9/smac/31101/calls/113/try_0/prompt.txt) · [输出](../../runs/bicoskill_p9/smac/31101/calls/113/try_0/response.json) · [执行计划](../../runs/bicoskill_p9/smac/31101/plans/113.json) · [冻结开关原始记录](../../runs/bicoskill_p9/smac/held/31101/id/) |
| P10 和 P11 的反例 | [P10](../../runs/bicoskill_p10/REPORT.md) · [P11](../../runs/bicoskill_p11/REPORT.md) · [后撤与接应两局](../../runs/bicoskill_p11/cases/REPORT.md) |
| Gemini P12 | [主报告](../../runs/smac_p12/REPORT.md) · [评估与记分代码](../../smac_p12/recheck_p12.py) · [增援逻辑](../../smac_p12/twowave_env.py) · [上层证据](../../smac_p12/coach.py) · [执行轨迹](../../smac_p12/play.py) |

## 复核方法

从 RSI-STAR 根目录执行以下命令。前两项依赖仓库中的原始记录与 NumPy，最后一项还依赖现有论文模板、仓库中的 Pandoc、Typst、PDFium 及中文字体。无需联网、SC2 或 GPU。脚本只重新生成本目录中的复核结果，以及排版用的临时预览。原实验的主表区间与预注册协议保持不变。

    export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    D=paper_coev/reviews/20261227_bicoskill
    Q=baselines/.venv-marl/bin/python
    "$Q" "$D/evidence.py"
    "$Q" "$D/prepare_exchange.py"
    "$Q" "$D/build.py"

归档压缩包只包含本目录的文稿、复核程序与派生数据。原始实验和本地证据链接依赖上述仓库结构。
