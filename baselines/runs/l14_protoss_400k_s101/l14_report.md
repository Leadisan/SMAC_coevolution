# 工单 #L-14 汇总报告：标准 SMACv2 神族 5v5 官方 MAPPO + QMIX 400K 真实环境步首轮复现

生成：2026-12-10 00:50:22，运行时长 2.33 小时。输出根 `/home/ubuntu/yunpan/RSI-STAR/baselines/runs/l14_protoss_400k_s101`。

原生评估仅为训练期诊断曲线（上游 `test_interval = 100000`、`test_nepisode = 32`）；正式论文主表待 #C-1 统一冻结配对面板重评。

| 运行 | 算法 | 状态 | 训练循环返回 | 环境步（最后落盘的学习器指标；对局统计末次） | 墙钟（分） | 指标行数 | NaN 指标 | checkpoint 数 |
|---|---|---|---|---:|---:|---:|---|---:|
| _smoke_mappo_2k | MAPPO | 未完成（无 training_exit.json） | — | — | — | 0 | 无 | 0 |
| _smoke_qmix_2k | QMIX | 完成 | training_loop_returned | 2021（202） | 0.6 | 14 | 无 | 3 |
| qmix_s101 | QMIX | 完成 | training_loop_returned | 398916（398639） | 56.1 | 2478 | 无 | 12 |

环境步口径（qmix_s101）：`t_max = 400000`，上游循环为 `while runner.t_env <= t_max`，训练循环正常返回即实际消耗的真实环境步**超过 400000**；结束时 t_env 在 400001–400557 之间（终值上游未落盘；达到 400558 时会在该轮末触发测试与保存，而该处没有测试记录）。最后落盘的学习器指标在 398916 步，对局统计（return_mean / battle_won_mean）末次在 398639 步。

## _smoke_mappo_2k：原生 test_battle_won_mean（每 100K 步）

| 环境步 t | test_battle_won_mean |
|---:|---:|
| （无测试记录） | |

训练期 battle_won_mean（最后 40 次记录的均值，噪声大）：nan；末次：—

checkpoint 绝对路径（上游 save_model_interval = min(steps, 100000)）：

## _smoke_qmix_2k：原生 test_battle_won_mean（每 100K 步）

| 环境步 t | test_battle_won_mean |
|---:|---:|
| 202 | 0.0000 |

训练期 battle_won_mean（最后 40 次记录的均值，噪声大）：0.000；末次：0.000

checkpoint 绝对路径（上游 save_model_interval = min(steps, 100000)）：
- `/home/ubuntu/yunpan/RSI-STAR/baselines/runs/l14_protoss_400k_s101/_smoke_qmix_2k/models/qmix_101/202/agent.th`
- `/home/ubuntu/yunpan/RSI-STAR/baselines/runs/l14_protoss_400k_s101/_smoke_qmix_2k/models/qmix_101/202/mixer.th`
- `/home/ubuntu/yunpan/RSI-STAR/baselines/runs/l14_protoss_400k_s101/_smoke_qmix_2k/models/qmix_101/202/opt.th`

## qmix_s101：原生 test_battle_won_mean（每 100K 步）

| 环境步 t | test_battle_won_mean |
|---:|---:|
| 202 | 0.0312 |
| 100385 | 0.0938 |
| 200486 | 0.1875 |
| 300558 | 0.2812 |

训练期 battle_won_mean（最后 40 次记录的均值，噪声大）：0.151；末次：0.167

checkpoint 绝对路径（上游 save_model_interval = min(steps, 100000)；循环在 t_env 越过 t_max（400000）后结束，下一次保存点从 400558 步起，未到，因此没有 t_max 处的 checkpoint）：
- `/home/ubuntu/yunpan/RSI-STAR/baselines/runs/l14_protoss_400k_s101/qmix_s101/models/qmix_101/100385/agent.th`
- `/home/ubuntu/yunpan/RSI-STAR/baselines/runs/l14_protoss_400k_s101/qmix_s101/models/qmix_101/100385/mixer.th`
- `/home/ubuntu/yunpan/RSI-STAR/baselines/runs/l14_protoss_400k_s101/qmix_s101/models/qmix_101/100385/opt.th`
- `/home/ubuntu/yunpan/RSI-STAR/baselines/runs/l14_protoss_400k_s101/qmix_s101/models/qmix_101/200486/agent.th`
- `/home/ubuntu/yunpan/RSI-STAR/baselines/runs/l14_protoss_400k_s101/qmix_s101/models/qmix_101/200486/mixer.th`
- `/home/ubuntu/yunpan/RSI-STAR/baselines/runs/l14_protoss_400k_s101/qmix_s101/models/qmix_101/200486/opt.th`
- `/home/ubuntu/yunpan/RSI-STAR/baselines/runs/l14_protoss_400k_s101/qmix_s101/models/qmix_101/202/agent.th`
- `/home/ubuntu/yunpan/RSI-STAR/baselines/runs/l14_protoss_400k_s101/qmix_s101/models/qmix_101/202/mixer.th`
- `/home/ubuntu/yunpan/RSI-STAR/baselines/runs/l14_protoss_400k_s101/qmix_s101/models/qmix_101/202/opt.th`
- `/home/ubuntu/yunpan/RSI-STAR/baselines/runs/l14_protoss_400k_s101/qmix_s101/models/qmix_101/300558/agent.th`
- `/home/ubuntu/yunpan/RSI-STAR/baselines/runs/l14_protoss_400k_s101/qmix_s101/models/qmix_101/300558/mixer.th`
- `/home/ubuntu/yunpan/RSI-STAR/baselines/runs/l14_protoss_400k_s101/qmix_s101/models/qmix_101/300558/opt.th`

## 终局安全核查回执

| 项 | 结果 |
|---|---|
| SC2_x64 进程（全机） | 0 |
| GPU 计算进程（全机） | 0 |
| 本工单残留进程（看门狗/驱动） | 0 |
| BASELINE_LOCK.json 文件哈希相对开工 | **变了** |
| repos HEAD 与 patch 哈希对照 BASELINE_LOCK.json（含 smacv2 577ab5a2） | 全部一致 |
| launch_baseline.py / resource_gate.py / ood_benchmark.py / common.py 相对开工 | 未变 |
| 66 个受保护源码（对照 rl_v4/g11_logs/protected_sources.json） | 全部未变 |
| 根盘 / 可用 | 5.54 GB（熔断线 1.5 GB） |
| 数据盘可用 | 192.3 GB（熔断线 40 GB） |
| 看门狗事件记录（scripts/l14_state/INCIDENTS.jsonl） | 1 条（ARM_STOP）；ARM_STOP 为误报：日志扫描命中收尾步骤自身日志里报告表头的字面量「NaN 指标」；该分支只处理 rollout / ppo_train 进程，本工单没有此类进程，没有 STOP 标记，未终止任何东西 |

