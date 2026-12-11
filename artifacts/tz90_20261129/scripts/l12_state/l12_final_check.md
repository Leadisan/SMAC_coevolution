# 工单 #L-12 终局安全核查回执（2026-12-09 06:00:10，运行时长 5 小时 53 分）

| 项 | 结果 |
|---|---|
| SC2 进程 | 全机 0，其中本工单 0 |
| GPU 计算/训练进程 | 全机 0，其中本工单 0 |
| 看门狗进程 | 0 |
| 本工单其余进程 | 0 |
| 命令行含 rl_v3 / rl_v4 / zerg_rl / l12_ / option_rollout 的 Python 进程 | 全机 0，其中本工单 0 |
| 66 个受保护源码 SHA-256（对照 g11_logs/protected_sources.json）全部未变 | 是 |
| G-11 回执（DELIVERY_G11.json）登记的 35 个文件 SHA-256 未变 | 是 |
| G-7 / G-8 / G-9 原回执未变（对照 g11_logs/protected_sources.json 记录的哈希） | 是 |
| 确认与封存面板（z_val、t_val、z_formal_1..3、t_formal_1..3、sh2、big1..3）：文件大小 / 修改时间 / 状态变更时间相对基线 | 50792 个文件，变化 0，新增 0（本工单脚本从不打开它们，只做 stat） |
| 冻结区（rl_v3、trials、zerg_rl、zerg、manifests）自开工以来被修改的既有文件（排除本工单输出与新增的 3 个清单） | 0 |
| terran/ 下自开工以来新增或修改的文件（工单预告 GPT 并行新增 t_v3.py，非本工单所为） | 0 |
| 根盘 / 可用 | 2.86 GB（基线 2.90 GB，熔断线 1.5 GB） |
| 数据盘 /home/ubuntu/yunpan 可用 | 198.1 GB（基线 202.1 GB，熔断线 30 GB） |

