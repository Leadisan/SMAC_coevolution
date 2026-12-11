# 工单 #L-9 终局安全核查回执（2026-12-08 01:33:14，总耗时 5 小时 32 分）

| 项 | 结果 |
|---|---|
| SC2 进程 | 全机 0，其中本工单 0 |
| GPU 计算/训练进程 | 全机 0，其中本工单 0 |
| 看门狗进程 | 0 |
| 本工单其余进程 | 0 |
| 命令行含 rl_v3 / rl_v4 / zerg_rl / l9_ / run_eval 的 Python 进程 | 全机 1，其中本工单 0 |
| 66 个受保护源码 SHA-256（G-8 登记值）全部未变 | 是 |
| rl_v4 交付文件相对 G-8 回执未变 | 否：变了 4 个（bc_filtered.py、mi.py、ppo_train.py、reward_sandbox.py），全部是 DELIVERY_G9.json 登记为自身修改的文件；本工单对 rl_v4 源码零改动 |
| rl_v4 现状与最新回执 DELIVERY_G9.json 登记的每个文件一致 | 是 |
| DELIVERY_G8.json 与复验前一致（复验后已原样恢复） | 是 |
| 封存正式面板 t_formal_1..3 / z_formal_1..3 / sh2 / big1..3 自开工以来被修改的文件 | 0 |
| 冻结区（rl_v3、trials、zerg_rl、zerg、terran、manifests）自开工以来被修改的既有文件（排除本工单输出与缓存） | 0 |
| 根盘 / 可用 | 2.95 GB（开工 2.88 GB，熔断线 1.5 GB） |
| 数据盘 /home/ubuntu/yunpan 可用 | 204.8 GB（开工 208.0 GB，熔断线 30 GB） |

