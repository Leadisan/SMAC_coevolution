# 工单 #L-11 终局安全核查回执（2026-12-08 23:00:55，运行时长 0 小时 16 分）

| 项 | 结果 |
|---|---|
| SC2 进程 | 全机 0，其中本工单 0 |
| GPU 计算/训练进程 | 全机 0，其中本工单 0 |
| 看门狗进程 | 0 |
| 本工单其余进程 | 0 |
| 命令行含 rl_v3 / rl_v4 / zerg_rl / l11_ / run_eval 的 Python 进程 | 全机 2，其中本工单 0 |
| `DELIVERY_G10.json` 登记的 8 个文件 SHA-256 未变 | 是 |
| 66 个受保护源码 SHA-256（对照 `terran/g10_logs/sources_after.json`）全部未变 | 是 |
| G-10 登记的 12 个额外人族/接口文件 SHA-256 未变 | 是 |
| 封存面板 t_formal_1..3 / z_formal_1..3 / z_val / sh2 / big1..3：文件大小 / 修改时间 / 状态变更时间相对基线 | 50791 个文件，变化 0，新增 0（本工单脚本从不打开它们，只做 stat；没有运行 test_terran_v3.py） |
| `manifests/t_val.json` 的 SHA-256 相对基线 | 未变 |
| `runs/t_val/` 下的结果标签 | （空） |
| `terran/` 下自开工以来新增或修改的文件 | 0 |
| 其余冻结区（manifests、zerg、zerg_rl、rl_v3 源码）自开工以来被修改的既有文件 | 0 |
| `rl_v4/` 源码自开工以来新增或修改的文件（工单预告 GPT 并行开发 G-11，非本工单所为） | 61：['protoss95_glm_20261125/rl_v4/data.py', 'protoss95_glm_20261125/rl_v4/model.py', 'protoss95_glm_20261125/rl_v4/ppo_train.py', 'protoss95_glm_20261125/rl_v4/rollout.py', 'protoss95_glm_20261125/rl_v4/option_data.py', 'protoss95_glm_20261125/rl_v4/option_rollout.py', 'protoss95_glm_20261125/rl_v4/native_reward.py', 'protoss95_glm_20261125/rl_v4/ctde.py'] |
| 根盘 / 可用 | 2.91 GB（基线 2.93 GB，熔断线 1.5 GB） |
| 数据盘 /home/ubuntu/yunpan 可用 | 202.1 GB（基线 202.2 GB，熔断线 30 GB） |

