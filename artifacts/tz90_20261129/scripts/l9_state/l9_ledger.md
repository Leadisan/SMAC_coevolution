# 工单 #L-9 SC2 对局预算账本（2026-12-08 01:25:01）

| 阶段 | 内容 | 对局数 | 路径（相对 artifacts/） |
|---|---|---:|---|
| A 追踪采集 | BEST_Z_EXPERT 逐拍公开轨迹 z_dev 300 + z_dev2 300 | 600 | tz90_20261129/runs/l9_audit/z_expert_traces/ |
| B1 评估 | 神族加权 BC colossus2x_lw025 在 nat1 前 1,000 局 | 1000 | protoss95_glm_20261125/rl_v4/runs/l9_bc_protoss/ |
| B2 评估 | bc_s3_h128 补 z_dev2 300 + 胜局过滤 BC 两臂各 z_dev 300 + z_dev2 300 | 1500 | protoss95_glm_20261125/rl_v4/runs/l9_bc_zerg/ |
| B2 示范扩充（可选） | BEST_Z_EXPERT 在 z_train_8k 位置 4000..7999 的专家示范 | 4000 | tz90_20261129/zerg_rl/runs/demo_4k_part2/ |
| C 训练采样 | G-8 Round 1 各组 × 10 代 × 400 条轨迹 | 16000 | protoss95_glm_20261125/rl_v4/runs/l9_round1/<组>/gNN/sample/ |
| C 评估 | 各组终局模型在 z_dev 300 + z_dev2 300（潜变量组每个 z） | 4200 | …/l9_round1/<组>/eval_<split>/[z<k>/] |
| D 轨迹复现 | t_v2_conf_nofm 精简逐拍轨迹 t_dev 300 + t_dev2 300 | 600 | tz90_20261129/runs/<split>/l9_audit_t_v2_conf_nofm/ |
| C 命令冒烟 | 阶段 C 各命令上真机冒烟（K=4 轮转采集 4 局 + K=0 采集 2 局，各 1 次极小更新） | 6 | protoss95_glm_20261125/rl_v4/runs/l9_smoke/ |

合计：27906 局。只读复用、未新开：历史 t_v2_conf_nofm / z_v1_clean_fm48 的记录、L-8 Round 1 的 r1_explore 评估、G 示范与 demo_4k、bc_s3_h128 在 z_dev 上的 300 局（L-7）。
