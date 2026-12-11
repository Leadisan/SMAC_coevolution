# 工单 #L-8 环境对局预算账本

| 阶段 | 内容 | 对局数 | 路径（相对 artifacts/） |
|---|---|---:|---|
| A1 评估 | bc_s3_dagger1/model_best.npz 在 nat1 前 1000 局 | 1000 | rl_v3/runs/r0_nat1/bc_dagger1/ |
| A1 评估 | ppo_s3/g10/model.npz 在 nat1 前 1000 局 | 1000 | rl_v3/runs/r0_nat1/ppo_g10/ |
| A3 训练采样 | 4 臂 x 8 代 x 400 条随机轨迹 | 12800 | zerg_rl/runs/r0_ppo/<arm>/gNN/sample/ |
| A3 评估 | 各臂 g04 在 z_dev 300 局 | 1200 | zerg_rl/runs/r0_ppo/<arm>/eval_z_dev_g04/ |
| A3 评估 | 各臂 g08 在 z_dev 300 + z_dev2 300 局 | 2400 | zerg_rl/runs/r0_ppo/<arm>/eval_<split>_g08/ |
| B 训练采样 | Round 1 各组 x 10 代 x 400 条 | 12000 | zerg_rl/runs/r1_explore/ (= rl_v4/runs/r1_explore/) <group>/gNN/sample/ |
| B 评估 | Round 1 终局模型在 z_dev 300 + z_dev2 300（潜变量组每个 z） | 3600 | r1_explore/<group>/eval_<split>/[z<k>/] |
| 预检冒烟 | rl_v4 K=0 零差异 10 局 + K=0/K=4 采集训练路径 | 40 | rl_v4/runs/l8_smoke/（已清理；零差异 10 局的证据保留在 rl_v4/runs/l8_smoke_zerodiff/） |
| 预检冒烟 | B 驱动端到端小规模检查（含续跑） | 120 | rl_v4/runs/l8_smoke_r1/（已清理） |
| 冒烟 | A1 检查点加载 2 局 + A3 驱动采样 4 局 + 评估 2 局 | 8 | .tmp_l8/ 下的冒烟目录（已清理） |

合计新开对局：34168。

只读复用、未新开：冻结 G 的 nat1 1000 局记录（trials/games/nat1/k_kiteafter）、g22 的 nat1 1000 局（rl_v3/runs/hybrid_g22/nat1_g22_neural）、L-7 的 sh1 H1/H2 各 600 局轨迹（rl_v3/runs/hybrid_g22/sh1_H*）、现役与 BEST_Z_EXPERT 的 z_dev/z_dev2 记录、BC 基座 z_dev 300 局。
