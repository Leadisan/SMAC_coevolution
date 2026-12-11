# 工单 #L-15 汇总报告：神族 5v5 标准面板冻结 + 官方 QMIX / MAPPO 同台配对评估 + BiCoSkill V2 Round 0

生成：2026-12-10 17:06:53，运行时长 3.12 小时。输出根 `/home/ubuntu/yunpan/RSI-STAR/baselines/runs/l15_protoss_v2_s101`。

## 1. 结论

- 冻结面板：5 个面板齐全且通过 validate_panel（manifest `/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/v2_protoss_400k_s101/panels/manifest.json`）。
- test_in_dist_200 严格配对：5 支结果全部通过 assert_paired，initial_state_hash 200/200 一致。
- 官方 MAPPO 405K：训练循环正常返回，评估 401499 步权重。
- BiCoSkill V2 Round 0：完成，消耗 159,996 / 400,000 预算口径。
- 终局安全核查：全部通过（第 7 节）。

### 过程说明与观察（手写）

**与工单预期不一致的地方**

1. **prompt bundle 的位置**：工单写的是 `prompt_bundles/round0/`；上游 `export_llm_prompt_bundle` 实际写成 `prompt_bundles/prompt_bundle_round0_grounded.json` 与 `prompt_bundle_round0_stale.json`。内容齐全（2,106 / 2,093 字符，char_ratio 1.0062）。我没有改上游代码，也没有另建目录复制；Gemini 签发 Round 1 时请按实际路径读取。
2. **耗时**：面板评估每 200 局约 11 分钟，每 120 局约 7 分钟。官方两支共 6 次评估用了 49 分钟（工单估 QMIX 3 次约 8 分钟）；Round 0 用了 71 分钟（估 35–45 分钟），其中 7 次 200 局面板评估占约 56 分钟，S0_base PPO 训练 14 分钟。全程 2 小时 57 分，在 4.0 小时软守卫内。
3. **SC2PATH**：环境块里的 `/home/ubuntu/yunpan/StarCraftII` 在本机不存在，实际安装在 `RSI-STAR/StarCraftII`。四个工具（`paper_coev/config.py`、`sc2_worker_proc.py`、`vec_env.py`、`baselines/common.py`）都自行改写成正确路径，环境块按铁律逐字保留。
4. **上游覆盖临时目录**：`baselines/common.runtime_env()` 把启动器与评估器的 SC2 子进程 `TMPDIR` 指到 `baselines/.tmp_g12`，`paper_coev/config.py` 把自己指到 `paper_coev/.tmp`。两处都是开工前已存在的目录，都在数据盘上。
5. **Round 0 的预算**：按上游默认口径，Round 0 只用总预算的 40%：示范 16,524 步 + S0_base 143,472 步 = 159,996 步，其余留给后续轮次。

**值得注意的结果（不下结论）**

- 两个官方基线在 OOD 面板上的胜率不低于 in-dist：QMIX 为 27.5% / 32.5% 对 16.0%，MAPPO 三个面板都在 16% 左右。原因未查。
- QMIX 与 MAPPO 不是等步数比较：QMIX 用的是 L-14 的 300,558 步权重（L-14 没有 400K 权重），MAPPO 是 401,499 步。
- (P0, K0) 与 S0_base 单策略在 dev 上的结果逐项相同（115/200，行为统计一致）；test 面板只评估了 (P0, K0)，没有单独评估 S0_base。
- 上游训练期原生测试与冻结面板评估不是同一口径：QMIX 300K 处原生 28.1%（32 局）对面板 16.0%；MAPPO 400K 处原生 25.0% 对面板 15.5%。

**我这边出的问题**

- 启动时三行启动命令并行执行，驱动和收尾链因日志目录尚未建好而没有起来（看门狗已起）。约 40 秒后发现并串行重起；T0 以看门狗的启动时刻为准。
- 汇总脚本的笔误：初稿 4 处（未定义变量、计数口径写错、未格式化的 `%%`、括号不匹配）在启动 SC2 之前的试跑中发现并修正；收尾前重新生成报告时又发现 1 处（列表拼接把手写说明拆成逐字一行），已修正。

**根盘写入核查**

- 用 `find / -xdev -newermt <T0>` 扫描根文件系统（17:00 前后）：自开工以来变化的路径全部来自其他代理与编辑器的工具目录（`.codex`、`.vscode-server`、`.antigravity-hub-server`、`.gemini`、`pyright-*`、`mcp-*` 等），没有本工单进程产生的文件。根盘可用 5.14 GB（开工）→ 5.07 GB。
- 驱动内的第一次汇总步骤被我自己的退出码逻辑记成“失败”（把“驱动和看门狗还活着”算作未通过）。改为显式区分后重跑，记为完成；收尾链最后那一次是严格判定。
- `ps aux | grep SC2_x64` 会把我自己的监控命令行数进去，汇总脚本改为只认可执行文件名。
- 收尾链卡了约 6 分钟：驱动 17:01:20 正常结束，但我挂在后台的等待器是在加载过环境文件的 shell 里循环 `sleep`，它的子进程带着本工单标记，看门狗要等这些进程全部退出才退出。停掉等待器后收尾链走完；对结果无影响。


## 2. 冻结面板（`paper_coev/runs/v2_protoss_400k_s101/panels/`）

| 面板 | 局数 | regime | study | suite | 兵数 | 首局 seed | case 集 sha256（前 12 位） | 文件 sha256（前 12 位） |
|---|---:|---|---|---|---:|---:|---|---|
| dev_200 | 200 | protoss | main | development | 5 | 700000 | 7d2e043621bc | 88462ae00acc |
| test_in_dist_200 | 200 | protoss | main | main_test | 5 | 710000 | 7bf97f8a164b | 0060fd4b82fd |
| test_ood_spawn_120 | 120 | protoss | generalization | ood_spawn | 5 | 720000 | cf54e80dc598 | 5c3d6f36da5e |
| test_ood_roster_120 | 120 | protoss | generalization | ood_roster | 5 | 730000 | 4987af060147 | 366d950c4797 |
| test_ood_scale_6v6_100 | 100 | protoss | generalization | ood_scale_6v6 | 6 | 740000 | f070cbe927fd | eb9caa61839e |

冻结后文件变化：0。

## 3. 冻结面板胜率（Wilson 95% CI；逐局 RequestRestartGame，确定性策略）

| 方法 | dev_200 | test_in_dist_200 | test_ood_spawn_120 | test_ood_roster_120 | test_ood_scale_6v6_100 |
|---|---|---|---|---|---|
| 官方 QMIX（L-14，300558） | — | 32/200 = 16.0% [11.6–21.7] | 33/120 = 27.5% [20.3–36.1] | 39/120 = 32.5% [24.8–41.3] | — |
| 官方 MAPPO（401499 步） | — | 31/200 = 15.5% [11.1–21.2] | 19/120 = 15.8% [10.4–23.4] | 20/120 = 16.7% [11.1–24.3] | — |
| LLM-Only | 106/200 = 53.0% [46.1–59.8] | 101/200 = 50.5% [43.6–57.4] | — | — | — |
| Shared LLM-Prior BC | 94/200 = 47.0% [40.2–53.9] | 102/200 = 51.0% [44.1–57.8] | — | — | — |
| BiCoSkill r0 (P0, K0) | 115/200 = 57.5% [50.6–64.1] | 121/200 = 60.5% [53.6–67.0] | — | — | — |
| S0_base 单策略 | 115/200 = 57.5% [50.6–64.1] | — | — | — | — |

官方 MAPPO 只在 3 个 5v5 面板上评估（按工单）；QMIX 固定输入维度，不跑 6v6；BiCoSkill Round 0 只评估 dev_200 与 test_in_dist_200。

## 4. 官方训练运行（`baselines/launch_baseline.py`，seed 101，GPU 0）

| 运行 | 算法 | 状态 | 训练循环返回 | 环境步（学习器指标末次；对局统计末次） | 墙钟（分） | 指标行数 | NaN 指标 | checkpoint 步数 |
|---|---|---|---|---|---:|---:|---|---|
| _smoke_mappo_2k | MAPPO | 完成 | training_loop_returned | 2223（422） | 0.5 | 27 | 无 | [422] |
| mappo_s101_405k | MAPPO | 完成 | training_loop_returned | 404108（404108） | 54.9 | 3788 | 无 | [401499, 301151, 200787, 100442, 422] |

环境步口径（mappo_s101_405k）：`t_max = 405000`，上游循环按 t_env 越过 t_max 才结束，训练循环正常返回即实际消耗的真实环境步**超过 405000**；终值上游未落盘，最后落盘的学习器指标在 404108 步。

mappo_s101_405k 训练期原生 test_battle_won_mean（每 100K 步，仅作诊断）：

| 环境步 | test_battle_won_mean |
|---:|---:|
| 422 | 0.0000 |
| 100442 | 0.0000 |
| 200787 | 0.0312 |
| 301151 | 0.1562 |
| 401499 | 0.2500 |

评估所用权重：
- QMIX：`/home/ubuntu/yunpan/RSI-STAR/baselines/runs/l14_protoss_400k_s101/qmix_s101/models/qmix_101/300558`
- MAPPO：`/home/ubuntu/yunpan/RSI-STAR/baselines/runs/l15_protoss_v2_s101/mappo_s101_405k/models/mappo_101/401499`

## 5. BiCoSkill V2 Round 0（Entity-CTDE，`paper_coev/runs/v2_protoss_400k_s101/`）

预算口径 400,000：LLM 先验示范 16,524 步 + S0_base PPO 143,472 步 = BiCoSkill 实际消耗 **159,996 步**（coev_state.json 的 bicoskill_steps_used）。

BC 蒸馏：{"arch": "entity", "bc_action_acc": 0.9541, "bc_loss": 0.1448, "bc_temperature": 1.5, "calibrated_logit_scale": 0.24371203780174255, "ckpt_path": "/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/v2_protoss_400k_s101/shared_llm_prior_bc/model_final.pt", "demo_win_rate": 0.508, "elapsed_s": 78.3, "entropy_scope": "held-out demonstration episodes; no guarantee on unseen distributions", "env_steps_used": 16524, "epochs_run": 69, "n_demo_episodes": 250, "train_action_acc": 0.9854101538658142, "v_loss": 0.1702, "validation_action_acc": 0.9541348814964294, "validation_ce": 0.14478987455368042, "validation_normalized_entropy": 0.5, "validation_raw_entropy": 0.8873646855354309, "validation_v_loss": 0.170170858502388, "weight_decay": 0.0001}。

QD 指标：{"best_skill_wr": 0.575, "cov_ge_45": 0.04, "cov_ge_55": 0.04, "cov_ge_60": 0.0, "cov_ge_65": 0.0, "mean_pairwise_bd_l2": 0.0, "mean_skill_wr": 0.575, "n_occupied_cells": 1, "n_skills": 1, "n_total_cells": 25, "oracle_union_wins": 115, "oracle_union_wr": 0.575, "pairwise": {}, "qd_score": 0.575}。

| 方法 | dev_200 | test_in_dist_200 |
|---|---|---|
| LLM-Only | 106/200 = 53.0% [46.1–59.8] | 101/200 = 50.5% [43.6–57.4] |
| Shared LLM-Prior BC | 94/200 = 47.0% [40.2–53.9] | 102/200 = 51.0% [44.1–57.8] |
| BiCoSkill r0 (P0, K0) | 115/200 = 57.5% [50.6–64.1] | 121/200 = 60.5% [53.6–67.0] |
| S0_base 单策略 | 115/200 = 57.5% [50.6–64.1] | — |

能力卡 `cards/card_r0_grounded.json`：grounded_empirical_v1，round 0，基础技能 S0_base，1611 字符（stale 版 1517 字符），card_sha256 `f808a9afc81b95a8`。

| 技能 | dev 胜局 | dev 胜率 | Wilson 95% CI | 分桶（胜局/局数） |
|---|---|---:|---|---|
| S0_base | 115/200 | 57.5% | 50.6–64.1% | compact_no_rare：44/68；compact_with_rare：28/44；spread_no_rare：25/42；spread_with_rare：18/46；rare0：69/110；rare1：39/76；rare2p：7/14；balanced：55/114；melee_heavy：57/74；ranged_only：3/12 |

当前规划器 P0 在 dev 上的分桶：compact_no_rare 44/68；compact_with_rare 28/44；spread_no_rare 25/42；spread_with_rare 18/46。

Round-0 产物：coev_state.json、cards/card_r0_grounded.json、cards/card_r0_stale.json、prompt_bundle_round0_{grounded,stale}.json（上游写在 prompt_bundles/ 下，不是工单写的 prompt_bundles/round0/ 目录）。

| prompt bundle（`prompt_bundles/`） | 字节 | sha256（前 16 位） |
|---|---:|---|
| `prompt_bundle_round0_grounded.json` | 2106 | 1cfa68b05c6f1bf6 |
| `prompt_bundle_round0_stale.json` | 2093 | b4847a19cf07c7b4 |

bundle 对齐（coev_state.json）：grounded 2106 字符，stale 2093 字符，char_ratio 1.0062，compact_ratio 1.0062。

## 6. 严格配对校验（test_in_dist_200）

| 方法 | 胜局 | 胜率 | Wilson 95% CI（文件内） | Wilson 95% CI（本脚本复算） | 带 64 位 initial_state_hash 的局数 | strict_restart 局数 |
|---|---|---:|---|---|---:|---:|
| 官方 QMIX（L-14，300558） | 32/200 | 16.0% | 11.6–21.7% | 11.6–21.7% | 200 | 200 |
| 官方 MAPPO（401499 步） | 31/200 | 15.5% | 11.1–21.2% | 11.1–21.2% | 200 | 200 |
| LLM-Only | 101/200 | 50.5% | 43.6–57.4% | 43.6–57.4% | 200 | 200 |
| Shared LLM-Prior BC | 102/200 | 51.0% | 44.1–57.8% | 44.1–57.8% | 200 | 200 |
| BiCoSkill r0 (P0, K0) | 121/200 | 60.5% | 53.6–67.0% | 53.6–67.0% | 200 | 200 |

| 配对（A 对 B） | hash 一致 | B 赢 A 输 | B 输 A 赢 | 净差 | 精确 McNemar p（双侧） |
|---|---:|---:|---:|---:|---:|
| 官方 QMIX（L-14，300558） 对 官方 MAPPO（401499 步） | 200/200 | 22 | 23 | -1 | 1 |
| 官方 QMIX（L-14，300558） 对 LLM-Only | 200/200 | 75 | 6 | +69 | 2.911e-16 |
| 官方 QMIX（L-14，300558） 对 Shared LLM-Prior BC | 200/200 | 78 | 8 | +70 | 1.524e-15 |
| 官方 QMIX（L-14，300558） 对 BiCoSkill r0 (P0, K0) | 200/200 | 95 | 6 | +89 | 1.066e-21 |
| 官方 MAPPO（401499 步） 对 LLM-Only | 200/200 | 79 | 9 | +70 | 4.152e-15 |
| 官方 MAPPO（401499 步） 对 Shared LLM-Prior BC | 200/200 | 84 | 13 | +71 | 6.926e-14 |
| 官方 MAPPO（401499 步） 对 BiCoSkill r0 (P0, K0) | 200/200 | 100 | 10 | +90 | 8.01e-20 |
| LLM-Only 对 Shared LLM-Prior BC | 200/200 | 24 | 23 | +1 | 1 |
| LLM-Only 对 BiCoSkill r0 (P0, K0) | 200/200 | 46 | 26 | +20 | 0.02446 |
| Shared LLM-Prior BC 对 BiCoSkill r0 (P0, K0) | 200/200 | 44 | 25 | +19 | 0.02949 |

官方 QMIX 对 MAPPO 在两个 OOD 面板上的同法配对：
- test_ood_spawn_120：hash 一致 120/120，净差 -14，p = 0.02882
- test_ood_roster_120：hash 一致 120/120，净差 -19，p = 0.002563


Wilson 区间复算与结果文件内 ci95 的最大绝对差：4.75e-05（差异来自文件内 ci95 只保留 4 位小数）。

## 7. 终局安全核查回执

| 项 | 结果 |
|---|---|
| SC2_x64 进程（`ps aux \| grep SC2_x64`） | 0（/proc exe 口径 0） |
| GPU 计算进程 | 全机 0，GPU 0 上 0 |
| 看门狗进程 | 0 |
| 本工单残留进程（不含本汇总脚本） | 0 |
| BASELINE_LOCK.json 哈希相对开工未变，且等于 DELIVERY_C1.json 登记值 | 是 / 是 |
| DELIVERY_C1.json 哈希相对开工未变 | 是 |
| DELIVERY_C1.json 登记的 24 个文件（交付文件 + 未改动的 baselines 核心）sha256 | 全部一致 |
| 各仓库 HEAD / patch 哈希对照 BASELINE_LOCK.json | 全部一致 |
| 66 个受保护源码 SHA-256 | 66 个，变化 0 |
| paper_coev/ 顶层与 baselines/ 顶层既有脚本、patches/ 相对开工 | 44 个文件，变化 0，新增 0 |
| paper_coev/ 下本轮 run 目录之外的新文件 | 0 |
| L-14 QMIX 300558 权重 SHA-256 相对开工 | 是 |
| 5 个冻结面板文件 SHA-256 相对冻结时 | 全部未变 |
| api_calls | 0（驱动不向任何步骤进程传递 API key / token；本工单用到的 21 个脚本中没有网络客户端 import：无） |
| 根盘 / 可用 | 5.07 GB（熔断线 1.5 GB） |
| 数据盘可用 | 192.4 GB（熔断线 30 GB） |
| 驱动回收的本工单遗留 SC2 / 超时步骤 | 0 |

看门狗事件（`scripts/l15_state/INCIDENTS.jsonl`）：0 条。

## 8. 驱动步骤

| 步骤 | 状态 | 用时 | 备注 |
|---|---|---:|---|
| p0_baseline | done | 5 s |  |
| p0_check_env | done | 5 s |  |
| p0_lock | done | 5 s |  |
| p0_panels | done | 5 s |  |
| p0_panels_chk | done | 5 s |  |
| p1_qmix_in_dist | done | 640 s |  |
| p1_qmix_spawn | done | 390 s |  |
| p1_qmix_roster | done | 420 s |  |
| p2_smoke_mappo | done | 40 s |  |
| p2_smoke_chk | done | 5 s |  |
| p2_mappo | done | 3300 s |  |
| p2_pick | done | 5 s |  |
| p2_mappo_in_dist | done | 670 s |  |
| p2_mappo_spawn | done | 395 s |  |
| p2_mappo_roster | done | 415 s |  |
| p3_round0 | done | 4275 s |  |
| z_wrapup | done | 5 s |  |
