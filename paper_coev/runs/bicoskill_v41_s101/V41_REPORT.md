# BiCoSkill V4.1 主实验与四大机制验证报告（官方 SMACv2 `10gen_protoss` 5v5）

- **最后更新**：2026-12-12 07:07:06
- **架构升级**：2-Layer Pre-LN Entity-Interaction Transformer Actor (`d=128, H=4, GRU=256`, 100% 局部观测) + Residual CTDE FP-Critic (`3.2×` 独立学习率) + Anti-Collapse PPO (`rollout=128`, 12-upd Critic Warmup, `ent=0.005→0.0005`, `target_kl=0.025`)
- **总步数账本**：`{'bc_demo_steps': 20096, 'regroup_steps': 49152, 'combat_general_ledger': {'combat_steps': 700416, 'ms_400k_combat': 329728, 'pre_option_steps': 54873, 'total_real_before_specialist': 824537}, 'combat_specialist_ledger': {'combat_steps': 245760, 'pre_option_steps': 18667}, 'fixed_upper_400k_steps': 398976}`

## 1. Tier-1 独立子技能能力曲线（原生胜负奖励 $=0$）

- `regroup` (`K_early` 4K → `K_mature` 49K): 0/64 (0.0%) → **54/64 (84.4%)** (`steps=10.8, hp=92.8%, d12+=77.8%`)

## 2. 全新未见确认面板 `confirm_test_300`（300 局）与全套 OOD / `6v6` 主结果

| 方法 / 里程碑 | 真实步 | `confirm_test_300` (全新未见) | `test_in_dist_200` | `confirm_ood_spawn_150` | `confirm_ood_roster_150` | `confirm_6v6_150` |
|---|---:|---|---|---|---|---|
| Fixed Prior (`LLM-Only`) | 0 | 150/300 (**50.0%**, 44.4–55.6%) | 101/200 (**50.5%**, 43.6–57.4%) | 93/150 (**62.0%**, 54.0–69.4%) | 65/150 (**43.3%**, 35.7–51.3%) | 72/150 (**48.0%**, 40.2–55.9%) |
| V4.1 Transformer BC Init | 20096 | 148/300 (**49.3%**, 43.7–55.0%) | 109/200 (**54.5%**, 47.6–61.3%) | — | — | — |
| Exp-D: Fixed-Upper Lower-Only RL (400K) | 400K | 185/300 (**61.7%**, 56.0–67.0%) | 135/200 (**67.5%**, 60.7–73.6%) | 107/150 (**71.3%**, 63.6–78.0%) | 91/150 (**60.7%**, 52.7–68.1%) | 85/150 (**56.7%**, 48.7–64.3%) |
| **BiCoSkill V4.1 Full (400K 等预算)** | 400K | 224/300 (**74.7%**, 69.5–79.3%) | 142/200 (**71.0%**, 64.4–76.8%) | 111/150 (**74.0%**, 66.4–80.4%) | 91/150 (**60.7%**, 52.7–68.1%) | 101/150 (**67.3%**, 59.5–74.3%) |
| **BiCoSkill V4.1 General+RG (~770K)** | ~770K | 230/300 (**76.7%**, 71.6–81.1%) | 158/200 (**79.0%**, 72.8–84.1%) | 130/150 (**86.7%**, 80.3–91.2%) | 98/150 (**65.3%**, 57.4–72.5%) | — |
| **BiCoSkill V4.1 Full Co-Evolved (~1.0M)** | ~1.0M | 242/300 (**80.7%**, 75.8–84.7%) | 160/200 (**80.0%**, 73.9–85.0%) | 133/150 (**88.7%**, 82.6–92.8%) | 112/150 (**74.7%**, 67.2–81.0%) | 118/150 (**78.7%**, 71.4–84.5%) |

## 3. 四项“下层驱动上层协同演化”核心机制验证（全部在全新 `confirm_test_300` 独立真跑 SC2）

### 3.1 真非退化 2×2 交叉矩阵（共同非空技能接口，四格全部独立执行）
- `(P_early,  K_early )`: 148/300 (**49.3%**, 43.7–55.0%)
- `(P_early,  K_mature)`: 185/300 (**61.7%**, 56.0–67.0%)  *(固定旧上层、下层变强)*
- `(P_mature, K_early )`: 114/300 (**38.0%**, 32.7–43.6%)  *(固定旧下层、强行启用新上层)*
- `(P_mature, K_mature)`: 242/300 (**80.7%**, 75.8–84.7%)  *(完整下层能力 + 能力卡适应上层)*
- **真实交互项 $\Delta_{\text{int}}$**: `+0.3033` (`+30.33pp`)

### 3.2 固定同一更新后技能库 $K_{\text{mature}}$，同一上层规划器接收三类能力卡
- **True $C_{\text{mature}}$ (`P_mature`)**: 242/300 (**80.7%**, 75.8–84.7%)
- **Stale $C_{\text{early}}$ (`P_early`)**: 185/300 (**61.7%**, 56.0–67.0%)  | `True − Stale`: **+86/−29 (+57, p=9.759e-08)**
- **Shuffled $C_{\text{shuf}}$ (`P_shuffled`)**: 180/300 (**60.0%**, 54.4–65.4%)  | `True − Shuffled`: **+86/−24 (+62, p=2.232e-09)**

### 3.3 闭环训练过程干预（等 400K 真实预算）
- **Fixed-Upper + Lower RL (400K)**: 185/300 (**61.7%**, 56.0–67.0%)
- **Bidirectional Closed-Loop (400K)**: 224/300 (**74.7%**, 69.5–79.3%)  | `Closed-Loop − Fixed-Upper`: **+83/−44 (+39, p=0.0006846)**

## 4. 上层能力卡驱动的协调方案摘要

- `P_early`: `['regroup: enabled=False, layouts=[], max_dist=12.0 (sr=0.000, spread_d=-0.050, compact_d=-0.050, d12=0.000)', 'combat_routing: specialist_buckets=[]']`
- `P_mature`: `["regroup: enabled=True, layouts=['spread'], max_dist=99.0 (sr=0.844, spread_d=+0.216, compact_d=-0.134, d12=0.778)", "combat_routing: specialist_buckets=['melee_heavy__no_rare(+0.043)', 'melee_heavy__with_rare(+0.037)', 'balanced__no_rare(+0.035)', 'balanced__with_rare(+0.053)', 'ranged_only__no_rare(+0.333)', 'ranged_only__with_rare(+0.167)']"]`
- `P_shuffled`: `["regroup: enabled=True, layouts=['compact'], max_dist=12.0 (sr=0.844, spread_d=-0.134, compact_d=+0.216, d12=0.250)", 'combat_routing: specialist_buckets=[]']`
