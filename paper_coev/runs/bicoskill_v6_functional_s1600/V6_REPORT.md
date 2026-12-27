# BiCoSkill V6：四类异构功能技能上下层协同演化主实验报告

- **运行目录**：`/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v6_functional_s1600`；**模型**：`gemini-4-neon-medium`；**起点主干**：`V5.3 Fixed-R6 (859,592 steps)`
- **严格等预算总原生步（含前缀+技能+交接续跑）**：`adaptive=470,232`，`static=464,045`，`gen_eq_budget=471,040`

## 1. 封存盲测主表（`v6_blind_test_300` + OOD + 零样本 `6v6`）
| 方法 | 启用技能数 | `blind_300` | `ood_spawn_150` | `ood_roster_150` | `blind_6v6_150` |
|---|---:|---|---|---|---|
| `backbone_base` | 0 | **231/300 (77.0%)** [71.9–81.4%] | 122/150 (**81.3%**) | 91/150 (**60.7%**) | 118/150 (**78.7%**) |
| `gen_eq_budget` | 0 | **239/300 (79.7%)** [74.8–83.8%] | 114/150 (**76.0%**) | 93/150 (**62.0%**) | 128/150 (**85.3%**) |
| `static_functional` | 1 | **228/300 (76.0%)** [70.9–80.5%] | 119/150 (**79.3%**) | 96/150 (**64.0%**) | 119/150 (**79.3%**) |
| `unconstrained_functional` | 0 | **231/300 (77.0%)** [71.9–81.4%] | 122/150 (**81.3%**) | 91/150 (**60.7%**) | 118/150 (**78.7%**) |
| `bicoskill_v6_full` | 0 | **231/300 (77.0%)** [71.9–81.4%] | 122/150 (**81.3%**) | 91/150 (**60.7%**) | 118/150 (**78.7%**) |

## 2. 严格配对检验（`blind_300`，Holm-4 校正）
| 对比 | 净胜（救回/丢掉） | 差值 (pp) | 95% CI (pp) | 双侧 $p$ | Holm-4 $p$ |
|---|---:|---:|---|---:|---:|
| `bicoskill_v6_full_vs_backbone_base` | `+0` (`+0/−0`) | **+0.00** | [+0.00, +0.00] | 1 | 1 |
| `bicoskill_v6_full_vs_gen_eq_budget` | `-8` (`+27/−35`) | **-2.67** | [-7.67, +2.33] | 0.37415 | 1 |
| `bicoskill_v6_full_vs_static_functional` | `+3` (`+11/−8`) | **+1.00** | [-1.67, +4.00] | 0.64761 | 1 |
| `bicoskill_v6_full_vs_unconstrained_functional` | `+0` (`+0/−0`) | **+0.00** | [+0.00, +0.00] | 1 | 1 |

## 3. 自适应功能技能演化记录（`adaptive` R1→R3）
| Round | Skill Name | Class | Target Scope | Support Mode | Total Native Steps | Decision | `dev_calib_150` |
|---:|---|---|---|---|---:|---|---:|
| R1 | `r1_spread_balanced_rally` | `opening_pre` | `spread_balanced` | `none` | 159,074 | **disable** | 120/150 (80.0%) |
| R2 | `r2_spread_balanced_endgame_clutch` | `phased_handover` | `spread_balanced` | `none` | 154,099 | **disable** | 120/150 (80.0%) |
| R3 | `r3_spread_balanced_peel_kite` | `cross_role_parallel` | `spread_balanced` | `none` | 157,059 | **disable** | 120/150 (80.0%) |
