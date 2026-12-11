# BiCoSkill Closed-Loop Verification Report (`protoss` 5v5, `240,000` Real Env Steps)

- **Run directory**: `/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/protoss_240k_s101`
- **Environment**: Official SMACv2 `10gen_protoss` (5v5, `difficulty=7`, `obs_own_pos=True`, `use_unit_ranges=True`, `step_mul=8`)
- **Fairness / Information Boundary**: ZERO private handcrafted skills (`G`, `BEST_Z_EXPERT`, `zerg_fm.so` NOT used); LLM-Prior BC uses ONLY the transparent 30-line `LLM-Only` local-obs heuristic (`16,856` real demo steps strictly deducted from the `240,000` budget!); decentralized local-obs GRU actors; upper planner reads strictly public allied local obs (`state` NEVER read at execution time).
- **Equal-Budget Accounting**: Scratch MAPPO = `240,000` steps; Eureka-Prior One-Way = `16,856 + 223,144 = 240,000` steps; BiCoSkill Full 2-Round = `16,856 + S0(83,944) + S1(50,400) + S2(38,400) + S3(50,400) = 240,000` steps.
- **Training Seed**: `101` (single-seed closed-loop verification; multi-seed replication `3–5 seeds` planned for camera-ready tables).
- **Wall-Clock Time**: `80.8 min` on `14` persistent warm-reset SC2 workers + 1 × RTX 4090.

## 1. Main Same-Environment Comparison (`test_in_dist`, 160 Unseen Paired Episodes)

| Method | Total Real Env Steps | Unseen `test_in_dist` Win Rate (95% CI) | Mean Return | Paired vs `LLM-Only` | Paired vs `Eureka-Prior` |
|---|---:|---:|---:|---|---|
| LLM-Only (Zero-RL Textbook Prior) | 0 | 99/160 **61.9%** (54.1–69.0%) | 17.61 | — | +45/−24 (+21, p=0.0154) |
| LLM-Prior BC Init (Distilled Prior, Pre-RL) | 16,856 | 57/160 **35.6%** (28.6–43.3%) | 16.14 | +12/−54 (-42, p=0.0000) | +20/−41 (-21, p=0.0099) |
| Scratch MAPPO (Tabula-Rasa CTDE GRU) | 240,000 | 49/160 **30.6%** (24.0–38.1%) | 15.15 | +12/−62 (-50, p=0.0000) | +20/−49 (-29, p=0.0006) |
| Eureka-Prior One-Way (Same Prior + LLM Reward, No Archive/Planner) | 240,000 | 78/160 **48.8%** (41.1–56.4%) | 16.81 | +24/−45 (-21, p=0.0154) | — |
| BiCoSkill Round 0 `(P0, K0)` | 100,800 | 66/160 **41.2%** (33.9–49.0%) | 16.35 | +15/−48 (-33, p=0.0000) | +26/−38 (-12, p=0.1686) |
| BiCoSkill Round 1 `(P1_grounded, K1)` | 189,600 | 55/160 **34.4%** (27.5–42.0%) | 15.94 | +12/−56 (-44, p=0.0000) | +21/−44 (-23, p=0.0059) |
| **BiCoSkill Round 2 `(P2_grounded, K2)`** | 240,000 | 56/160 **35.0%** (28.0–42.7%) | 15.92 | +13/−56 (-43, p=0.0000) | +22/−44 (-22, p=0.0092) |

> **Paired vs Scratch MAPPO (`49/160 = 30.6%`)**: BiCoSkill Round 2 vs Scratch MAPPO = `+32/−25 (+7, p=0.4270)`.
> **Published Reference Context (DMAWM, ICML 2026 Table 1, `10gen_protoss` 5v5, 400K real env steps)**: MAPPO `16.9%`, QMIX `19.0%`, DMAWM `77.0±5.8%`; COMPASS EPO `57±8%`. Direct cross-paper claims require running official QMIX/R3DM/DMAWM codebases in this exact harness.

## 2. Bidirectional Causality: 2×2 Cross-Evaluation on Unseen `test_in_dist`

| Planner \ Skill Library | `K0` (Round-0 Base Skill) | `K2` (Co-Evolved 4-Skill Library) | Skill-Library Effect (`K2 - K0`) |
|---|---|---|---|
| **`P0` (No Conditional Routing)** | 66/160 (41.2%) | 59/160 (36.9%) | +19/−26 (-7, p=0.3713) |
| **`P2_grounded` (Card-Grounded Planner)** | 62/160 (38.8%) | 56/160 (**35.0%**) | +26/−32 (-6, p=0.5118) |
| **Planner Effect (`P2_grounded - P0`)** | +26/−30 (-4, p=0.6889) | +24/−27 (-3, p=0.7798) | Total `(P2g,K2)-(P0,K0)`: +22/−32 (-10, p=0.2203) |

## 3. Upward Feedback Ablation (`Lower -> Upper`): Equal-Token `Grounded` vs `Stale` on Same `K2`

- **Round 2 Card Budget Parity**: Grounded = `3970` chars vs Stale = `3811` chars (ratio = `0.96`, ZERO K1/K2 empirical leakage in Stale card).

| Evaluation Panel | `P2_stale` on `K2` (No Empirical Feedback) | `P2_grounded` on `K2` (With Capability Card) | Paired `Grounded - Stale` |
|---|---:|---:|---|
| `dev_panel` (100 eps, selection) | 40/100 (40.0%) | 28/100 (**28.0%**) | +11/−23 (-12, p=0.0576) |
| `test_in_dist` (160 unseen eps) | 62/160 (38.8%) | 56/160 (**35.0%**) | +25/−31 (-6, p=0.5044) |
| `test_ood_spawn` (100 surrounded eps) | 43/100 (43.0%) | 49/100 (**49.0%**) | +26/−20 (+6, p=0.4614) |
| `test_ood_roster` (100 `>=2` Colossus eps) | 39/100 (39.0%) | 32/100 (**32.0%**) | +13/−20 (-7, p=0.2962) |

## 4. Distribution-Shift & Structural Generalization (`test_ood_spawn` & `test_ood_roster`)

| Method | `test_ood_spawn` (`surrounded`, 100 eps) | vs `Eureka-Prior` | `test_ood_roster` (`>=2 Colossus`, 100 eps) | vs `LLM-Only` (`ood_roster`) |
|---|---:|---|---:|---|
| LLM-Only | 70/100 (70.0%) | +31/−11 (+20, p=0.0029) | 46/100 (46.0%) | — |
| Scratch MAPPO | 35/100 (35.0%) | +18/−33 (-15, p=0.0489) | 33/100 (33.0%) | +13/−26 (-13, p=0.0533) |
| Eureka-Prior One-Way | 50/100 (50.0%) | — | 37/100 (37.0%) | +15/−24 (-9, p=0.1996) |
| BiCoSkill `P2_stale` on `K2` | 43/100 (43.0%) | +20/−27 (-7, p=0.3817) | 39/100 (39.0%) | +21/−28 (-7, p=0.3916) |
| **BiCoSkill `P2_grounded` on `K2`** | 49/100 (49.0%) | +25/−26 (-1, p=1.0000) | 32/100 (32.0%) | +13/−27 (-14, p=0.0385) |

## 5. Multi-Round Downward Exploration Shift (`Upper -> Lower`) & QD Archive Progression

| Round | Archive Size | Occupied Cells (5×5) | QD-Score | Qualified Cov (`>=45%` / `>=60%`) | Best Single Skill (dev) | Oracle Union (dev) | Planner `(P_t, K_t)` (dev) | Mean Pairwise BD L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| round0 | 1 | 1/25 | 0.330 | 0% / 0% | 33.0% | 33/100 (33.0%) | 33/100 (33.0%) | 0.0000 |
| round1 | 3 | 1/25 | 0.340 | 0% / 0% | 34.0% | 58/100 (58.0%) | 30/100 (30.0%) | 0.0271 |
| round2 | 4 | 1/25 | 0.350 | 0% / 0% | 35.0% | 62/100 (62.0%) | 28/100 (28.0%) | 0.0235 |

### Diagnosed Residual Shift & Emitted Contracts

- **`round1_contracts`** (residual before round: `{'spread': '37/51', 'compact': '30/49', 'with_rare': '34/47', 'no_rare': '33/53'}`):
  - `C_spread_cohesion` | curriculum=`spread_curriculum` | target=`spread` | free_slot=`False` | parent=`S0_base` | evidence: `spread losses=37/51`
  - `C_free_r1` | curriculum=`in_dist` | target=`all` | free_slot=`True` | parent=`S0_base` | evidence: `Mandatory unconstrained discovery slot.`
- **`round2_contracts`** (residual before round: `{'spread': '42/51', 'compact': '28/49', 'with_rare': '33/47', 'no_rare': '37/53'}`):
  - `C_rare_splash_control` | curriculum=`rare_heavy_curriculum` | target=`with_rare` | free_slot=`False` | parent=`S1_r1_contract` | evidence: `with_rare losses=33/47`

## 6. Individual Co-Evolved Skills (`dev_panel` 100 eps)

| Skill | Round | Curriculum | Dev WR | `compact_no_rare` | `compact_with_rare` | `spread_no_rare` | `spread_with_rare` | BD `(spread, focus, move)` |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `S0_base` | 0 | `in_dist` | 33/100 (33.0%) | 13/27 (48%) | 11/22 (50%) | 4/26 (15%) | 5/25 (20%) | (0.34, 0.80, 0.31) |
| `S1_r1_contract` | 1 | `spread_curriculum` | 34/100 (34.0%) | 12/27 (44%) | 11/22 (50%) | 6/26 (23%) | 5/25 (20%) | (0.38, 0.79, 0.32) |
| `S2_r1_free` | 1 | `in_dist` | 32/100 (32.0%) | 11/27 (41%) | 12/22 (55%) | 4/26 (15%) | 5/25 (20%) | (0.35, 0.79, 0.31) |
| `S3_r2_shift` | 2 | `rare_heavy_curriculum` | 35/100 (35.0%) | 13/27 (48%) | 11/22 (50%) | 3/26 (12%) | 8/25 (32%) | (0.37, 0.79, 0.32) |

## 7. Synthesized Round-2 Grounded Planner (`P2_grounded`, JSON-Pointer Verified)

```json
{
  "planner_id": "P2_grounded",
  "coevolution_mechanism": "system_context_and_schedule_update_frozen_llm",
  "mode": "grounded_empirical",
  "card_sha256": "e7118b469a313053",
  "default_skill": "S3_r2_shift",
  "switch_cooldown": 8,
  "regime_rules": [
    {
      "when": {
        "rare_bucket": "rare2p"
      },
      "skill": "S0_base",
      "evidence_pointers": [
        "#/skills/S0_base/by_rare/rare2p",
        "#/skills/S3_r2_shift/by_rare/rare2p"
      ],
      "reason": "S0_base achieved 5/8 on rare2p vs S3_r2_shift."
    },
    {
      "when": {
        "regime_4": "compact_with_rare"
      },
      "skill": "S2_r1_free",
      "evidence_pointers": [
        "#/skills/S2_r1_free/by_regime/compact_with_rare",
        "#/skills/S3_r2_shift/by_regime/compact_with_rare"
      ],
      "reason": "Empirically S2_r1_free wins 12/22 (54.5%) vs default S3_r2_shift 11/22 (50.0%) on compact_with_rare."
    },
    {
      "when": {
        "regime_4": "spread_no_rare"
      },
      "skill": "S1_r1_contract",
      "evidence_pointers": [
        "#/skills/S1_r1_contract/by_regime/spread_no_rare",
        "#/skills/S3_r2_shift/by_regime/spread_no_rare"
      ],
      "reason": "Empirically S1_r1_contract wins 6/26 (23.1%) vs default S3_r2_shift 3/26 (11.5%) on spread_no_rare."
    }
  ],
  "phase_rules": [],
  "rationale": "Grounded planner synthesized strictly from Compact Capability Card (round 2); default=S3_r2_shift, 3 regime rules, 0 phase handover rules.",
  "verification": {
    "ok": true,
    "errors": [],
    "n_rules": 3,
    "verified_pointers": 6
  }
}
```
