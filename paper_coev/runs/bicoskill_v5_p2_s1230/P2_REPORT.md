# BiCoSkill V5 P2：多角色并发技能（撤离+掩护）与下行合同机制验证报告

- **原生环境步账本**：`{'demo': 0, 'skill_train': 131072, 'pre_option': 379275, 'combat': 0, 'dev_eval': 62284, 'test_eval': 0}`

## 1. 下行合同机制（同父权重分叉，等 32,768 步续训，冻结严格验收器）
| 分支 | Tier-1 严格完成率 | 掩护开火率 | 敌方可见掉血 | PEEL 存活率 | 同固定计划整局胜率 (120局) |
|---|---:|---:|---:|---:|---:|
| Parent R1 (D0, 32K) | 32.8% | 0.77 | 1.45 | 68.8% | — |
| Fork `fixed_D0` (+32K) | **60.9%** | 0.87 | 1.33 | 85.9% | 70/120 (58.3%) |
| Fork `llm_revised_D1` (+32K) | **65.6%** | 0.85 | 1.21 | 92.2% | 80/120 (66.7%) |
| Fork `random_D_rand` (+32K) | **50.0%** | 0.85 | 1.52 | 89.1% | 74/120 (61.7%) |

## 2. 跨角色并发协同 2×2 交互项 $J(A,B \mid x)$（真实底座策略对照，非空动作）
- `W(0,0) none`: **89/120 (74.2%)**
- `W(A,0) peel_only`: **92/120 (76.7%)**
- `W(0,B) cover_only`: **78/120 (65.0%)**
- `W(A,B) both`: **73/120 (60.8%)**
- **跨角色协同交互项 $J(A,B)$**: **`-0.0667` (`-6.67pp`)**

## 3. 真实 LLM (`gemini-4-neon-high`) 读卡后的上层部署决策
```json
{
  "enable_peel_and_cover": false,
  "max_triggers": 0,
  "rationale": "Deploying the full peel_and_cover skill (both) significantly degrades team win rate from 0.7417 (89/120) to 0.6083 (73/120; net -16, p=0.0015) with negative cross-role interaction J=-0.0667. Deploying cover_only also significantly hurts win rate (0.6500, 78/120; net -11, p=0.0192), consistent with the high Tier-1 extra_casualty_rate (0.2344, driven by 10 cover_casualty failures out of 64) and modest 0.6562 skill_success_rate. While peel_only has a slightly higher point estimate (0.7667, 92/120 vs 0.7417; 11 saved vs 8 lost, net +3), the difference is not statistically significant (p=0.6476) and indistinguishable from sampling noise. Because no deployment mode reliably improves team win rate over the base controller, disable the skill (role_mode='none', enable_peel_and_cover=false).",
  "role_mode": "none",
  "trigger_dist_thresh": 0.4,
  "trigger_hp_thresh": 0.4
}
```