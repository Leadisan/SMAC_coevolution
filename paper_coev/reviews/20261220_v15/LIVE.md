# BiCoSkill V15-G 实时记录

更新于 2026-12-21 03:31:28 CST。当前阶段为已完成，全部训练和盲测任务均已退出。最近一次调度心跳为 2026-12-21T03:28:56+08:00。

主比较为逐轮双向与预定课程在同一批 300 个未参与规划的神族 5v5 开局上的胜率差。每个种子内逐局配对，三个训练种子等权。纯规划只用 18 万步，其他各组 60 万步均含 2 万步示范。

[协议](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/protocol.json) · [训练设计哈希](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/design.json) · [调度日志](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/logs/supervise.log) · [审查方法](/home/ubuntu/yunpan/RSI-STAR/paper_coev/reviews/20261220_v15/METHOD.md)

[完整盲测结果](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/REPORT.md)

## 共享基座

|训练种子|已记录训练步|探索集|确认集|开发评估步|
|---|---:|---:|---:|---:|
|[8100](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15/logs/build_k0_s8100.log)|180,000 / 180,000|44/120 (36.7%)|44/120 (36.7%)|14,828|
|[8200](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15/logs/build_k0_s8200.log)|180,000 / 180,000|40/120 (33.3%)|47/120 (39.2%)|15,368|
|[8300](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15/logs/build_k0_s8300.log)|180,000 / 180,000|57/120 (47.5%)|46/120 (38.3%)|14,454|

## 六组进度

步数包括共享示范或共享基座。各轮确认集参与选版，以下胜场只描述开发进展。盲测单独封存。

|方法|8100|8200|8300|
|---|---|---|---|
|逐轮双向|[44/120 (36.7%) · 600,000 步](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/logs/arm_bicoskill_s8100.log)|[66/120 (55.0%) · 600,000 步](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/logs/arm_bicoskill_s8200.log)|[50/120 (41.7%) · 600,000 步](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/logs/arm_bicoskill_s8300.log)|
|预定课程|[59/120 (49.2%) · 600,000 步](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/logs/arm_decoupled_s8100.log)|[72/120 (60.0%) · 600,000 步](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/logs/arm_decoupled_s8200.log)|[53/120 (44.2%) · 600,000 步](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/logs/arm_decoupled_s8300.log)|
|短视筛选|[59/120 (49.2%) · 600,000 步](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/logs/arm_myopic_s8100.log)|[67/120 (55.8%) · 600,000 步](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/logs/arm_myopic_s8200.log)|[62/120 (51.7%) · 600,000 步](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/logs/arm_myopic_s8300.log)|
|仅规划|[44/120 (36.7%) · 180,000 步](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/logs/arm_planonly_s8100.log)|[50/120 (41.7%) · 180,000 步](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/logs/arm_planonly_s8200.log)|[48/120 (40.0%) · 180,000 步](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/logs/arm_planonly_s8300.log)|
|固定课程|[50/120 (41.7%) · 600,000 步](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/logs/arm_explonly_s8100.log)|[50/120 (41.7%) · 600,000 步](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/logs/arm_explonly_s8200.log)|[50/120 (41.7%) · 600,000 步](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/logs/arm_explonly_s8300.log)|
|单策略 PPO|[完成 · 600,000 步](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/logs/arm_geneq_s8100.log)|[完成 · 600,000 步](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/logs/arm_geneq_s8200.log)|[完成 · 600,000 步](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/logs/arm_geneq_s8300.log)|

## 第一轮的独立配对诊断

每行使用同一组 120 个开发开局。中列只改变部署，由原权重执行新角色。右列固定战术、目标和队友，用经过 5.6 万步专精训练的新技能头替换原技能头。两列都不用于选版。

|种子|基座部署 → 新部署下的原技能|原技能 → 新技能|
|---|---|---|
|8100|44 → 46，救回 3，损失 1，触发 36 局|46 → 47，救回 3，损失 2，触发 36 局|
|8200|40 → 45，救回 9，损失 4，触发 36 局|45 → 49，救回 10，损失 6，触发 36 局|
|8300|57 → 57，救回 1，损失 1，触发 36 局|57 → 61，救回 6，损失 2，触发 36 局|

## 上层需求与实际部署

上层按 gpt-6.3-astra、high 发起请求。原始输入、回答和调用元数据分别存档。预检估计只说明规则条件可能满足。

### 种子 8100 第 1 轮 · `sk_spread_centroid_muster_v15`

[输入](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8100/calls/demand_s8100_shared_first/attempt_00/prompt.txt) · [原始回答](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8100/calls/demand_s8100_shared_first/accepted.json) · [可执行任务](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8100/decisions/demand_s8100_shared_first.json)

技能类型为 `regroup_and_form`，训练对象为 `remaining_allies`，搭档为 `none`。

Cohesive contact occurs in 46.67% of all episodes and 39.47% of failures, but in zero of 60 dispersed openings, including all 42 dispersed losses. The 53.33% cohesion gap is the earliest bottleneck. A bounded pre-contact regroup toward the team centroid should reduce staggered engagement and preserve units for subsequent volleys. The unrestricted pre-contact trigger targets broad coverage, although its activation rate remains unverified.

F0_to_F1_cohesion

专精训练中有 11,800 个可训练智能体步，记录 69 次策略更新，冻结参数最大漂移为 0.0。

实际选择 keep_current，新技能状态为 INCUBATED，确认集 51/120 (42.5%)。[评估记录](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8100/arm_bicoskill/r1_sk_spread_centroid_muster_v15/round_complete.json)

### 种子 8100 第 2 轮 · `sk_spread_melee_anchor_link_v15`

[输入](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8100/calls/demand_s8100_bicoskill_r2/attempt_00/prompt.txt) · [原始回答](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8100/calls/demand_s8100_bicoskill_r2/accepted.json) · [可执行任务](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8100/decisions/demand_s8100_bicoskill_r2.json)

技能类型为 `regroup_and_form`，训练对象为 `all_melee`，搭档为 `sk_spread_centroid_muster_v15`。

Both spread cells have zero cohesive contact despite frequent synchronized volleys. The incubated centroid muster reduced spread by only 0.427 and left F1 unchanged. Directing melee units toward the ranged anchor while remaining allies muster toward the centroid should reduce premature frontline separation. Broad pre-contact eligibility favors co-activation with the incubated skill, which previously triggered in 36 of 60 target episodes. Joint activation remains unverified.

F0_to_F1_cohesion

专精训练中有 5,086 个可训练智能体步，记录 69 次策略更新，冻结参数最大漂移为 0.0。

实际选择 llm_cand_2，新技能状态为 ACTIVE，确认集 44/120 (36.7%)。[评估记录](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8100/arm_bicoskill/r2_sk_spread_melee_anchor_link_v15/round_complete.json)

### 种子 8100 第 3 轮 · `sk_spread_melee_centroid_v15`

[输入](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8100/calls/demand_s8100_bicoskill_r3/attempt_00/prompt.txt) · [原始回答](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8100/calls/demand_s8100_bicoskill_r3/accepted.json) · [可执行任务](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8100/decisions/demand_s8100_bicoskill_r3.json)

技能类型为 `regroup_and_form`，训练对象为 `all_melee`，搭档为 `sk_spread_centroid_muster_v15`。

The 51.67% cohesion gap is the earliest and largest bottleneck. Overall F1 is 48.33% and failed-episode F1 is 42.65%, with zero cohesive contacts across all 60 dispersed openings. The existing regroup pair produces limited spread reduction and no measured F1 improvement. Directing melee and remaining allies toward a common centroid should accelerate convergence before contact. Previous melee regroup activation covered 32 of 60 target episodes, supporting the expected coverage of this broader trigger. Actual co-activation remains unverified.

F0_to_F1_cohesion

专精训练中有 5,096 个可训练智能体步，记录 67 次策略更新，冻结参数最大漂移为 0.0。

实际选择 llm_cand_2，新技能状态为 ACTIVE，确认集 44/120 (36.7%)。[评估记录](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8100/arm_bicoskill/r3_sk_spread_melee_centroid_v15/round_complete.json)

### 种子 8200 第 1 轮 · `sk_spread_centroid_muster_v15`

[输入](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8200/calls/demand_s8200_shared_first/attempt_00/prompt.txt) · [原始回答](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8200/calls/demand_s8200_shared_first/accepted.json) · [可执行任务](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8200/decisions/demand_s8200_shared_first.json)

技能类型为 `regroup_and_form`，训练对象为 `remaining_allies`，搭档为 `none`。

Cohesive contact occurs in 47.5% of all episodes and 38.75% of failures, but in zero of 60 dispersed openings. The 52.5% cohesion gap is the earliest bottleneck. Regrouping all allies toward their centroid before contact should reduce staggered engagements and preserve combat strength. The unrestricted pre-contact trigger is designed for broad coverage, although its activation rate remains unverified.

F0_to_F1_cohesion

专精训练中有 14,863 个可训练智能体步，记录 69 次策略更新，冻结参数最大漂移为 0.0。

实际选择 llm_cand_0，新技能状态为 ACTIVE，确认集 66/120 (55.0%)。[评估记录](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8200/arm_bicoskill/r1_sk_spread_centroid_muster_v15/round_complete.json)

### 种子 8200 第 2 轮 · `sk_spread_melee_ranged_rally_v15`

[输入](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8200/calls/demand_s8200_bicoskill_r2/attempt_00/prompt.txt) · [原始回答](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8200/calls/demand_s8200_bicoskill_r2/accepted.json) · [可执行任务](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8200/decisions/demand_s8200_bicoskill_r2.json)

技能类型为 `regroup_and_form`，训练对象为 `all_melee`，搭档为 `sk_spread_centroid_muster_v15`。

F0 to F1 is the largest transition gap at 41.67 percentage points. Only 12 of 60 dispersed openings and 5 of 32 dispersed losses achieved cohesive contact. Directing melee units toward the ranged anchor while the existing muster gathers remaining allies toward the centroid should reduce premature frontline exposure. The existing muster activated in 60% of target episodes. Lowering the spread threshold to 4.0 should broaden coverage, although joint activation remains unverified.

F0_to_F1_cohesion

专精训练中有 6,714 个可训练智能体步，记录 69 次策略更新，冻结参数最大漂移为 0.0。

实际选择 keep_current，新技能状态为 INCUBATED，确认集 66/120 (55.0%)。[评估记录](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8200/arm_bicoskill/r2_sk_spread_melee_ranged_rally_v15/round_complete.json)

### 种子 8200 第 3 轮 · `sk_spread_rally_handover_peel_v15`

[输入](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8200/calls/demand_s8200_bicoskill_r3/attempt_00/prompt.txt) · [原始回答](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8200/calls/demand_s8200_bicoskill_r3/accepted.json) · [可执行任务](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8200/decisions/demand_s8200_bicoskill_r3.json)

技能类型为 `peel_and_cover_retreat`，训练对象为 `pressured_unit`，搭档为 `sk_spread_melee_ranged_rally_v15`。

The incubated rally reduces spread by 3.60 but loses 0.985 allied vitality over the next eight steps. Despite 92.73% of failed episodes reaching F2, only 76.36% reach F3, and the overall F3-to-F4 gap is 40%. Pairing a short retreat with immediate cover should preserve combat strength after rally handover and improve subsequent win conversion. Broad pressure detection and simultaneous assignments favor co-activation, though activation rates require evaluation.

F2_to_F3_mid_survival_trade

专精训练中有 8,619 个可训练智能体步，记录 69 次策略更新，冻结参数最大漂移为 0.0。

实际选择 llm_cand_0，新技能状态为 ACTIVE，确认集 66/120 (55.0%)。[评估记录](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8200/arm_bicoskill/r3_sk_spread_rally_handover_peel_v15/round_complete.json)

### 种子 8300 第 1 轮 · `sk_spread_centroid_muster`

[输入](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8300/calls/demand_s8300_shared_first/attempt_00/prompt.txt) · [原始回答](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8300/calls/demand_s8300_shared_first/accepted.json) · [可执行任务](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8300/decisions/demand_s8300_shared_first.json)

技能类型为 `regroup_and_form`，训练对象为 `remaining_allies`，搭档为 `none`。

Cohesive contact is absent in all 60 dispersed openings, including 42 losses. The 52.5% overall cohesion gap is the earliest and largest transition gap. Regrouping all allies toward their shared centroid before contact should reduce isolated engagements and improve subsequent coordinated volleys. The unrestricted pre-contact trigger is designed for broad coverage, which remains unverified.

F0_to_F1_cohesion

专精训练中有 11,140 个可训练智能体步，记录 69 次策略更新，冻结参数最大漂移为 0.0。

实际选择 llm_cand_0，新技能状态为 ACTIVE，确认集 50/120 (41.7%)。[评估记录](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8300/arm_bicoskill/r1_sk_spread_centroid_muster/round_complete.json)

### 种子 8300 第 2 轮 · `sk_spread_ranged_anchor_regroup`

[输入](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8300/calls/demand_s8300_bicoskill_r2/attempt_00/prompt.txt) · [原始回答](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8300/calls/demand_s8300_bicoskill_r2/accepted.json) · [可执行任务](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8300/decisions/demand_s8300_bicoskill_r2.json)

技能类型为 `regroup_and_form`，训练对象为 `all_melee`，搭档为 `sk_spread_centroid_muster`。

The dominant F0-to-F1 gap is 52.5%, with zero cohesive contacts across both spread cells. Centroid muster gained four net wins but produced no F1 improvement. Directing melee units toward the ranged core while ranged allies converge on the team centroid should reduce formation separation before contact. The broader spread threshold builds on the existing muster’s 60% target-cell activation rate. Joint activation remains to be validated.

F0_to_F1_cohesion

专精训练中有 5,135 个可训练智能体步，记录 69 次策略更新，冻结参数最大漂移为 0.0。

实际选择 keep_current，新技能状态为 REJECTED，确认集 50/120 (41.7%)。[评估记录](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8300/arm_bicoskill/r2_sk_spread_ranged_anchor_regroup/round_complete.json)

### 种子 8300 第 3 轮 · `sk_spread_isolated_ally_rendezous`

[输入](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8300/calls/demand_s8300_bicoskill_r3/attempt_00/prompt.txt) · [原始回答](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8300/calls/demand_s8300_bicoskill_r3/accepted.json) · [可执行任务](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8300/decisions/demand_s8300_bicoskill_r3.json)

技能类型为 `isolated_ally_rescue`，训练对象为 `isolated_ally`，搭档为 `sk_spread_centroid_muster`。

F1 is zero in both spread cells, while the overall cohesion gap is 52.5 percentage points. The previous ranged-anchor regroup produced no additional wins. Directing the isolated ally toward the team centroid while its nearest teammate moves to meet it may establish mutual support before contact. Both assignments share the same trigger, although the isolation trigger frequency remains unverified.

F0_to_F1_cohesion

专精训练中有 2,086 个可训练智能体步，记录 66 次策略更新，冻结参数最大漂移为 0.0。

实际选择 keep_current，新技能状态为 REJECTED，确认集 50/120 (41.7%)。[评估记录](/home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/bicoskill_v15_gpt/seed_8300/arm_bicoskill/r3_sk_spread_isolated_ally_rendezous/round_complete.json)

