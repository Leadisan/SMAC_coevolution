# G-11：独立全局状态 Critic、原生进展奖励与双族交战采集

本轮只交付代码、CPU 单测与假环境贯通。**新 SC2 对局＝0，GPU 训练＝0，LLM API＝0。** 旧 125 项和新增测试一起由 `test_g11.py` 验收，不重写 G-7/G-8/G-9 回执。当前代码通过与否见 `DELIVERY_G11.json`，不能从接口验收推断胜率改善。

论文 pipeline、问题与创新对应、基线原论文/官方代码及实验路线见 [RESEARCH_PIPELINE_G11.md](RESEARCH_PIPELINE_G11.md)。它与本文件的工程接棒职责不同。

## 1. 改动与数据边界

| 模块 | 改动 |
| --- | --- |
| `model.py`, `ctde.py` | 新增独立 `CTDECritic`、循环价值拟合/热身/恢复；不改变原 ActorCritic 参数名及 NumPy 权重格式。 |
| `training_signals.py`, `rollout.py`, `option_rollout.py` | 训练期决策前保存全局状态、动作后保存原生奖励；评估不读取 `get_state`。 |
| `data.py`, `option_data.py` | 校验可选训练张量及元数据；公开 Actor 批处理明确剥离所有 `ctde_*` 和 `global_state`。 |
| `ppo_train.py`, `native_reward.py` | 严格公开策略 replay 后，用独立全局 Critic 重算 GAE；可选原生进展奖励缩放/截断/退火；联合或逐单位 PPO。 |
| `schedules/p0_all_live_bane45.json`, `rewards/bane_problem_v2.py` | 更早、全队、有界的爆虫响应候选与较强问题奖励示例。均未证明有效。 |

训练分片新增可选 `ctde_state[T,D]` 和 `native_rewards[T]`，均为有限 `float32`；metadata 写入 `has_ctde_state/ctde_state_dim/has_native_rewards/native_reward_sum`。前者对应做动作之前的全局状态，后者对应该动作后的环境返回值。`rewards[T]` 仍为原终局 win=1/否则0；训练端的 `environment_rewards` 保留其副本。

原生训练采集默认记录这些信号；若 CPU 假环境没有 `get_state`，默认允许不记录全局状态。实际 CTDE 采集推荐加 `--require-ctde-state`，缺失即报错。旧分片可继续 `--critic-mode obs --native-reward-coef 0`；**没有记录全局状态的历史轨迹不能补零后冒充 CTDE 数据，必须重采。** CTDE 当前只接受完整终局轨迹，拒绝未记录特权后继状态的截断 bootstrap。

特权状态不传入 Actor、NumPy 推理或公开奖励沙箱；评估分片不保存这两种训练信号。现有 Actor 仍使用团队共享的公开观测，不能据此宣称它已经变成标准单兵独立观测执行；与外部基线比较时应统一共享信息协议。

## 2. CTDE 优化顺序与兼容性

新增参数：`--critic-mode {obs,ctde_state}`（默认 obs）、`--ctde-lr 3e-4`、`--ctde-hidden 128`、`--ctde-warmup-epochs 3`、可选 `--value-clip 0.2`。

1. 按旧公开模型严格重算 Actor 行为概率和旧公开价值；不放宽 replay 容差，不用 CTDE 值替代验证中的 `old_values`。
2. 一次性冻结本代训练奖励；新 Critic 首代使用不依赖随机价值的折扣 Monte Carlo 回报热身，报告热身前后 MSE/EV。输出层零初始化；恢复已有 Critic 时不重复首代热身。
3. 用冻结的本代 Critic 前向得到 `ctde_old_values`，据此逐拍重算 GAE。Option 交回规则时不截断回报；组基线和优势归一化保持在 GAE 之后。
4. Actor 按原 joint/per_agent 损失更新，独立 Critic 用独立 Adam 拟合回报。零受控窗口不更新 Actor，Critic 仍可拟合整局。

`ctde_critic_state/ctde_critic_optimizer/ctde_critic_config` 作为 `.pt` 的独立附加字段保存和恢复。`.npz` 仍只有原公开模型，导出后核对公开权重身份，完全不需要全局状态。CTDE 模式下旧公开 Critic 不训练，仅保留兼容部署格式；不要把它的输出当成已经校准的 CTDE 价值。

独立 Critic 的更新由 `--ctde-lr` 控制；`--value-coef` 保持旧公开价值损失的含义，**不会关闭独立 CTDE 更新**。恢复后采用保存的 Critic 架构和 Adam 状态，并将学习率更新为本次 `--ctde-lr`。常量目标上的 EV 未定义，报告 `null` 而非伪造高拟合度。

原有 obs 模式与新奖励系数为零时保留原优化计算。`per_agent` 支持两族的 `full_team/combat_after_muster` 及虫族 `option_window`；只对实际受控存活单位重算/裁剪概率。K>0 replay 最大容差仍为 `1e-6`；K=0 延续既有 `2e-5` 浮点容差，未因 CTDE 放宽。

## 3. 原生奖励：不猜末拍奖金

训练奖励为原终局胜负，加可选原生项与其他明确开启的辅助项。新增：

```text
--native-reward-coef 0.0
--native-reward-scale 20.0
--native-reward-clip 0.5
--native-step-only              # 默认开启；可显式 --no-native-step-only
--native-active-only            # 默认关闭；关闭时沿完整 GAE 轨迹计信号
--native-reward-end-coef 0.0 --native-anneal-generations 12 --generation 0
```

局部公式是 `alpha_g * clip(native_reward / scale, -clip, clip)`；`native-active-only` 开启时只在至少一名单位受控的拍加入。原生原值、终局胜负副本和 metadata outcome 不修改；评估只看真实胜负。

源码核对：SMACv2 返回值是 `raw_reward / (max_reward / reward_scale_rate)`，默认 `reward_win=200, reward_scale_rate=20`。**胜利项实际为 `200*20/max_reward`，不是固定 10；`max_reward` 随阵容总血盾等变化。** 此实现不估计奖金，也不根据末拍“大跳变”猜测：默认直接剔除整个末拍原生奖励，包括那一拍的伤害/击杀进展。只有显式终局 win=1 留在评估目标。若主动关闭 step-only，将包含原生胜利项，属于不同奖励实验，需单独标注。

除以20是对已经缩放的原生信号再做归一化选择，不保证每步或整局严格落在[0,1]，逐步截断另行控制异常值。每代报告 `native_reward_mean_per_ep`（带符号）、`native_reward_abs_sum`、`native_reward_abs_mean_per_ep`、实际系数、未塑形胜率和 CTDE EV。

退火按 `alpha_g = alpha_start + min(g/G,1)*(alpha_end-alpha_start)`。`--generation` 为**从0开始、由执行器逐代递增的显式索引**，不会猜测检查点文件名；同一代所有 PPO epoch 用同一冻结系数。设 g≥G 后系数为0。恢复命令必须沿用约定代数，否则会重新使用早期系数。

## 4. 虫族交战接管与全队 Option

旧虫族默认仍为 `full_team`，旧神族默认仍为 `combat_after_muster`。现在 `rollout/evaluate --mode` 可明确指定两族部署。

虫族 `combat_after_muster` 固定专家：

```text
z_v1:base=clean,fm=on,fm_len=48,fm_moves=1,fm_thr=10.0
```

从其 `CleanZergBase.assembled` 读取真实公开集结阶段，避免 FM 重命名标签误判。集结拍执行完整专家含 FM 命令，同时推进公开 Actor/Critic GRU；首次离开集结后全部存活单位持续由网络接管到终局。新模式的历史动作通道都记录实际执行动作，不输入未执行专家建议；旧 full_team 历史语义不变。

`--mode expert_combat_collect` 始终执行完整专家，记录全轨迹，在交战拍以 `window_mask=alive` 标出 BC 监督范围；`control_mask=False`，采样类型标为 expert，不能用作 on-policy PPO。现有 `bc_filtered --control-mask-only` 可直接读取，因此无需修改 BC 源码。仍要求一个匹配种族的 `.npz` 供公开特征/循环状态预热，不让网络覆盖专家命令。

新的 `p0_all_live_bane45.json` 为 conditional/all_live，进入距离4.5、退出距离6、最长12拍，窗口内 FM 关闭。它改变了作用域和时机，**不是原 legacy P0 的零差异等价替代**；K0/K1 对比必须使用同一规范化调度，并保留 FM 开/关分解。

`bane_problem_v2` 在公开代理上轻罚多人同时重伤 -0.08、每只刺蛇出枪 +0.015、按可见爆虫掉血比例最多 +0.04。示例事件测试绝对和0.135，单局跨全部窗口严格 L1 封顶0.25，无事件则0；**这不是保证真实每局都有0.05奖励，更不能强行给没有机会的局补奖励。** 不读隐藏状态、不规定方向；多人掉血/冷却重置仍是代理。

## 5. 接棒 CLI（本轮均未执行原生采集或 GPU 训练）

工作目录：`/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/`。下面采集先加 `--dry-run`；只有后续执行器实际采集出分片后，才能干跑/执行 PPO。输出目录与检查点拒绝覆盖；每代使用新路径。所有缓存/临时目录留数据盘。

```bash
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/home/ubuntu/yunpan/RSI-STAR/.tmp_rlv4
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
G11_NATIVE=/home/ubuntu/yunpan/RSI-STAR/SMAC_skills/sc2_skill_adapter/.venv/bin/python
G11_LEARNER=/home/ubuntu/yunpan/miniconda3/envs/competition/bin/python

# CPU总验收；不执行旧验收主入口，不覆盖旧回执。
"$G11_LEARNER" -m rl_v4.test_g11

# A. 神族：冻结原公开BC起点，G集结后接管。
"$G11_NATIVE" -m rl_v4.rollout --race protoss --mode combat_after_muster \
  --weights rl_v3/runs/bc_s3_dagger1/model_best.npz \
  --manifest trials/manifests/ppo_train_nat.json --start 0 --count 16 \
  --group-size 2 --sample-seed 101 --purpose training --require-ctde-state \
  --output rl_v4/runs/g11/protoss_s101/g00_rollout --dry-run

# 真实分片存在后才执行；CPU是接口示例，GPU长训由执行器另行授权安排。
"$G11_LEARNER" -m rl_v4.ppo_train --race protoss \
  --checkpoint rl_v3/runs/bc_s3_dagger1/model_best.pt \
  --shards rl_v4/runs/g11/protoss_s101/g00_rollout \
  --critic-mode ctde_state --ctde-warmup-epochs 3 --ctde-lr 3e-4 \
  --ratio-mode per_agent --native-reward-coef 0.5 --native-reward-end-coef 0 \
  --native-anneal-generations 12 --generation 0 --native-step-only \
  --seed 101 --epochs 2 --batch-size 4 --device cpu \
  --output rl_v4/runs/g11/protoss_s101/g01/model.pt --dry-run

# B. 虫族：完整含FM交战专家示范，先补交战BC热启动。
"$G11_NATIVE" -m rl_v4.rollout --race zerg --mode expert_combat_collect \
  --weights ../tz90_20261129/zerg_rl/runs/bc_s3_h128/model_best.npz \
  --manifest ../tz90_20261129/manifests/z_train_8k.json --count 16 \
  --purpose training --output rl_v4/runs/g11/zerg_demo --dry-run
"$G11_LEARNER" -m rl_v4.bc_filtered --race zerg \
  --init-checkpoint ../tz90_20261129/zerg_rl/runs/bc_s3_h128/model_best.pt \
  --shards rl_v4/runs/g11/zerg_demo --control-mask-only --epochs 3 \
  --output rl_v4/runs/g11/zerg_bc/model.pt --dry-run

# 先检查独立开发部署是否足够接近专家；不能用离线准确率代替。
"$G11_NATIVE" -m rl_v4.rollout --race zerg --mode combat_after_muster \
  --weights rl_v4/runs/g11/zerg_bc/model_best.npz \
  --manifest ../tz90_20261129/manifests/z_ppo_train_12k.json --count 16 \
  --group-size 2 --sample-seed 101 --purpose training --require-ctde-state \
  --output rl_v4/runs/g11/zerg_s101/g00_rollout --dry-run
"$G11_LEARNER" -m rl_v4.ppo_train --race zerg \
  --checkpoint rl_v4/runs/g11/zerg_bc/model_best.pt \
  --shards rl_v4/runs/g11/zerg_s101/g00_rollout \
  --critic-mode ctde_state --ctde-warmup-epochs 3 --ctde-lr 3e-4 \
  --ratio-mode per_agent --native-reward-coef 0.5 --native-reward-end-coef 0 \
  --native-anneal-generations 12 --generation 0 --native-step-only \
  --seed 101 --epochs 2 --batch-size 4 --device cpu \
  --output rl_v4/runs/g11/zerg_s101/g01/model.pt --dry-run

# 下一代采样用g01/model.npz，PPO从g01/model.pt恢复；generation改为1，以此类推。
# C. 更宽的局部技能实验，单独于整场交战实验开展。
"$G11_NATIVE" -m rl_v4.option_rollout --mode option_train --library K1 \
  --weights rl_v4/runs/g11/zerg_bc/model_best.npz \
  --schedule rl_v4/schedules/p0_all_live_bane45.json \
  --manifest ../tz90_20261129/manifests/z_ppo_train_bane.json --count 16 \
  --training-seed 101 --sample-seed 101 --require-ctde-state \
  --output rl_v4/runs/g11/bane_s101/g00_rollout --dry-run
# 对上述Option分片复用B的PPO命令并改shards/output；问题奖励单因素才另加：
# --reward-schema unit_relational_v1 \
# --reward-hook rl_v4/rewards/bane_problem_v2.py:reward --reward-cap 0.25

# 评估只使用公开部署，无require-ctde-state，无训练奖励系数。
"$G11_NATIVE" -m rl_v4.evaluate --race zerg --mode combat_after_muster \
  --weights rl_v4/runs/g11/zerg_s101/g01/model.npz \
  --manifest ../tz90_20261129/manifests/z_dev.json --count 16 \
  --output rl_v4/runs/g11/zerg_s101/dev_g01 --dry-run
```

上面16局只用于接口核查/小规模调试，不代表足够的训练预算。正式训练步数、候选数与评估次数由后续冻结实验协议确定；不得据开发挑选后的最好分数宣布泛化提升。

## 6. 开跑前与接下来应该验证什么

本轮只读磁盘检查时根盘约剩3.0 GB，数据盘约203 GB；没有删除 `.codex`、系统日志或其他目录。长任务前由操作者重新检查实时容量，避免把新模型/缓存放根盘。

先固定一个初始化、同一控制范围、同一预算，做 `obs/ctde_state × sparse/native` 小型训练诊断，再决定是否增加问题奖励和更宽 Option。原生信号、特权 Critic、控制域和 BC 示范同时全改后赢了，也无法知道哪项起作用。只有候选在独立开发比较中有可靠增益，才投入能力卡驱动的四格确认；负能力卡继续保留作上层拒收材料。

本轮另只读复算 L-10 原始600对局，窗口关 FM 实际是**救14、丢31、净−17，精确配对 p=0.01609436**。L-10 主报告的胜场401→384和 p 正确，但手写“救0丢17”有误；复核产物在 `g11_audit/l10_fm_pair_recheck.json`。未修改旧报告、未新增对局。
