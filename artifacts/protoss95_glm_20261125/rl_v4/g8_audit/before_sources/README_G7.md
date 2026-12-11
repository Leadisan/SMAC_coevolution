# G-7：Latent-PPO / PPO+RND 独立交付

本目录提供神族与虫族 5v5 的团队潜变量循环 PPO、RND 对照、行为与路由诊断，以及 Round 2 奖励沙盒。这不是原版 MAVEN、PGA-ME 或 DIAYN 的复现。

**本次只执行 CPU 单测、已有公开轨迹的离线回放和 CLI 干跑。SC2 新对局为 0，GPU 训练为 0。合成数据上的数步 CPU 优化只是单测，不是实验成绩。** 原生采集接口已接线，但本工单没有实际启动 SC2。

## 文件与接口

| 文件 | 职责 |
| --- | --- |
| `paths.py`, `__init__.py` | 新输出限于 `rl_v4/`；临时目录为仓库根下 `.tmp_rlv4`；禁止字节码缓存。 |
| `model.py` | `Config`、`ActorCritic`、`load_checkpoint`、`save_checkpoint`、`export_numpy`；旧 Schema-3 载入及正交潜变量热启动。 |
| `numpy_inference.py` | `NumpyLatentPolicy.load(path)`、`step(batch, hidden, critic_hidden)`、`forward(batch)`；零导入 Torch。 |
| `data.py` | 完整序列补齐、`latent_z`、旧数据兼容、复用正式面板排除检查。 |
| `rollout.py` | 两族采样、`LatentScheduler`、逐拍记录、共同切入状态、原生环境清理与 `--dry-run`。 |
| `ppo_train.py` | 冻结版本核验、循环 PPO、逐拍 GAE、KL、组内基线与可选辅助奖励。 |
| `public_geometry.py`, `rnd.py` | 无 Torch 相对状态投影；固定目标网络、预测器及滚动统计。 |
| `mi.py` | 默认关闭的轨迹区分度正则。 |
| `reward_sandbox.py` | 受限奖励 DSL、公开字段投影与单局累计绝对值封顶。 |
| `evaluate.py` | 单策略或全部固定 z 的未塑形整局评估。 |
| `diagnostics.py` | 三项行为坐标、共同历史上的动作分歧、分组交叉验证路由及 Oracle 并集。 |
| `test_*_v4.py`, `test_rlv4.py` | CPU 单项与总验收；通过后生成 `DELIVERY_G7.json`。 |

没有修改 `rl_v3/`、`zerg_rl/`、`tz90_20261129/` 的已有文件。只读导入旧路径模块后，本进程将其路径配置函数重定向到本目录；这不修改磁盘源码，不影响其他执行器。受保护源码的前后 SHA-256 检查记录在 `test_logs/`。

## 模型与数值口径

- 保留 Schema-3：5 友军、5 可见敌军，2 层 4 头边感知注意力，单位 Actor GRU 和独立 Critic GRU，11 个原生动作。自身/友军边/敌军边维度分别为神族 `13/5/8`、虫族 `16/5/11`。
- K=0 不增加参数，保留旧权重名和旧执行路径，兼容旧 `.pt/.npz`。新旧 Torch 对比、新旧 NumPy 对比分别完全一致。
- **兼容性不等于旧模型跨后端误差消失。** 已训练 h128 检查点的旧 Torch/旧 NumPy 原本就有约 `4.77e-6`（神族）和 `2.38e-6`（虫族）的最大误差。保留 K=0 行为也保留这项旧误差，没有把它记作 `<1e-6`。K=0 PPO 仍执行严格概率回放，超限会拒绝训练，不静默放宽阈值。
- K>0 在 Actor 和 Critic 的编码表征上分别加独立 `Embedding(K,H)`。热启动保留全部主干张量；条件层以 `--seed` 可复现的正交初始化打破对称，行范数默认 0.05。不同 z 的初始 logits 非零差异，不保证初始贪心动作不同。
- 为达到新潜变量路径 `<1e-6` 的跨后端验收，K>0 显式使用 `compute_dtype=float64` 的内部计算与循环状态，权重保存及优化参数仍为 float32。实测误差见 `test_logs/metrics.json`。**这可能降低 4090 训练吞吐，本次未进行 GPU 性能测试。** 在线与离线回放都使用同样精度，不逐拍偷偷舍入状态。
- Torch 输入 `latent_z[B,T]`，NumPy 单步输入 `latent_z[B]`，分片保存 `latent_z[T]`。K=0 记 -1；K>0 有效步必须在 `[0,K)`。死亡单位状态清零，补齐不改变最终记忆。
- 默认 z 在整个交战阶段固定。神族集结仍推进网络记忆，但严格执行冻结 G，`control_mask=False`；窗口只统计接管后的步数。切换 z 保留记忆，训练回放相同的潜变量历史。

## CLI 接棒流程

以下在 `artifacts/protoss95_glm_20261125/` 执行。采样和评估示例带 `--dry-run`，不会启动 SC2；真正开跑由下一执行器去掉参数。实际采集所用解释器需具备对应的 SC2 运行依赖；本次仅验证 CPU 依赖。

```bash
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/home/ubuntu/yunpan/RSI-STAR/.tmp_rlv4
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# 仅发布神族 K=4 初始化，不消耗环境步。
python -m rl_v4.ppo_train --race protoss \
  --init-checkpoint rl_v3/runs/bc_s3_dagger1/model.pt \
  --num-latents 4 --latent-init-scale 0.05 --seed 17 \
  --output rl_v4/runs/p_init/model.pt

# 虫族初始化。
python -m rl_v4.ppo_train --race zerg \
  --init-checkpoint ../tz90_20261129/zerg_rl/runs/bc_s3_h128/model.pt \
  --num-latents 4 --seed 17 --output rl_v4/runs/z_init/model.pt

# 同开局依次执行 z=0..3，动作采样种子独立；此处仅干跑。
python -m rl_v4.rollout --race protoss --weights rl_v4/runs/p_init/model.npz \
  --manifest trials/manifests/dev1.json --start 0 --count 4 \
  --group-size 4 --latent-policy round_robin --sample-seed 71 \
  --output rl_v4/runs/p_collect --dry-run

python -m rl_v4.rollout --race zerg --weights rl_v4/runs/z_init/model.npz \
  --manifest ../tz90_20261129/manifests/z_dev.json --start 0 --count 4 \
  --group-size 4 --latent-policy round_robin --sample-seed 71 \
  --output rl_v4/runs/z_collect --dry-run

# 真正采集完成后，干跑核对冻结版本与逐拍概率。
python -m rl_v4.ppo_train --race protoss --checkpoint rl_v4/runs/p_init/model.pt \
  --shards rl_v4/runs/p_collect --ref-checkpoint rl_v3/runs/bc_s3_dagger1/model.pt \
  --kl-coef 0.005 --group-baseline 0.5 --terminal-hp-coef 0.0 \
  --epochs 2 --batch-size 4 --lr 0.0001 --entropy-coef 0.01 --value-coef 0.5 \
  --seed 17 --device cpu --output rl_v4/runs/p_next/model.pt --dry-run

# 全部固定 z 的未塑形评估；只测一项可改用 --latent-policy fixed:2。
python -m rl_v4.evaluate --race protoss --weights rl_v4/runs/p_init/model.npz \
  --manifest trials/manifests/dev1.json --count 4 --all-latents \
  --output rl_v4/runs/p_eval --dry-run
```

`--init-checkpoint` 只做初始化发布，禁止同时提供 `--shards`：新条件层改变策略，不能把旧样本冒充新策略的 on-policy 数据。先导出，再采样，再用 `--checkpoint` 优化。检查点不可覆盖；`.pt` 绑定伴随 `.npz` 的 SHA-256，训练逐张量核验两份权重，并拒绝重复轨迹身份。

`uniform` 的潜变量随机流独立于动作流。`round_robin` 在 group_size=K 时同开局遍历全部 z；group_size=1 时跨开局轮转。分片采样与整份采样给同一开局分配相同种子。`--latent-window 4` 每四个受控步重采/轮转，`fixed:k` 始终固定。

神族使用 `combat_after_muster`，虫族使用 `full_team`。真实奖励只有终局胜利 1，其余 0。HP、RND、MI、沙盒奖励不修改分片真实奖励与评估胜率。搜索或贪心分片不能进入 PPO。正式面板检查同时核对路径、种子、场景 SHA，改名不能绕过。

## Round 1 的开关

| 对照 | 设置 |
| --- | --- |
| 原 PPO | K=0，rnd_coef=0、mi_coef=0，不传 reward-hook。 |
| Latent-PPO | K=4，其余新增奖励全部关闭。 |
| PPO+RND | K=0，单独打开如 `--rnd-coef 0.02 --rnd-clip 1.0`。系数只是待调起点。 |
| 可选轨迹区分度 | `--mi-coef 0.01`；要求 K>=2 且采样中至少有两个受控 z。 |

RND 排除边界距离、移动/攻击合法位、绝对坐标、身份、动作标签、血量与胜负，只池化存活/可见实体的公开相对特征，神族 34 维、虫族 46 维。目标网络固定；预测器、指数滑动均值/方差和优化器会保存到下一代检查点。统计与训练只使用受控步，排除集结和补齐步。

轨迹判别器按 z 窗口分段，使用相对几何变化；单帧段不产生轨迹奖励。每段奖金不会因段长直接倍增。它是可选区分度正则，不把判别准确率当作技能质量。

每轮 PPO 开始前计算并冻结辅助奖励，不在 epoch 中改写优势。RND/MI 使用独立优化器，其损失不直接更新 Actor。日志分别记录 `rnd_loss`、`intrinsic_mean`、`mi_loss`、`mi_bonus_mean` 和 `unshaped_win_rate`。关闭时不构建辅助网络或沙盒。

`--group-baseline` 不带值等于 0.5。只对同场景、同原生初态、同模型、不同动作采样种子的完整终局组，混合 GAE 与留一组内相对胜率；单例仍是 GAE，Critic 的回报目标不变。

## Round 2 奖励沙盒

源码放在 `rl_v4/rewards/example.py` 等新路径，通过 `--reward-hook rl_v4.rewards.example:reward --reward-cap 0.25` 使用；也支持绝对文件路径加 `:reward`。只解析 AST 并由有限步解释器计算，**不会导入或 exec 提案模块**。

```python
def reward(ctx):
    # 仅示范可执行语法，不是推荐作战奖励。
    change = ctx['next_relative_features'][0] - ctx['relative_features'][0]
    return clip(change, -0.01, 0.01)
```

公开字段严格限于 `step`、`relative_features`、`actions`（实际执行命令）、`alive`、`enemy_visible`、`next_relative_features`、`next_alive`。不暴露当前 G 建议、隐藏敌情、胜负或终局血盾。末步没有后继决策帧时，next_* 等于当前值，不伪造终局观测。

允许常数、局部变量、简单条件/数值运算和 `abs/min/max/sum/len/float/clip`。拒绝 import、属性访问、open、exec、循环、递归、隐藏字段、装饰器与模块顶层额外语句。限制文件大小、AST 节点、运算次数及数值范围，非有限值立即报错。

硬上限为每局 **sum(abs(aux_reward)) <= reward_cap**，不能用正负抵消绕过；集结步不消耗预算。训练记录奖励源码 SHA-256。沙盒限制执行能力和奖励幅度，不替代战术价值验证。

## 纯行为与路由诊断

`behavior_descriptor(ep)` 不读胜负、掉血或终局结果：

- `contact_spread`：交战段中敌我原生射程至少一对相交的接触拍，存活友军无序两两距离均值，先逐拍平均再跨拍平均。
- `combat_move_rate`：交战段存活单位机会中，实际移动指令 2–5 的比例。
- `attack_concentration`：至少两名存活友军同时下达合法攻击指令时，指向众数敌人的比例。没有符合步则为 None/JSON null。

`pairwise_action_disagreement(proposals, alive, legal)` 必须比较共同参考状态和执行历史；每个 z 分别推进该历史的 GRU。不能比较各自滚出的不同状态冒充模式坍缩检验。`behavior_coordinate_difference` 保留缺失值。

采集器在首次接管前记录入口公开特征、切入步、公开输入摘要和实际执行前缀摘要。没有交战入口的局记 `no_combat_entry`，不替换为终局特征。下列函数核对候选面板、入口及前缀一致性。无入口局的覆盖率需要单独报告，不能丢弃后仍称完整面板结果。

```python
from rl_v4.diagnostics import build_routing_dataset, cross_validated_router
data = build_routing_dataset(candidate_records)  # {候选名: 逐局JSON列表}
report = cross_validated_router(data['features'], data['wins'], data['groups'],
                               folds=5, seed=17, candidate_names=data['candidate_names'])
```

分组对同场景 SHA、种子或原生初态做传递合并。Logistic 路由器固定正则强度，每折只用训练数据拟合标准化、权重及平局选择。报告 OOF 胜率、相对训练折最优单候选的救/丢/净和精确 McNemar p 值；另列**事后全板最优单候选**比较。Oracle 是事后整局胜局并集，不是可实现策略，也不是任意技能组合的上界。

CLI 输入 NPZ 为 `features[N,D]`、`wins[N,K]`、`groups[N]`、`feature_provenance='decision_entry_public'`，应从上述对齐函数生成，不能把终局统计自行标成入口特征。

```bash
python -m rl_v4.diagnostics --race protoss --input rl_v4/runs/routing_inputs.npz \
  --output rl_v4/runs/router_report.json --folds 5 --seed 17
```

## 验收

```bash
PYTHONDONTWRITEBYTECODE=1 TMPDIR=/home/ubuntu/yunpan/RSI-STAR/.tmp_rlv4 \
  python -m rl_v4.test_rlv4
```

总入口在单测期间阻止 CUDA 初始化及两个原生采集入口。全部测试通过、受保护源码哈希不变后才写 `DELIVERY_G7.json`，包含日志、误差、文件清单和 SHA-256；不包含回执自身哈希，避免循环定义。

现有轨迹只用于兼容性验收：神族 bc_s3_dagger1 与旧 57 步公开轨迹，虫族 bc_s3_h128 与旧 35 步公开轨迹。它们未用于策略训练或新胜率报告。本次通过表示 CPU 代码验收通过，不代表已发现新技能、完成原生清理实测或提升胜率。独立面板、多训练种子、SC2 实测和 GPU 吞吐留给下一执行器。
