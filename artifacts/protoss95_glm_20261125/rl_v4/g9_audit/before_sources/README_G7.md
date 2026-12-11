# G-7：Latent-PPO / PPO+RND 独立交付

**G-8 更新入口：[README_G8.md](README_G8.md)。当前总验收运行 `python -m rl_v4.test_g8`，保留原 46 项测试及历史 `DELIVERY_G7.json`；新回执为 `DELIVERY_G8.json`。**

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
- **兼容性不等于旧模型跨后端误差消失。** 已训练 h128 检查点的旧 Torch/旧 NumPy 原本就有约 `4.77e-6`（神族）和 `2.38e-6`（虫族）的最大误差。保留 K=0 行为也保留这项旧误差，没有把它记作 `<1e-6`。G-8 的 `--replay-tol` 默认对 K=0 明示为 `2e-5`，K>0 为 `1e-6`；K>0 拒绝设置更宽阈值。报告同时保存阈值及联合 log-prob/价值最大误差。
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

RND 排除边界距离、移动/攻击合法位、绝对坐标、身份、动作标签、血量与胜负，只池化存活/可见实体的公开相对特征，神族 34 维、虫族 46 维。目标网络固定；预测器、运行统计和优化器保存到下一代检查点。G-8 默认 `--rnd-normalizer-mode rms --rnd-decay 0.8`，按运行二阶矩缩放预测误差；旧模式显式指定 `centered --rnd-decay 0.99`。`--rnd-lr` 默认沿用主学习率。统计与训练只使用受控步，排除集结和补齐步。这是本项目的归一化方案，不是原版 RND 的完全复现声明。

轨迹判别器按 z 窗口分段，使用相对几何变化；单帧段不产生轨迹奖励。每段奖金不会因段长直接倍增。G-8 独立 `--mi-lr 0.001 --mi-steps 8`，每 PPO epoch 随机抽取至多 128 段做一次判别器更新，共做指定步数。记录更新前后 loss/accuracy/bonus；用于本代 GAE 的 bonus 保持冻结。它是可选区分度正则，不把判别准确率当作技能质量。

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

公开字段严格限于 `step`、`latent_z`（整数；K=0 为 -1）、`relative_features`、`actions`（实际执行命令）、`alive`、`enemy_visible`、`next_relative_features`、`next_alive`。不暴露当前 G 建议、隐藏敌情、胜负或终局血盾。末步没有后继决策帧时，next_* 等于当前值，不伪造终局观测。

允许常数、局部变量、简单条件/数值运算和 `abs/min/max/sum/len/float/clip`。拒绝 import、属性访问、open、exec、循环、递归、隐藏字段、装饰器与模块顶层额外语句。限制文件大小、AST 节点、运算次数及数值范围，非有限值立即报错。

硬上限为每局 **sum(abs(aux_reward)) <= reward_cap**，跨所有 z 共享，不能用正负抵消或切换 z 绕过；集结步不消耗预算。训练记录奖励源码 SHA-256 和 `reward_hook_abs_sum_by_z`（本代已封顶奖励按 z 的绝对值合计）。某个 z 返回 0 只关闭其沙盒奖励，不能排除共享主干与 RND/MI 的影响。沙盒限制执行能力和奖励幅度，不替代战术价值验证。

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
  python -m rl_v4.test_g8
```

总入口在单测期间阻止 CUDA 初始化及两个原生采集入口。G-8 全部测试通过、受保护源码哈希不变后才写 `DELIVERY_G8.json`，包含日志、误差、文件清单和 SHA-256；不包含回执自身哈希，避免循环定义。原 G-7 总入口保留用于历史追溯，不要执行它来覆盖旧回执。

现有轨迹只用于兼容性验收：神族 bc_s3_dagger1 与旧 57 步公开轨迹，虫族 bc_s3_h128 与旧 35 步公开轨迹。它们未用于策略训练或新胜率报告。本次通过表示 CPU 代码验收通过，不代表已发现新技能、完成原生清理实测或提升胜率。独立面板、多训练种子、SC2 实测和 GPU 吞吐留给下一执行器。

## G-8 公开相对特征完整索引（public-relative-v1）

以下为 `relative_features` / `next_relative_features` 的实际顺序，保留 G-7 ABI。mean/std 对存活友军或存活友军—可见敌军对池化；友军边排除对角，使用有向非自身单位对。std 是总体标准差（ddof=0）；没有有效样本时 mean/std 均为 0。表中尺度由原特征构造器施加，本层不再缩放。

边界距离、移动/攻击合法标志、绝对坐标、血盾和胜负不在此向量中。`own_range_margin` 是几何范围，不保证当前有攻击机会；敌爆虫 `blast_margin` 边项对所有可见敌人计算，不能误认为仅对爆虫统计。友军质心偏移和有向友军 dx/dy 的均值常因对称抵消而接近零，不能把它们解释为队伍前进方向。

| race | index | 原特征列 | 统计 | 物理含义 |
| --- | ---: | --- | --- | --- |
| protoss | 0 | `self_geometry[8]` | mean | 己方冷却已知且 <=4 loops 的标志；均值为该类存活单位比例 |
| protoss | 1 | `self_geometry[9]` | mean | 己方冷却已知且 <=8 loops 的标志；均值为该类存活单位比例 |
| protoss | 2 | `self_geometry[10]` | mean | 己方已知冷却 loops/32；未知记 0 |
| protoss | 3 | `self_geometry[11]` | mean | (存活己方质心 x - 本单位 x)/16 |
| protoss | 4 | `self_geometry[12]` | mean | (存活己方质心 y - 本单位 y)/16 |
| protoss | 5 | `self_geometry[8]` | std | 己方冷却已知且 <=4 loops 的标志；均值为该类存活单位比例 |
| protoss | 6 | `self_geometry[9]` | std | 己方冷却已知且 <=8 loops 的标志；均值为该类存活单位比例 |
| protoss | 7 | `self_geometry[10]` | std | 己方已知冷却 loops/32；未知记 0 |
| protoss | 8 | `self_geometry[11]` | std | (存活己方质心 x - 本单位 x)/16 |
| protoss | 9 | `self_geometry[12]` | std | (存活己方质心 y - 本单位 y)/16 |
| protoss | 10 | `ally_edges[0]` | mean | (列友军 x - 行友军 x)/16 |
| protoss | 11 | `ally_edges[1]` | mean | (列友军 y - 行友军 y)/16 |
| protoss | 12 | `ally_edges[2]` | mean | 友军两两中心距离/16 |
| protoss | 13 | `ally_edges[3]` | mean | (友军中心距离-双方碰撞半径之和)/4 |
| protoss | 14 | `ally_edges[4]` | mean | 这对友军同兵种的标志 |
| protoss | 15 | `ally_edges[0]` | std | (列友军 x - 行友军 x)/16 |
| protoss | 16 | `ally_edges[1]` | std | (列友军 y - 行友军 y)/16 |
| protoss | 17 | `ally_edges[2]` | std | 友军两两中心距离/16 |
| protoss | 18 | `ally_edges[3]` | std | (友军中心距离-双方碰撞半径之和)/4 |
| protoss | 19 | `ally_edges[4]` | std | 这对友军同兵种的标志 |
| protoss | 20 | `enemy_edges[0]` | mean | (敌方 x - 我方 x)/16 |
| protoss | 21 | `enemy_edges[1]` | mean | (敌方 y - 我方 y)/16 |
| protoss | 22 | `enemy_edges[2]` | mean | 敌我中心距离/16 |
| protoss | 23 | `enemy_edges[3]` | mean | (敌我中心距离-己方武器射程-双方碰撞半径之和)/8；<=0 为几何范围内 |
| protoss | 24 | `enemy_edges[4]` | mean | (敌我中心距离-敌方兵种静态武器射程-双方碰撞半径之和)/8；不是隐藏敌方冷却 |
| protoss | 25 | `enemy_edges[6]` | mean | 原生动作中心距门槛 <= 中心距 <= 己方武器射程加双方半径之和的标志 |
| protoss | 26 | `enemy_edges[7]` | mean | 敌人上拍可见位移与其上拍位置指向我方当前位置的余弦；无历史或零位移记 0 |
| protoss | 27 | `enemy_edges[0]` | std | (敌方 x - 我方 x)/16 |
| protoss | 28 | `enemy_edges[1]` | std | (敌方 y - 我方 y)/16 |
| protoss | 29 | `enemy_edges[2]` | std | 敌我中心距离/16 |
| protoss | 30 | `enemy_edges[3]` | std | (敌我中心距离-己方武器射程-双方碰撞半径之和)/8；<=0 为几何范围内 |
| protoss | 31 | `enemy_edges[4]` | std | (敌我中心距离-敌方兵种静态武器射程-双方碰撞半径之和)/8；不是隐藏敌方冷却 |
| protoss | 32 | `enemy_edges[6]` | std | 原生动作中心距门槛 <= 中心距 <= 己方武器射程加双方半径之和的标志 |
| protoss | 33 | `enemy_edges[7]` | std | 敌人上拍可见位移与其上拍位置指向我方当前位置的余弦；无历史或零位移记 0 |
| zerg | 0 | `self_geometry[8]` | mean | 己方冷却已知且 <=4 loops 的标志；均值为该类存活单位比例 |
| zerg | 1 | `self_geometry[9]` | mean | 己方冷却已知且 <=8 loops 的标志；均值为该类存活单位比例 |
| zerg | 2 | `self_geometry[10]` | mean | 己方已知冷却 loops/32；未知记 0 |
| zerg | 3 | `self_geometry[11]` | mean | (存活己方质心 x - 本单位 x)/16 |
| zerg | 4 | `self_geometry[12]` | mean | (存活己方质心 y - 本单位 y)/16 |
| zerg | 5 | `self_geometry[13]` | mean | 本单位是爆虫的标志；均值为存活己方爆虫比例 |
| zerg | 6 | `self_geometry[14]` | mean | 对可见敌爆虫取 min((中心距-2.2-己方半径)/8)，未见爆虫为 1；旧构造器的非爆虫占位 1 可能使上端截到 1 |
| zerg | 7 | `self_geometry[15]` | mean | 本单位是刺蛇且存在可见敌人在中心距 (5,6.25] 内的标志 |
| zerg | 8 | `self_geometry[8]` | std | 己方冷却已知且 <=4 loops 的标志；均值为该类存活单位比例 |
| zerg | 9 | `self_geometry[9]` | std | 己方冷却已知且 <=8 loops 的标志；均值为该类存活单位比例 |
| zerg | 10 | `self_geometry[10]` | std | 己方已知冷却 loops/32；未知记 0 |
| zerg | 11 | `self_geometry[11]` | std | (存活己方质心 x - 本单位 x)/16 |
| zerg | 12 | `self_geometry[12]` | std | (存活己方质心 y - 本单位 y)/16 |
| zerg | 13 | `self_geometry[13]` | std | 本单位是爆虫的标志；均值为存活己方爆虫比例 |
| zerg | 14 | `self_geometry[14]` | std | 对可见敌爆虫取 min((中心距-2.2-己方半径)/8)，未见爆虫为 1；旧构造器的非爆虫占位 1 可能使上端截到 1 |
| zerg | 15 | `self_geometry[15]` | std | 本单位是刺蛇且存在可见敌人在中心距 (5,6.25] 内的标志 |
| zerg | 16 | `ally_edges[0]` | mean | (列友军 x - 行友军 x)/16 |
| zerg | 17 | `ally_edges[1]` | mean | (列友军 y - 行友军 y)/16 |
| zerg | 18 | `ally_edges[2]` | mean | 友军两两中心距离/16 |
| zerg | 19 | `ally_edges[3]` | mean | (友军中心距离-双方碰撞半径之和)/4 |
| zerg | 20 | `ally_edges[4]` | mean | 这对友军同兵种的标志 |
| zerg | 21 | `ally_edges[0]` | std | (列友军 x - 行友军 x)/16 |
| zerg | 22 | `ally_edges[1]` | std | (列友军 y - 行友军 y)/16 |
| zerg | 23 | `ally_edges[2]` | std | 友军两两中心距离/16 |
| zerg | 24 | `ally_edges[3]` | std | (友军中心距离-双方碰撞半径之和)/4 |
| zerg | 25 | `ally_edges[4]` | std | 这对友军同兵种的标志 |
| zerg | 26 | `enemy_edges[0]` | mean | (敌方 x - 我方 x)/16 |
| zerg | 27 | `enemy_edges[1]` | mean | (敌方 y - 我方 y)/16 |
| zerg | 28 | `enemy_edges[2]` | mean | 敌我中心距离/16 |
| zerg | 29 | `enemy_edges[3]` | mean | (敌我中心距离-己方武器射程-双方碰撞半径之和)/8；<=0 为几何范围内 |
| zerg | 30 | `enemy_edges[4]` | mean | (敌我中心距离-敌方兵种静态武器射程-双方碰撞半径之和)/8；不是隐藏敌方冷却 |
| zerg | 31 | `enemy_edges[6]` | mean | 原生动作中心距门槛 <= 中心距 <= 己方武器射程加双方半径之和的标志 |
| zerg | 32 | `enemy_edges[7]` | mean | 敌人上拍可见位移与其上拍位置指向我方当前位置的余弦；无历史或零位移记 0 |
| zerg | 33 | `enemy_edges[8]` | mean | 该可见敌人是爆虫的标志；所有存活友军-可见敌军对上池化 |
| zerg | 34 | `enemy_edges[9]` | mean | (敌我中心距离-2.2-己方半径)/8；对所有可见敌人计算，不仅敌爆虫 |
| zerg | 35 | `enemy_edges[10]` | mean | 该对中我方为刺蛇且敌方中心距处于 (5,6.25] 的标志 |
| zerg | 36 | `enemy_edges[0]` | std | (敌方 x - 我方 x)/16 |
| zerg | 37 | `enemy_edges[1]` | std | (敌方 y - 我方 y)/16 |
| zerg | 38 | `enemy_edges[2]` | std | 敌我中心距离/16 |
| zerg | 39 | `enemy_edges[3]` | std | (敌我中心距离-己方武器射程-双方碰撞半径之和)/8；<=0 为几何范围内 |
| zerg | 40 | `enemy_edges[4]` | std | (敌我中心距离-敌方兵种静态武器射程-双方碰撞半径之和)/8；不是隐藏敌方冷却 |
| zerg | 41 | `enemy_edges[6]` | std | 原生动作中心距门槛 <= 中心距 <= 己方武器射程加双方半径之和的标志 |
| zerg | 42 | `enemy_edges[7]` | std | 敌人上拍可见位移与其上拍位置指向我方当前位置的余弦；无历史或零位移记 0 |
| zerg | 43 | `enemy_edges[8]` | std | 该可见敌人是爆虫的标志；所有存活友军-可见敌军对上池化 |
| zerg | 44 | `enemy_edges[9]` | std | (敌我中心距离-2.2-己方半径)/8；对所有可见敌人计算，不仅敌爆虫 |
| zerg | 45 | `enemy_edges[10]` | std | 该对中我方为刺蛇且敌方中心距处于 (5,6.25] 的标志 |
