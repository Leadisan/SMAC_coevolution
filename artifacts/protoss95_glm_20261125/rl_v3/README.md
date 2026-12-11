# rl_v3：G 上的循环学习与双人多拍执行框架

全部新增代码、默认验收记录位于本目录。旧 `rl/`、冻结技能、模型和清单不改写。
G 固定为 `trials/arms/k_kiteafter.json`，清单 SHA256 为
`d2189e7b11073778a4b8896a96e428905a8ca0aed59749ce247af3667e6d7a8a`，
入口 `skills/support14.py`，variant 为
`hold=on|p_f_len=64|enroute=always|hold_muster=on|contact=1|combat=kite`。

## 接口

| 文件 | 主要接口 |
|---|---|
| `features.py` | `FeatureBuilder.build(source, base_action, roles=None, enemy_roles=None, protected_mask=None)`；下令后 `commit(exec_action)` |
| `model.py` | `ActorCritic(Config(...))(batch, hidden=None, critic_hidden=None)`；`export_numpy(model, path)` |
| `numpy_inference.py` | `NumpyPolicy.load(path).step(frame, hidden=None, critic_hidden=None)`，纯 NumPy 推理 |
| `legacy_model.py` / `legacy_numpy.py` | 旧 schema 1/2 的兼容实现，旧检查点不会被伪装成新架构 |
| `baseline.py` | `verify_g()` 校验清单和 128 个源文件；`FrozenG.reset()/act(...)` 管理每局状态 |
| `rollout.py` | `LearningTeam`、`PairOption`、`run_episode(...)`；采集每局独立 NPZ |
| `data.py` | 完整对局切分、分片校验、`.pt/.npz` 检查点读写 |
| `bc_train.py` | G 的监督模仿、整局分组留出、离线单兵与联合动作一致率 |
| `ppo_train.py` | 冻结采样版本的循环序列 PPO、逐拍 GAE、旧策略概率重算 |
| `evaluate.py` | 少量独立完整对局的 G／full_team 同开局配对评估 |
| `test_consistency.py` | 强制总验收，默认包含 2 局真实 SC2 |

单拍特征包含 `allies[5,9]`、`enemies[5,12]`、`summary[5,25]`、`global[9]`，以及
`legal[5,11]`、`alive[5]`、`enemy_mask[5]`、`reset[5]`、`roles[5]`、`valid`。
schema 3 增加 `self_geometry[5,13]`、`ally_edges[5,5,5]`、`enemy_edges[5,5,8]`。
自身几何是 N/S/E/W 边界距离（/32）、四方向是否合法、冷却≤4/≤8及cd/32、指向活队友质心的向量（/16）。
友军边为指向列队友的位移（/16）、中心距（/16）、碰撞间距（/4）及同兵种标记；
敌军边为相对位移、中心距、双方真实射程余量（/8）、原生可攻击标记、驻停射程带标记及上拍移动朝向我方的余弦。
射程包含双方碰撞半径。无连续可见历史时余弦为0，死亡/不可见端点的整条边置零。
`geometry_features(frame)` 同时用于在线编码和旧分片重建，不读取当前 G 标签、敌方命令或敌方冷却。
审计列另含 `base_action`、`prev_base_action`、`prev_exec_action`、`outcomes`。
训练按 `[B,T,...]` 加批与时间轴；输出 `logits[B,T,5,11]`、`values[B,T]`、
`hidden[B,T,5,H]`、`final_hidden[B,5,H]`、`termination_logits[B,T]`，以及
`critic_hidden[B,T,H]`、`final_critic_hidden[B,H]`；部署每拍需分别传回 Actor/Critic 隐状态。
默认 H=64。角色 0 表示未绑定，1/2 表示 A/B，3 表示未受控的保护对象。
`enemy_roles[5]` 的 1 标明绑定敌人；`protected_mask[5]` 标明保护对象，允许与 A/B 重合。
未绑定时三类标记均为 0。新建模型默认 schema 3，两个完全独立的编码器各用 2 层、4 头注意力，
相对边同时进入注意力分数和 Value 聚合。Critic 有独立因果 GRU 和线性价值头；Actor 维持逐单位 GRU。
读取旧 schema 1/2 的 PT/NPZ 会分派到兼容实现，保留旧行为，不声称完成架构升级。

历史记录严格按“本拍规则建议 → 最终实际命令 → 下拍可见后果”推进。
死亡也保留其最后命令和损失供审计，神经编码屏蔽死亡槽。
冷却重置是 `post_cd > max(0, pre_cd - 8) + 0.5` 的可观察代理，不声称命中或伤害归因。
敌方只使用团队公开可见状态及相邻可见帧差分，不读取敌方真冷却、命令或赛后数据。

默认 `Config.use_base_history=False`，G 的建议历史仅作审计；神经决策只使用实际执行历史。
开启该选项即为 baseline-assisted，评估报告会明确标记。Critic 使用独立编码器和线性值头。
full_team 的五名存活队员全部由神经输出控制；G 仍运行以记录建议，不干预选择。
`combat_after_muster` 在 G 的公开阶段信号为 start/muster 时完整执行 G；首个 combat 拍起永久接管全体存活队员。
两套 GRU 在集结期也逐拍推进，但 `control_mask=False`，没有该阶段的动作损失。
阶段字段只控制外部调度与审计，不作为 Actor 的 G 动作标签。缺失或不识别的阶段在接管前报错。

静态 pair_option 固定外部给出的两名队员。默认至少执行 2 拍、最多 6 拍，之后可由终止头提前交回；
角色死亡、可见性条件失效、超时或显式 `cancel()` 立即交回。其余三人始终执行 G。
`target` 参数同时用于绑定特征和可见性退出；静态模式不强制指定攻击目标。
两名角色的基础动作条件独立采样，当前不含自回归队友动作头。

动态模式用 `PairOption(adapter=...)`。`ContractAdapter` 的三个方法为
`try_bind(step, state, history) -> Binding | None`、
`action_mask(step, state, binding, legal) -> bool[2,11] 或 bool[5,11]`、
`check_exit(step, state, binding) -> ExitDecision | None`。
`Binding(units, target_enemy, protect_ally, contract_id, max_steps=6, min_steps=0)`
在一次执行期间保持对象不变；`memory` 只存合同内部记忆，`allow_termination` 控制本拍能否学习交回。
history 只含前拍公开状态、前拍规则/执行命令及当拍 G 建议，不含隐藏敌方信息。
硬/软退出均在采样前交回 G，学习终止头的交回则记录概率。退出当拍不重绑，下一拍可重新触发。
合同掩码与原生 legal 求交，仅约束 A/B；交集为空时整项退出，原因 `empty_contract_mask`。
保存的 `effective_legal` 用于采样、PPO replay、熵和 KL；原生 legal 保留作环境和特征校验。
人为截断时获取下一拍真实 G 提案及合同状态估值，阻断在 SC2 下令之前，不伪造下一条已执行命令。

内置 `P0_INTERCEPT` 只用公开相邻帧识别冲锋并按合同确定性绑定。
原合同允许选到 B=s，但 E1 禁止改 s 的命令：该冲突情形记录拒绝，不偷偷改选另一名 B；
通用接口允许未来 P1 明确选择 B=s。T3 进入贴身持续对攻后屏蔽学习交回及 T1/T2，仍保留硬退出。
P0/P1 拦截目前归档停训，接口保留用于兼容；本轮没有投入其 K1 训练。

## 执行命令

以下命令工作目录均为 `artifacts/protoss95_glm_20261125/`。
训练解释器为 `/home/ubuntu/yunpan/RSI-STAR/.venv-coevolution/bin/python`；
原生解释器为 `/home/ubuntu/yunpan/RSI-STAR/SMAC_skills/sc2_skill_adapter/.venv/bin/python`。
所有示例输出是新路径，已有同名检查点会报错。

```bash
# 总验收。--unit-only 仅供开发，不构成原生验收通过。
/home/ubuntu/yunpan/RSI-STAR/.venv-coevolution/bin/python rl_v3/test_consistency.py

# 从已有 G 开发轨迹模仿。按初态与开局种子分组切分，含同组多次采样的数据不会跨集合。
/home/ubuntu/yunpan/RSI-STAR/.venv-coevolution/bin/python rl_v3/bc_train.py \
  --trace-root trials/games/dev1/k_kiteafter \
  --trace-root trials/games/dev2/k_kiteafter \
  --output rl_v3/runs/bc/model.pt --device cuda --epochs 3

# 8,000 局纯净 G 示范：复用 data_g_demo/load.py，缓存逐局特征以供多 epoch 读取。
/home/ubuntu/yunpan/RSI-STAR/.venv-coevolution/bin/python rl_v3/bc_train.py \
  --gdemo-root data_g_demo/nat --gdemo-root data_g_demo/hard \
  --cache-dir rl_v3/runs/gdemo_cache --output rl_v3/runs/bc_demo/model.pt --device cuda

# 同架构继续 BC / DAgger：可同时输入纯净 G 示范和学生访问状态的 G 标签。
/home/ubuntu/yunpan/RSI-STAR/.venv-coevolution/bin/python rl_v3/bc_train.py \
  --init-checkpoint rl_v3/runs/bc_demo/model_best.pt \
  --gdemo-root data_g_demo/nat --shards rl_v3/runs/dagger \
  --output rl_v3/runs/bc_dagger/model.pt --device cuda --workers 4 --cosine-lr --move-weight 1.5

# 先检验独立完整对局。这里 4 是配对数，即 8 局，须由后续执行器显式启动。
/home/ubuntu/yunpan/RSI-STAR/SMAC_skills/sc2_skill_adapter/.venv/bin/python rl_v3/evaluate.py \
  --weights rl_v3/runs/bc/model.npz --output rl_v3/runs/eval_bc --episodes 4

# 固定版本采样：2 种开局 × 每种 2 个独立动作随机数流。
/home/ubuntu/yunpan/RSI-STAR/SMAC_skills/sc2_skill_adapter/.venv/bin/python rl_v3/rollout.py \
  --weights rl_v3/runs/bc/model.npz --output rl_v3/runs/collect_001 \
  --mode full_team --episodes 2 --group-size 2 --opening-seed 327600000 --sample-seed 172

# 双人专项示例：第 8 个决策开始绑定 u0/u1，最多执行 6 拍。
/home/ubuntu/yunpan/RSI-STAR/SMAC_skills/sc2_skill_adapter/.venv/bin/python rl_v3/rollout.py \
  --weights rl_v3/runs/bc/model.npz --output rl_v3/runs/pair_001 \
  --mode pair_option --pair-units 0,1 --pair-start-step 7 --pair-max-steps 6 --episodes 2

# 从指定清单区间采样；start 是原清单数组的零基位置，不重新生成开局。
/home/ubuntu/yunpan/RSI-STAR/SMAC_skills/sc2_skill_adapter/.venv/bin/python rl_v3/rollout.py \
  --weights rl_v3/runs/bc_demo/model_best.npz --output rl_v3/runs/combat_001 \
  --mode combat_after_muster --manifest trials/manifests/gdemo_hard.json --start 0 --count 4

# 一代 PPO。下一代必须用输出的新 NPZ 重新采样，不把旧数据重复当在策略数据。
/home/ubuntu/yunpan/RSI-STAR/.venv-coevolution/bin/python rl_v3/ppo_train.py \
  --checkpoint rl_v3/runs/bc/model.pt --shards rl_v3/runs/collect_001 \
  --output rl_v3/runs/ppo_001/model.pt --device cuda --gamma 1 --lam .95 --epochs 2
```

`evaluate.py --mode combat_after_muster` 使用同一接管规则，与 G 做完整对局配对。
`rollout.py --manifest` 与 `--episodes/--opening-seed` 互斥；`--count` 缺省取 start 后全部记录。
记录原清单哈希、源位置和 episode index；动作随机种子绑定源位置，拆分成多个进程不会改变采样身份。
清单例子仅为接口演示，实际训练仍需保持开发/正式面板隔离。

BC 除最终 `--output` 外保存 `model_best.pt/.npz`，按最低验证 NLL、同值时最高联合动作一致率选择。
验证 NLL 始终未加权；`--move-weight` 只改变训练目标中 N/S/E/W 标签的相对权重，默认1。
`--cosine-lr` 在本次 epoch 范围余弦衰减；`--init-checkpoint` 载入权重、重建优化器并保留原架构。
因此以旧 `bc_g8k` 初始化仍是旧模型；要训练新的边感知模型，请不传该旧检查点。

PPO 可加 `--ref-checkpoint rl_v3/runs/bc_demo/model.pt --kl-coef 0.02`；该系数仅为运行示例，需开发集调参。
默认 `--kl-coef 0.0` 不加载参考策略、不改变原更新。正则采用 KL(当前 || 冻结参考)，
只计算实际受控动作和允许学习交回的头，参考策略独立重放历史且不接收梯度。

示范入口逐局验证 `exec==base`、原生掩码、时序、存活与可见性；源摘要改变立即拒绝。
按场景 SHA、原生初态 SHA（若有）、种子做传递分组留出，正式面板身份同样被阻止。
缓存包含源码、数据与特征版本摘要；损坏缓存从已复核原数据原子重建。
输出和特征/库缓存仍在研究目录内。默认 TMPDIR/TMP/TEMP 与 `tempfile.tempdir` 统一为
`/home/ubuntu/yunpan/RSI-STAR/.tmp_rlv3`，让四进程 DataLoader 的 Unix socket 路径保持足够短。

采集器默认顺序运行，一进程只使用 G 及其神经覆盖器，避免和其他历史部署混用全局加载状态。
长跑可由外部执行器启动多个独立进程、使用不同输出目录与开局种子段，再合并同版本分片。
每组核验初态一致，记录动作种子与重复轨迹数量；`--require-distinct-groups` 可将重复动作序列变成错误。
不同随机数种子并不保证高度确定的策略一定产生不同动作。验收中的成组随机轨迹测试使用确定性小环境；
两局原生 smoke 专门检查 G 等价，按要求应该产生相同命令。

PPO 对完整序列重新前向，不截断每拍 GRU 梯度。概率只计算实际抽样的受控单位及有效交回决策；
交回拍仍属于 Actor 学习样本，未受控三人不进入动作损失。熵项是已采样决策头的熵正则。
默认只有终局获胜奖励 1，没有势函数塑形，也没有 GRPO 组内回报归一化。
SC2 任务时限是终局失败；`--max-steps` 人为截断单独记录并使用最后观测价值 bootstrap。
新分片标注用途，训练入口拒绝 smoke、评测、正式面板；保存并核对 G 与行为模型的哈希。

## 本次验收

2026-11-28 架构升级验收：`test_artifacts/geometry_acceptance_final_20261128/acceptance.json`，48 项通过，0 失败、0 跳过。
完整输出：`test_artifacts/geometry_acceptance_final_20261128.log`。原 14 项与 36 项验收记录保持原样。
Torch／NumPy 最大绝对差 `1.1920928955078125e-07`；未来帧对前缀影响、死亡／补齐污染均为 0。
动态合同采样／PPO replay 的联合 logp 最大误差 `5.960464477539063e-08`，价值最大误差 `2.2351741790771484e-08`。
集结后接管的双 GRU PPO replay 最大误差：联合 logp `2.384185791015625e-07`、价值 `2.9802322387695312e-08`。
新增覆盖边几何双轴置换、4-worker socket 与 BC 混合示范/DAgger 续训、最佳快照、余弦学习率、移动权重、
显式 Critic 记忆、集结 G 命令一致性与交战接管、manifest 索引及分进程随机数身份。
原示范隔离、合同退出/重绑定/掩码、KL 梯度测试仍全部通过；旧 v1 存档的 355 个动作保持不变。
此前对全部 8,000 局原始示范的 524,776 拍完整性检查保留记录，本轮只做小样本自动化训练回归，未做长训练。
两局原生复演同一开发开局，各 71 拍、355 条命令，分别覆盖选项关闭与未触发。
两者均与已有冻结 G 的完整轨迹逐命令 100% 一致，跨局污染复位与进程退出检查通过。
验收只检验实现正确性，不构成神经技能胜率提升的证据。
