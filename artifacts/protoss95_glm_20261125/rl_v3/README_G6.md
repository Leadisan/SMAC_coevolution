# G-6：三族核心代码交付

本次交付代码、CPU 单元测试和共享库编译。没有运行 GPU 训练、批量评估或真实 SC2 对局，也没有产生新的胜率结论。历史冻结部署未修改；`verify_g()` 校验仍通过。

## 实现与验证边界

- `fm_core.hpp` 是三族共用的无可变全局变量内核。每次调用显式传入单位状态、动作掩码、5 人完整提案、两组敌方冷却估计、追击对象估计和 `Params`。三个 `.cpp` 仅导出各族 ABI；全部以 `-O3 -Wall -Wextra -Werror` 编译。
- 物理参数使用仓库原生统计：半径、每 loop 移速、武器射程、武器周期、兵种加成、逐击护甲/护盾、医疗机 4.5 HP/8 loops、虫族 0.068 HP/4 loops、爆虫 2.2+受击者半径的攻击/死亡/连锁爆炸。按单 loop 积分；联合动作只控制首个 8-loop 决策窗，其后统一使用模拟器的默认追击、选靶和治疗规则，下一真实拍重新规划。
- **这是使用原生参数的公开状态前推近似，并非 SC2 引擎的逐帧精确复刻。** 碰撞使用圆形分离，巨像使用可配置矩形扫射覆盖；没有复刻引擎寻路、弹道在途状态、攻击起手和重新下令延迟，也未做真实 SC2 校准。因此不能把模拟伤害或评分视为保证命中的实际伤害，更不能据此宣布达到 95%/90%。GLM 接手时须先用短轨迹校准这些误差，再做冻结评估。
- 敌方冷却是公开净掉血和可达距离推断出的假设，与默认冷却样本等权评分；不读取敌方隐藏冷却、命令、真实锁定对象。不可见敌人不进入模型；清空局部可见敌人不自动记为全队胜利。
- `g_only` 精确返回同拍冻结 G 提案；`nn_only` 精确返回同拍神经贪心提案。神族两者都在 G 集结完成后切入，集结阶段保持 G 命令并推进神经记忆。验证是单元级逐命令检查，本工单未运行新原生对局。
- **搜索动作没有神经策略的 on-policy 概率。** hybrid 分片标为搜索数据，PPO 拒绝；可以用其现场专家标签做 BC/DAgger。PPO 只接收同一 checkpoint 的 temperature=1 分类采样分片。
- 冻结 G 的旧内核本来有全局参数，仍由原 `FrozenG` 的加锁保存/恢复机制隔离；本次新增三个内核均无可变全局符号，跨实例 A/B/A 复测通过。没有改写冻结内核。

## 神族接口

`HybridPolicy(cfg).choose(state, g_actions, neural_logits)` 输入公开 bridge 状态、5 个 G 动作和 `[5,11]` 神经 logits，返回合法的完整 5 人动作；非法提案立即报错。

`--hybrid-cfg` 支持 JSON 文件、JSON 对象或逗号分隔：
`hybrid_mode=search,length=64,moves=2,threshold=12,nn_bias=0,top2=on,beam=3,joint=1`。
默认 `threshold=0`、`nn_bias=0`、`top2=False`；建议执行器单独验证阈值，不宣称默认最优。`nn_bias` 是提案评分先验，未启用 Critic 价值校正。Top-2 是分解动作分布中概率最高的两个完整联合方案。

搜索先比较所有完整提案，再加入全队集火、单人掩护与集火、虫族联合避爆/集火提案；从高分 beam 出发做 1–3 轮坐标优化，每轮检验两名单位各自最优两动作的组合。`moves=0,joint=0` 可只比较输入提案。

既有 `full_team / combat_after_muster / pair_option` 默认保持不变。`Config.race` 默认 `protoss`，保持原位置参数顺序；旧 Schema 1/2 和未包含 race 的 Schema 3 权重仍可加载。

## 人族与虫族策略

- `t_v2:medfix=conflict_only,spreadfix=intercept,fm=on,fm_len=64,fm_moves=2,fm_thr=12`
  - `medfix=off|spread|conflict_only|all`；集中局 conflict_only 只修正两医疗机重复治疗，单医疗机不改；分散局启用完整跟进/防冲突。
  - 就绪地面单位与有效治疗的硬护栏在 C++ 中过滤所有搜索候选，评分再高也不能越过。默认 FM 关闭；`medfix=off,spreadfix=off,fm=off` 为 incumbent 的精确旁路。
- `z_v2:base=hybrid_open,fm=on,fm_len=64,fm_moves=3,fm_thr=4,beam=3`
  - 集中出生用 `hydra` 并优先射杀可合法攻击的爆虫；分散出生用 `CleanZergBase` 防爆分槽和回援。保留 `base=tree1`；`base=incumbent,fm=off` 精确旁路旧 forecast。
  - 就绪刺蛇驻停射程环保护、迫近爆虫例外、爆虫链式溅射和双方全灭惩罚均有独立测试。

## 虫族学习接口

`zerg_rl/` 复用 rl_v3 Schema 3 的两层四头边注意力、单位 Actor GRU、独立 Critic GRU、BC、PPO 和 NumPy 推理，没有复制维护第二套网络。

| 张量 | 神族 | 虫族 |
|---|---|---|
| allies / enemies | `[5,9]` / `[5,12]` | 同形状，前三类改为跳虫/刺蛇/爆虫 |
| self_geometry | `[5,13]` | `[5,16]`，追加己方爆虫、最近敌爆虫溅射余量、刺蛇射程环 |
| ally_edges | `[5,5,5]` | 同形状 |
| enemy_edges | `[5,5,8]` | `[5,5,11]`，追加敌爆虫、溅射余量、刺蛇射程环 |

阵亡/不可见端点置零；不使用当前专家动作标签作为模型输入。原建议、实际执行、下一拍后果独立保留。分片保存专家配置、源码哈希、开局/初态哈希、采样种子和模型哈希。正式面板及其种子/场景拒绝进入训练；BC 按整局 `(sha, seed)` 分组留出。

`--group-baseline [α]`：默认 0，不改变旧 PPO；单独开关表示 α=0.5。相同场景、原生初态、SC2 seed、模型且动作采样 seed 不同的已终局轨迹，使用 leave-one-out 组内胜率：`A=(1-α)*GAE+α*γ^(T-1-t)*(win-mean(other_wins))`。不改变 Critic returns；单例和截断保持原 GAE。

`--terminal-hp-coef c`：默认 0；仅最终 reward 加 `c*clip(ally_ratio-enemy_ratio,-1,1)`。终局血盾全队汇总仅用于训练奖励，不流入 Actor/前推；缺终局汇总时拒绝启用。建议从小系数开始，由执行器验证。

## CLI（示例，未执行训练/对局）

在 RSI-STAR 根目录运行，先设置解释器和短临时目录：

```bash
export TMPDIR=/home/ubuntu/yunpan/RSI-STAR/.tmp_rlv3
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125:/home/ubuntu/yunpan/RSI-STAR
PY=/home/ubuntu/yunpan/RSI-STAR/.venv-coevolution/bin/python
SC2PY=/home/ubuntu/yunpan/RSI-STAR/SMAC_skills/sc2_skill_adapter/.venv/bin/python
R=artifacts/protoss95_glm_20261125/rl_v3
Z=artifacts/tz90_20261129/zerg_rl
$PY -m rl_v3.build_g6
$PY -m rl_v3.test_consistency --unit-only
$PY -m unittest rl_v3.test_hybrid artifacts.tz90_20261129.terran.test_terran_v2 artifacts.tz90_20261129.zerg.test_zerg_v2 artifacts.tz90_20261129.zerg_rl.test_zerg_rl -v
```

执行器采集/训练/评估示例（所有输出目录须为新目录）：

```bash
$SC2PY -m rl_v3.evaluate --mode hybrid --hybrid-cfg 'length=64,moves=2,threshold=12,top2=on' --weights MODEL.npz --episodes 1 --output "$R/runs/hybrid_probe"
$PY -m rl_v3.ppo_train --checkpoint MODEL.pt --shards ROLLOUT_DIR --group-baseline 0.5 --terminal-hp-coef 0.01 --output "$R/runs/next.pt"
$SC2PY -m artifacts.tz90_20261129.zerg_rl.rollout --manifest artifacts/tz90_20261129/manifests/z_dev.json --mode expert --expert 'z_v2:base=hybrid_open,fm=on' --start 0 --count 1 --output "$Z/runs/demo"
$PY -m artifacts.tz90_20261129.zerg_rl.bc_train --shards "$Z/runs/demo" --epochs 1 --device cuda --output "$Z/runs/bc/model.pt"
$SC2PY -m artifacts.tz90_20261129.zerg_rl.rollout --manifest artifacts/tz90_20261129/manifests/z_dev.json --mode full_team --weights "$Z/runs/bc/model.npz" --group-size 2 --start 0 --count 1 --output "$Z/runs/ppo_data"
$PY -m artifacts.tz90_20261129.zerg_rl.ppo_train --checkpoint "$Z/runs/bc/model.pt" --ref-checkpoint "$Z/runs/bc/model.pt" --kl-coef 0.1 --group-baseline 0.5 --terminal-hp-coef 0.01 --shards "$Z/runs/ppo_data" --output "$Z/runs/ppo/model.pt"
$SC2PY -m artifacts.tz90_20261129.zerg_rl.evaluate --manifest artifacts/tz90_20261129/manifests/z_val.json --weights "$Z/runs/ppo/model.npz" --mode hybrid --count 1 --output "$Z/runs/eval"
```

上面采集 `count=1` 仅展示最小入口；BC 留出至少需要两个不同开局，实际专家集规模由执行器安排。`hybrid` / 贪心执行不允许成组采样以冒充随机独立轨迹。CLI 不自动开启循环训练。
