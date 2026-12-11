# G-8：探索奖励、采集与 BC 接口补丁

仅修改 `rl_v4/`，未启动 SC2 或 GPU。CPU 合成数据优化用于接口验收，不是新训练成绩。完整日志及 66 个受保护文件的前后哈希见 `g8_logs/`；通过后生成 [DELIVERY_G8.json](DELIVERY_G8.json)。原 46 项测试与历史 G-7 回执保持原样。

## 五项改动

| 项目 | 新行为 |
| --- | --- |
| RND | 默认 `error / sqrt(EMA(error²)+1e-8)` 后截至 `[0, rnd_clip]`；`--rnd-decay 0.8`，`--rnd-lr` 默认沿用主 `--lr`。支持 `--rnd-normalizer-mode centered`。 |
| MI | 独立 `--mi-lr 0.001`、`--mi-steps 8`（每 PPO epoch），128 段随机小批；报告更新前后 loss、accuracy、bonus，以及 Actor/Critic 的各 z 嵌入范数。 |
| 奖励沙盒 | `ctx['latent_z']` 可按 z 分槽；K=0 为 -1。全局单局 L1 上限跨 z 共用，报告按 z 的累计绝对辅助奖励。 |
| 采集与回放 | 两族 training/evaluation 入口不导入 Torch；只保存清单路径/哈希及所用索引，源码指纹按进程缓存；K=0 默认回放阈值 2e-5，K>0 为 1e-6 且不能放宽。 |
| BC | 新增 `bc_filtered.py`，支持胜局筛选、非胜局权重和公开开局格权重；先分组留出、后过滤训练集，验证集始终完整且不加权。 |

RND 加载旧检查点缺失的 `normalizer.second_moment` 时，以 `variance + mean²` 迁移，严格检查非有限值及负方差。新 CLI 配置决定当前模式、衰减和学习率，报告保留旧配置与迁移标记。恢复优化器后显式应用指定学习率。精确延续旧归一化需传 `--rnd-normalizer-mode centered --rnd-decay 0.99 --rnd-lr OLD_LR`。RMS 不再因历史均值过高把正误差截为零；预测误差本身学到零时，探索奖励仍应为零。

MI 的 `mi_bonus_mean` / `mi_bonus_mean_frozen` 是本代 PPO 实际使用的固定奖励均值；`mi_*_before/after` 是每 epoch 判别器更新前后的诊断，不回写本代 GAE。所有辅助奖励只影响训练，分片原始终局奖励和评估胜率不变。关闭辅助项时不构建对应网络。

## CLI 接棒

在 `artifacts/protoss95_glm_20261125/` 下执行。以下采集和训练示例保留 `--dry-run`；本工单只执行验收命令。实际采集使用安装了 SC2 依赖的解释器，PPO/BC 使用安装了 Torch 的训练解释器；不再需要 L-8 的伪 Torch 模块补丁。

```bash
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/home/ubuntu/yunpan/RSI-STAR/.tmp_rlv4
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# 完整 CPU 验收；不运行原 test_rlv4 主入口，以保护旧回执。
python -m rl_v4.test_g8

# MODEL.npz 须为采集前冻结的权重；DEV.json 须为未封存开发清单。
python -m rl_v4.rollout --race zerg --weights MODEL.npz --manifest DEV.json \
  --start 0 --count 4 --group-size 4 --latent-policy round_robin \
  --purpose training --output rl_v4/runs/g8_collect --dry-run

# K>=2 且至少两个 z 有受控轨迹时方可启用 MI。
# 下面同时打开两项只演示接口；实验应先分别消融，不默认混合。
python -m rl_v4.ppo_train --race zerg --checkpoint MODEL.pt --shards COLLECTION \
  --rnd-coef 0.02 --rnd-lr 0.00005 --rnd-decay 0.8 --rnd-normalizer-mode rms \
  --mi-coef 0.05 --mi-lr 0.001 --mi-steps 8 \
  --epochs 2 --lr 0.00005 --device cpu \
  --output rl_v4/runs/g8_next/model.pt --dry-run

# 仅胜局 BC；专家轨迹必须完整，exec==base、动作合法且未被学习策略接管。
python -m rl_v4.bc_filtered --race zerg \
  --shards ../tz90_20261129/zerg_rl/runs/demo_4k \
  --init-checkpoint ../tz90_20261129/zerg_rl/runs/bc_s3_h128/model_best.pt \
  --wins-only --epochs 3 --output rl_v4/runs/g8_bc/model.pt --dry-run

# 胜负权重与开局格权重相乘；与 --wins-only 互斥。
python -m rl_v4.bc_filtered --race protoss \
  --gdemo-root data_g_demo/nat --gdemo-root data_g_demo/hard \
  --loss-weight 0.25 --cell-weight-json rl_v4/cells.json \
  --output rl_v4/runs/g8_weighted_bc/model.pt --dry-run
```

`MODEL`、`COLLECTION`、`DEV.json` 是占位符。同一代 `.pt/.npz` 与分片行为权重必须匹配；`--init-checkpoint` 扩展潜变量后需重新采样，不能拿扩展前的分片直接 PPO。`--replay-tol` 同时限制有效拍联合 log-prob 与 Critic 的最大绝对误差；显式设置可收紧 K>0，不能超过 1e-6。

`manifest_ref.json` 在每个采集输出根目录保存一次：源清单绝对路径、源文件字节哈希 `file_sha256`、清单语义哈希 `manifest_sha256`、`positions` 与精简的 `sampled_openings`。逐局 metadata 引用此文件并保留本局身份，不复制完整源清单。源码哈希每进程/策略配置缓存，逐局仅核对文件大小、mtime/ctime 等状态；过程中源码发生变化立即拒绝，需以新进程重新采集。正式面板仍按路径及场景/种子拒绝，补充封存 `sh2`。

## BC 数据与权重

`--wins-only` 等价于训练中非胜局权重为零，`--loss-weight 0.25` 保留非胜局但降权。不把败局称为坏动作集合：败局也可包含正确动作，筛选的收益需要独立整局评估。导出为 K=0 Schema-3 `.pt/.npz`，支持旧神族及虫族推理器加载；初始化检查点必须同族 K=0。

开局格 JSON 格式如下（自行保存为 `rl_v4/cells.json`）：

```json
{"version": 1, "race": "protoss", "default": 1.0,
 "cells": {"compact|has_colossus": 2.0, "spread|has_colossus": 2.0}}
```

虫族名称改为 `has_baneling` / `no_baneling`；神族为 `has_colossus` / `no_colossus`。`spread` 定义为第 0 拍五名存活友军中最大两两中心距 **>6**，否则 `compact`。这是公开几何划分，不声称等于生成器隐藏的开局类别。没有完整第 0 拍或夹杂控制接管的片段会拒绝，不能把残局误作开局。未列出的格使用 `default`。

目标是按权重计算存活单位动作 NLL，再除以固定的训练集平均局权重；不按每个小批自身权重重新归一化，避免 batch_size=1 时权重失效。按开局身份分组先留出，之后才删零权训练局；验证保留所有胜负、不加权，按验证 NLL（同分再用联合动作准确率）保存最佳快照。报告保留源 SHA、各格/胜负选择与验证身份。不得将正式面板或评估分片转入训练。

## Round 2 奖励字段

完整 34/46 维索引表见 [README_G7.md](README_G7.md) 末尾，与 `public_geometry.feature_index(race)` 一一对应。以下仅是语法示例，不是通过验证的战术奖励：

```python
def reward(ctx):
    if ctx['latent_z'] == 3:
        return 0.0
    if ctx['latent_z'] == 0:
        change = ctx['next_relative_features'][0] - ctx['relative_features'][0]
        return clip(change, -0.01, 0.01)
    return 0.0
```

保存后通过 `--reward-hook rl_v4/rewards/example.py:reward --reward-cap 0.25` 使用。AST 限制不变，不能 import/open/exec/访问属性/循环/读取隐藏字段。`reward_hook_abs_sum_by_z` 是本代各局已封顶奖励按 z 相加；不是每个 z 各有 0.25，也不是胜率。z=3 返回零只代表不接受这条 LLM 辅助奖励；共享网络和已开启的 RND/MI 仍会影响它。

## 下一执行器应保留的证据边界

- 新 RMS 与旧 centered 是不同处理。修补后只跑种子 202，不能称为旧 101 的严格复验；跨种子主比较应使用一致版本和配置。
- L-8 的 z 动作分歧很低，行为描述符也很接近，但不完全相同；MI 可分不等于战术有效，应同时看独立整局与留出路由。
- 已测试路由器未获益，不能推出所有公开历史都不可路由。前推误差与搜索乐观偏差相符，也不能据此终结所有校准或受约束的搜索方法。
- 胜局 BC、分格加权、RND 修复与 MI 多步更新都是待独立比较的改动。本交付不声称已经提高胜率或发现新技能。
