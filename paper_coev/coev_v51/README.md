# BiCoSkill V5.1 · 冻结权重的 1A 与 1B

目标是在同一批新开发开局上，把专精路由、集结版本和后继策略的作用分开估计。共 10 个组合，每组 120 局。只使用已有的 7 份 P3 权重做 CPU 推理，无新增训练、模型提案或盲测。见 [P3 复核与研究决策](../reviews/20261213_v51_readiness/REVIEW.md) 和 [预检清单](../reviews/20261213_v51_readiness/preflight.json)。

## 先离线检查

在 RSI-STAR 根目录运行。默认入口读取并校验权重、输入文件、已有面板和环境依赖，构造 10 个执行器，将 JSON 输出到终端。它不会创建实验目录或启动 SC2。测试使用合成观测、内存环境及真实冻结权重的 CPU 前向传播。

```bash
cd /home/ubuntu/yunpan/RSI-STAR
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
baselines/.venv-marl/bin/python -B -m paper_coev.coev_v51.run_1ab
baselines/.venv-marl/bin/python -B -m unittest -v paper_coev.coev_v51.test_parity paper_coev.coev_v51.test_1ab
```

## 以后实跑时使用

**以下命令将启动本地 SC2。** 同一时间运行一个实例，使用 16 个 worker，各组顺序执行，共 1,200 局。使用上面的工作目录和环境变量。依赖本机回环端口和已安装的 SC2 4.10。当前只做了离线验证。

```bash
baselines/.venv-marl/bin/python -B -u -m paper_coev.coev_v51.run_1ab --execute
```

- 新目录为 `paper_coev/runs/bicoskill_v51_1ab_s1510/`。若目录已存在，`--execute` 拒绝覆盖。开始第一局前保存 `protocol.json` 与 `dev_panel.json`。
- 若在两组之间停下，用 `--resume` 替换 `--execute`。程序核验此前各组回执，再启动剩余组。组内中断时会保留原生流水并停止，不能直接用残缺组续跑或当作败局。
- 全部完成后，用以下只读命令检查封存结果。它不会启动 SC2、加载推理权重或补写缺失的产物。

```bash
baselines/.venv-marl/bin/python -B -m paper_coev.coev_v51.run_1ab --verify
```

`evals/` 存逐局遥测，`native/` 存各组各 worker 的步账和错误日志，`receipts/` 存退出码与摘要。只有十组配对、实际调度、原生步和来源都匹配后才生成 `summary.json`、`REPORT.md` 与 `complete.json`。新结果均用于开发。禁止将本面板当成后续选出的计划的独立测试。

## 实验定义

| 组名 | 集结 | 后继 |
|---|---|---|
| `A_off_G`、`A_R2_G`、`A_R3_G` | 关闭、F11 R2、F11 R3 | 全部用 F11 R2 |
| `A_off_S`、`A_R2_S`、`A_R3_S` | 同上 | 符合专精条件时用 F11 R3，其余用 F11 R2 |
| `B_F00_off`、`B_F00_on` | 关闭、共享 R1 | F00 R3 |
| `B_F10_off`、`B_F10_on` | 关闭、共享 R1 | F10 R3 |

- 使用 `model_final.pt`。F11 R2 叫通用槽，指默认接管位置，R2 与 R3 的训练课程都偏向特定阵容。S 的开局条件为近战数量不足 3，或至少有 1 个稀有单位。S 组实际调用次数单列。A 的关闭集结加专精、B 的 F00 开与 F10 关对应三个原终局方案。
- [执行器](run_1ab.py)在默认自然分布、神族 5v5、固定种子 15100000 下取前 120 个开局。检查生成摘要、历史面板的可用编号、种子和双方完整重置配置，遇到冲突即停。未穷举历史训练所见的所有状态。名义起点仅作预检。部署只看合法首帧观测。分散布局且到裁剪集结点的最大距离落在闭区间 [7, 12] 才允许集结。保留 P3 的提前交接条件，交接时清零后继 GRU 和上一动作。
- 每组都独立执行。逐局核验严格重启、开局身份与初态哈希、实际距离、动作及集结前缀哈希、集结步数与终止原因、生命与护盾损耗、交接时刻、接管权重和胜负。相同集结权重跨后继必须有相同前缀与局部结果。相同实际权重序列必须有相同动作、局长和胜负。段记录变化可能只来自权重变化。所有原生步只计入 `dev_eval`。
- [分析程序](analysis.py)按目标减参照计算救回、丢掉、胜率差和双侧精确 McNemar 检验。以全部 120 个开局为主。按首帧条件另报可集结、可路由到专精和二者交集三个重叠子集，不按局部成功筛选。交互项按同一开局的四个胜负一起算，再按开局重采样 50,000 次。无样本或经验差值恒定时不报区间。结果均属单次训练的探索性估计，原始 p 值未经多重校正。

## 看报告时先看三项

1. `route_off` 单独检验终局关闭集结时，启用专精相对固定 R2 通用槽的收益。与 `F11G_minus_F10` 相加，逐局等于 `F11_minus_F10`。
2. `version_S − version_G` 比较集结由 R2 换成 R3 的效果是否随路由变化。同时看 `R2_S` 和 `R3_S` 对关闭集结的收益。旧版优于新版仍可能两版都不值得部署。
3. `regroup_F10 − regroup_F00` 检验同一个 R1 集结对两种后继的收益是否不同。全程关闭集结时换后继的收益为 `successor_off`。从它减去 `regroup_F00`，逐局等于 `F10_minus_F00`。

这两条分解只描述当前开发面板的冻结方案。训练预算、课程与随机性需要重新分叉训练才可分离。
