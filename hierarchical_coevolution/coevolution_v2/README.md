# 能力反馈协同演化：2026-11-17 启动实现

本目录承接用户提供的四轮方案，首先验收新底层训练链路，再启动第一轮候选试训。它**尚不是完整四轮方法实现**。历史 `lower_learning`、规则技能、既有实验结果不改动。

## 已实现的范围

- 原生 SC2 4.10、SMACv2 `protoss_5_vs_5`，8 loops/联合环境步。
- 共享 GRU actor（64 隐单元）和集中式 MLP critic，以完整技能序列反向传播的 clipped PPO；独立的最小 R-MAPPO 风格实现，未复现官方 MAPPO 性能。
- Actor 接收局部观察、团队合法可见的目标与保护单位消息、角色和三维目标编码。全局状态只送 critic。三个目标对应不同的撤离／掩护优化侧重，尚未扩展任务类型。
- 保留原规则前后缀；每局至多调用一次 8 步神经选项。所有规则步和未完成局的步数计入预算。训练回报只覆盖选项内，尚未处理续战信用。
- 选项、对局开始和单位死亡时重置循环状态；训练 rollout 边界也显式重置并记录，评价不插入这种人为边界。每批训练前核对旧 log-prob/value 与采样值一致。
- 三个候选分别与相同目标编码、相同初始化和场景的零辅助奖励控制比较。此处共 18 个训练运行（3 种子 × 3 候选 × 2），**不是完整方法／固定上层／普通交替更新三个方法组**。
- 使用可观察局部谓词生成启动与终止标签，目标消失记 unknown，不算击杀；超时不是成功。深度上限 4、剪枝、低支持／低置信叶节点输出 unknown。树当前仅用于诊断，没有用于动作选择，也没有交接条件学习。
- 本地 Qwen3-8B 输出部署接口计划与三个改进候选，严格拒绝不合约的响应。可以创建 LoRA adapter，但 **初始 adapter 未训练**；当前没有 DPO 更新器，也没有自动调用阶段计划的运行器。固定选项链与计划接口对应，但不等于已经执行了 LLM 计划。

## 两级预算

| 阶段 | 来源 | 每候选／控制／种子 | 完整训练总步数 | 开发评价 |
|---|---|---:|---:|---:|
| 链路验收 smoke | 明确标注的人工候选 | 512 | 9,216 | 19 策略 × 4 场景 = 76 局 |
| 首轮 screen | 本地 8B 实际候选 | 50,000 | 900,000 | 19 策略 × 32 场景 = 608 局 |

二者使用不同、与已记录历史不重叠的场景。短预算结果只用于验证工程链路，不用于选择最优候选；screen 的开发集可用于候选判断。预生成的 300 个最终测试场景不被本运行器调用。每轮 200k 扩训、四轮迭代、三个方法组、上层偏好训练、独立最终测试仍待实现，不能仅凭配置项视为完成。

## 运行与产物

在 RSI-STAR 根目录，用现有仿真解释器启动 `study.py`，学习器子进程使用新增 `.venv-coevolution`。新环境通过 `--system-site-packages` 复用已有 PyTorch，新增依赖仅安装在新环境，依赖锁见 `artifacts/coevolution_v2_inputs_20261117/python_freeze.txt`。

```bash
SIM_PY=SMAC_skills/sc2_skill_adapter/.venv/bin/python
TRAIN_PY=.venv-coevolution/bin/python
$TRAIN_PY -m unittest hierarchical_coevolution.coevolution_v2.test_pilot -v
# 首轮 screen 由 experiment_tools/launch_coevolution_v2.py 在先决条件通过后启动。
```

每个研究目录包含冻结协议、源文件快照、历史排重后的清单、每批 rollout、真实 checkpoint、NumPy 权重、参数变化与概率一致性记录、完整对局和 replay。`result.json` 仅在全部运行完成后生成；`independent_audit.json` 独立重算步数、更新链、胜负与初态配对。半写训练目录拒绝自动覆盖/续跑。

研究保留全部失败候选，无自动替换已有技能库。上层更新需先构造固定底层下、有独立执行证据的状态—能力—计划偏好；不会以几条人工标签或短 smoke 胜负冒充上层协同学习。

## 备份

原目录完整备份在 `/home/ubuntu/yunpan/backups/RSI-STAR_20261117T172349/RSI-STAR`。同级 `backup_status.json` 和 `manifest.json` 给出校验：57,078 个文件/链接、12,721,616,723 字节、零差异。符号链接原样保存，链接指向的外部目标没有额外复制；已有虚拟环境保留原路径，恢复时应恢复到原位置，不把备份视为可搬迁环境。

资料：[Qwen3-8B 模型卡](https://huggingface.co/Qwen/Qwen3-8B)、[PEFT LoRA](https://huggingface.co/docs/peft/main/package_reference/lora)、[官方 MAPPO 实现](https://github.com/marlbenchmark/on-policy)。
