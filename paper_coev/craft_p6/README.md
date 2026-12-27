# Craftax-Coop · 第六轮

[本轮结果](../runs/craft_coop_p6/REPORT.md) · [事前方案](../runs/craft_coop_p6/protocol.md) · [SMACv2 小试](../runs/smac_p6/REPORT.md)

## 复核

从项目根目录运行。第一组命令核对已存在的请求、原始轨迹、训练谱系与代码清单，不调用模型、不启动 GPU。第二组按已锁定测试轨迹重新生成同名分析表和图。

```bash
bash paper_coev/craft_p6/verify.sh partial
source paper_coev/craft_p6/env.sh
for f in warm before analysis; do sha256sum -c "$W/$f.sha256"; done
```

```bash
"$P" -Bu "$V/score6.py"
"$P" -Bu "$V/mechanism6.py"
"$P" -Bu "$V/budget6.py" "$W" paper_coev/runs/smac_p6
"$P" -Bu "$V/tables6.py"
"$P" -Bu "$V/figure6.py"
```

## 运行结构

- [common4.py](common4.py) 的 split 从旧轮训练池中排除第五轮实际用过的布局编号，再划分本轮的训练、探测、开发与留出。confirm 预留面板未用于本轮推断。warm.py 每个种子训练 32 批，保存第 18 与 32 批。common4.py 的 key、jobs 和 replay_source 定义分支与供体。
- [world4.py](world4.py) 使用 MA-Craftax 的 craftax_step，定制开局、18 步任务和动作可用性。[learn4.py](learn4.py) 的 net、base_reward、batch 定义状态相关的带符号动作特征系数、共同基础奖励以及训练步。[train4.py](train4.py) 训练所有角色，DIAG 为空列表。
- [queue6.py](queue6.py) 在四卡上调度依赖和异步请求。[upper4.py](upper4.py) 提供冻结提示和结构化计划校验。[evidence4.py](evidence4.py) 指定可见轮次、供体与实际输入。[programs.py](programs.py) 只解释有限数值表达式。[choices.py](choices.py) 还包含无模型的统计基线。
- [verify6.py](verify6.py) 逐条验证模型请求、响应、执行谱系、训练预算，锁定部署清单。[eval4.py](eval4.py) 逐个评测冻结模型，遇到相同部署用同一条轨迹作为别名。逐局状态与动作存于 held/<队伍>/<面板>/，先查 index.json 获取实际文件和哈希。[records.py](records.py) 复核动作与资源变化。
- [score6.py](score6.py) 进行配对统计。[replay6.py](replay6.py) 在共同的起点开发轨迹上使用原始 JAX 决策代码做动作与附加分值比较，独立于盲测统计。

复跑训练要使用独立输出副本、清单与全新起点，避免覆盖已有证据。原运行顺序为 common4.py 划分、四卡 warm.py、run.sh、finish.sh。服务调用框架使用本机已配置的 Codex CLI 与代理，采样参数按原 CLI 默认。相同历史共享实际决策和训练，不保证另一次在线调用逐字复现。

[第三轮补充](../runs/craft_coop_p6/diagnostic.md) 由 gates.sh 实施，gates6.py 核对重复配置与主实验逐步状态及动作完全一致。[mechanism6.py](mechanism6.py) 根据翻转局失败方的状态进行互斥分类，并汇总共同开发轨迹上的动作和附加分值相似性。
