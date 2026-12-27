# SMACv2 第七轮

[报告](../runs/smac_p7/REPORT.md) · [事前方案](../runs/smac_p7/protocol.md) · [详细表](../runs/smac_p7/TABLES.md) · [跨环境分析](../craft_p7/README.md)

从项目根目录独立运行以下命令。第一段仅核对现有证据。第二段会从原始回放重建同名分析文件。两段均不调用 GPT、不启动 SC2、不需要 GPU。跨环境图和详细表见 Craftax 复核入口。

```bash
source paper_coev/smac_p7/env.sh
"$Q" -Bu "$S/audit.py" partial
sha256sum -c "$Z/analysis.sha256"
```

```bash
source paper_coev/smac_p7/env.sh
"$Q" -Bu "$S/score.py"
"$Q" -Bu "$S/strata7.py"
"$Q" -Bu paper_coev/craft_p7/budget7.py "$Z"
"$Q" -Bu paper_coev/craft_p7/replicate7.py smac
"$Q" -Bu paper_coev/craft_p7/cases7.py smac
```

## 实现索引

- [训练种子与两波来敌布局](core.py)、[局部观测修正副本](local_obs.py)、[严格重置](worker.py)、[并行环境](vec.py) 和 [执行与开发评估](play.py)。
- [上层提示、轨迹抽样及接口](coach.py)、[本地特征与通道](features.py)、[全员 PPO](train.py)、[每卡双进程](eight.sh)。
- [训练审计与留出清单](audit.py)、[阶段依赖](finish.sh)、[封存盲测](blind.py) 和 [主比较与事件](score.py)。配对区间与 Craftax 使用 [相同脚本](../craft_p7/paired7.py)。
- 训练中断前的批次行及已保存节点清单在 [first](../runs/smac_p7/logs/first/)。恢复时跳过已提交的检查点，未提交的部分从该轮父节点重新开始。有效步数从每个检查点的 ledger 计算，不累加被丢弃的日志。

执行端只使用局部特征。诊断中的队间距离和共同攻击由评估器离线计算。上层仍可在轮间以团队轨迹做诊断。原目录封存后保留用于复核，新的训练须另建目录并重新分配测试开局。
