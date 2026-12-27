# Craftax-Coop 第七轮

[报告](../runs/craft_coop_p7/REPORT.md) · [事前方案](../runs/craft_coop_p7/protocol.md) · [详细表](../runs/craft_coop_p7/TABLES.md) · [SMACv2](../smac_p7/README.md)

本轮的二进制位依次指战术部署和新能力学习。第六轮的两位是反馈时机，不能混用。

## 在原服务器复核

从仓库根目录运行。第一段核对已冻结文件和训练谱系，不会执行训练或请求模型。

```bash
bash paper_coev/craft_p7/verify.sh partial
sha256sum -c paper_coev/runs/craft_coop_p7/analysis.sha256
```

以下命令从封存轨迹重新生成分析文件，将覆盖同名报表。最后三行需要两个环境均完成评分。统计使用 CPU。

```bash
source paper_coev/craft_p7/env.sh
"$P" -Bu "$V/score7.py"
"$P" -Bu "$V/budget7.py" "$W"
"$P" -Bu "$V/replicate7.py" craft
"$P" -Bu "$V/cases7.py" craft
"$P" -Bu "$V/intent7.py"
"$P" -Bu "$V/tables7.py"
"$P" -Bu "$V/figure7.py"
"$P" -Bu "$V/check7.py"
```

## 实现索引

- [任务及原生动作封装](world4.py)、[几何布局与种子](common4.py)、[起点生成](warm.py) 和 [全员学习](learn7.py)。
- [上层请求和校验](upper7.py)、[轨迹摘要与抽样](evidence4.py)、[生效通道](channels.py)、[技能表达式](programs.py) 和 [统计基线](choices.py)。
- [四卡并行](four.sh)、[队列依赖](queue7.py)、[每轮训练](train7.py)、[提出方案](coach7.py)、[训练审计](verify7.py)、[封存与测试](finish.sh)。
- [冻结部署变体](panels4.py)、[留出回放](eval7.py)、[原生事件一致性](records.py)、[主要分析](score7.py) 和 [双向配对区间](paired7.py)。补充的复算、案例和可视化脚本不参与训练、测试或模型选择。

本目录脚本使用固定的运行目录。已封存数据用于重放和复核。新的训练需要独立目录、独立测试布局、相同环境依赖与独立调用账本。原始请求和响应保存在每队的 `calls/<节点>/try_00/`，生效前的校验结果在 `plans/`，实际采用内容在对应检查点的 `bank` 和 `tactics`。每个合格回复只处理一次。不同路径可引用相同的历史调用。
