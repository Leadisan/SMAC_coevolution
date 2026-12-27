# SMACv2 · 第六轮小试

[报告](../runs/smac_p6/REPORT.md) · [事前方案](../runs/smac_p6/protocol.md)

从仓库根目录执行。脚本绑定当前服务器的 Python、SC2、代理、四张 GPU 和三个 V15-G 的历史检查点。完整实验已经结束，原始目录用于复核。复核已有结果无需启动 SC2、调用模型或重新训练。

```bash
source paper_coev/smac_p6/env.sh
"$Q" -Bu "$S/audit.py" partial
for f in base ask train analysis replay vanguard; do sha256sum -c "$Z/$f.sha256"; done
```

以下程序根据已锁定的轨迹重新生成汇总文件。

```bash
"$Q" -Bu "$S/score.py"
"$Q" -Bu "$S/recheck.py" score
"$Q" -Bu "$S/vanguard.py" score
python3 paper_coev/craft_p6/budget6.py "$Z"
```

## 实验路径

- [core.py](core.py) 决定种子、面板、检查点和共享前缀。[play.py](play.py) 调用本地 SMACv2 工作进程，按实际双方有序状态哈希配对。
- [coach.py](coach.py) 提取已可见轮次的开发统计、阶段性轨迹与已有库，生成严格结构化请求。[features.py](features.py) 解释只读表达式，不能执行模型提供的任意代码。每队调用树为 1 + 2 + 4。
- [train.py](train.py) 执行全员 PPO、局部技能附加输出、训练信用、合法动作与更新前概率复核。[audit.py](audit.py) 核对证据重建、调用、模型谱系、原生步和开发配对，之后 [blind.py](blind.py) 只读取封存模型。
- [transfer.py](transfer.py) 重放异队原样程序并重新训练，和 train.py 的训练体仅在模型与方案路径处不同。[recheck.py](recheck.py) 同时测试冻结的全技能附加输出关闭。
- [vanguard.py](vanguard.py) 在原始主面板出结果后，独立提出新的冻结部署诊断。[初始检查版本](vanguard_initial.py) 仅用于保留中断时的证据。

新复现实验应使用独立副本和独立输出根目录，在新目录重新生成完整性清单，禁止复用旧的退出标志、计划或模型。先执行 four.sh play，同时启动 ask.sh 和 four.sh train，成功后运行 finish.sh。补充运行分别使用 additional.sh 与 test_vanguard.sh。外部服务回答与 SMAC 快速重置有随机性，同一配置无法保证训练结果逐位相同。
