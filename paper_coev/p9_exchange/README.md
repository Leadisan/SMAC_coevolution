# P9 交叉交换实验

[事前协议](PROTOCOL.md) · [Craftax-Coop](../runs/p9_exchange/craft/REPORT.md) · [SMACv2](../runs/p9_exchange/smac/REPORT.md) · [跨环境分析](../runs/p9_exchange/REPORT.md) · [结果图](../runs/p9_exchange/results.pdf) · [下一步局势与提示词](next_smac/README.md)

第一个字母是战术 T 的来源，第二个是新需求 D 的来源。F 读更新后的执行证据，O 只读起点。两类来源均有旧库、历史计划和完整程序权限。原 P9 的 10、01 是禁用一项更新能力的消融。本实验的 FO、OF 仍保留两项更新能力。主实验三轮，交换实验固定两轮。只比较同一实验的共同开局。

## 从备份复查

在仓库根目录执行。前两项只需要 Python 和 NumPy，复算配对胜数及区间。第三项从原始配对轨迹另算终局及交互步数，并核对两种新分支的权重。原始程序在计算训练结果时也会检查哈希、训练步数、父节点、输入及配对开局。

    export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
    python3 paper_coev/p9_exchange/score.py craft --recheck
    python3 paper_coev/p9_exchange/score.py smac --recheck
    python3 paper_coev/p9_exchange/analysis/verify.py

进一步核对版本，见 [历史材料与恢复说明](../../docs/BICOSKILL_20261227.md)。在已复原的环境中，check 不生成权重或启动游戏。执行前建立临时目录，保留原始 P9 和交换实验的输出副本。

    mkdir -p paper_coev/.tmp paper_coev/.cache paper_coev/craft_coop/tmp paper_coev/craft_coop/cache
    sha256sum -c --quiet paper_coev/runs/p9_exchange/train.sha256 paper_coev/runs/p9_exchange/score.sha256
    bash paper_coev/p9_exchange/craft/run.sh check 0 1
    bash paper_coev/p9_exchange/smac/run.sh check 0 1

## 重跑说明

launch.sh 在四张卡各开一条 Craft 通道，另将 9 条 SMAC 通道轮转分配到四张卡，每条运行 8 个原生环境。两环境分别在所有训练完成后进入四组盲测、配对评分和复算。不会调用语言模型。空目录从两个环境的首轮模型分叉。已有训练和测试记录时会校验复用。请在独立工作副本重跑，避免旧日志与重试混在一起。要从零复现实验时，新的 runs/p9_exchange 只带入 PROTOCOL.md、train.sha256、score.sha256，另建 logs 子目录，保留 runs/bicoskill_p9 和依赖文件。

    bash paper_coev/p9_exchange/launch.sh

## 离线分析

- [提案重合度](diagnostics/README.md)用归档 PPO1 全部 9,216 个联合步，旧观测上检查程序是否能区分动作。
- [动作影响](analysis/action_effect.py)只取能按顺序复原循环状态的首个并行批次前缀。用各自训练种子的旧输入评估四份冻结网络。切换的输出值不能替代实际对局。
- [复算行为分组](analysis/handoffs.py)保存同开局动作事件分组与轮流去掉一个微调种子的敏感性检查，仅读取完结结果。事件分组不用于选择训练方案。
- [作图](analysis/figure.py)从两份 summary.csv 和 contrasts.csv 输出论文图，依赖 Matplotlib 和 Noto CJK 字体。原机可执行 MPLCONFIGDIR=paper_coev/.cache/mpl paper_coev/craft_coop/.venv/bin/python paper_coev/p9_exchange/analysis/figure.py。
- [后续设计](next_smac/README.md)不属于本轮干预。生成局势规格、复核示例提示词均不需要账号或新环境交互。
