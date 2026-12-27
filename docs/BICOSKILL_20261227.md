# BiCoSkill 研究备份　2026-12-27

基于 12 月 11 日的快照追加。原服务器项目目录为 /home/ubuntu/yunpan/RSI-STAR。保留前期文件和历史提交。覆盖范围是研究代码、关键证据和复现资料，未包含游戏安装、虚拟环境、账号或凭据、临时文件、全部模型和早期逐帧原始数据。

- [论文讨论稿](../paper_coev/reviews/20261227_bicoskill/BiCoSkill.md) · [逐局复核与实验交换清单](../paper_coev/reviews/20261227_bicoskill/README.md)
- [P9 论文主表](../paper_coev/runs/bicoskill_p9/REPORT.md) · [原协议](../paper_coev/runs/bicoskill_p9/PROTOCOL.md) · [统一代码](../paper_coev/p9/README.md)
- [Craft P5](../paper_coev/runs/craft_coop_p5/REPORT.md) · [P6](../paper_coev/runs/craft_coop_p6/REPORT.md) · [P7](../paper_coev/runs/craft_coop_p7/REPORT.md) · [P8 复核](../paper_coev/reviews/20261224_p8_smac/REPORT.md)
- [SMAC P10](../paper_coev/runs/bicoskill_p10/REPORT.md) · [P11](../paper_coev/runs/bicoskill_p11/REPORT.md) · [P12](../paper_coev/runs/smac_p12/REPORT.md)
- [12 月 21 日周报](../weekly_report_曹梓豪_20261221.md) · [历史初稿](../paper_coev/manuscript/paper.md)

安装 NumPy 后，在仓库根目录执行下列只读检查。第一条核对本次核心清单，第二条复算 P9 配对主表及多重比较校正区间。其他报告包含到历史本地大型文件的链接，部分文件不随本快照分发。

    sha256sum -c --quiet docs/20261227-core.sha256
    OPENBLAS_NUM_THREADS=1 python3 paper_coev/runs/bicoskill_p9/recheck.py

研究工作利用本地的 SMACv2、StarCraft II 和 MA-Craftax。后者从 e1d94376eb1354342d3066849b7e045838419a50 工作树复制源码及许可证。环境包版本见 [bicoskill-env](bicoskill-env/)，仅记录版本。重建时检查 CUDA、SC2 路径和本地 worker 中的绝对路径。历史提案保存了可执行程序、部分输入输出和评估记录。不需要重发 LLM 请求来复核主表。新运行请另建结果目录。

本次备份分批提交，核心文件对照 [core](20261227-core.sha256)。后续批次以各自清单和提交为准。保留失败和无显著增益的结果。

## 第二批　交叉交换恢复材料

[restore 清单](20261227-restore.sha256) 包含三个 SMAC 预训练底座、P9 首轮与第二轮 112/open2 的分支权重、Craft 训练与开发状态、两环境的 P9 留出轨迹和 P12 双波留出记录。配合第一批代码和提案，可复查逐局统计及待交换的 30 支队伍。通过下列命令复核，脚本将向复核子目录写出派生 CSV/JSON，请在工作副本执行。

    sha256sum -c --quiet docs/20261227-restore.sha256
    python3 paper_coev/reviews/20261227_bicoskill/evidence.py
    python3 paper_coev/reviews/20261227_bicoskill/prepare_exchange.py
