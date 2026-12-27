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

## 第三批　运行环境恢复

基于 baselines/repos/smacv2 的 577ab5a2cff2391f8df582da5731ea9cd6adf3c6 补齐原快照遗漏的 smacv2/env 源文件和仓库内地图，保留上游 LICENSE。见 [运行清单](20261227-runtime.sha256)。原先生成的包全集可能包含继承环境的多份版本，以 bicoskill-env 目录的 *-active.txt 为实际解释器优先解析的包版本参考，包含平台相关包，不能直接视作跨平台安装命令。

1. 在 Linux 保留路径 /home/ubuntu/yunpan/RSI-STAR 或建立对应软链接。另装 StarCraft II Linux 4.10 Base75689 到 StarCraftII，程序使用 baselines/repos/smacv2/smacv2/env/starcraft2/maps/SMAC_Maps 中的地图。游戏本体不在仓库内。
2. 新建 baselines/.venv-marl，原运行 Python 3.11.16，Torch 2.6.0+cu124、NumPy 1.26.4、protobuf 3.20.3、PySC2 4.0.0，确保解释器可导入根目录、baselines/repos/smacv2 及 pysc2。旧配置通过 research_sources.pth 引入了额外 .conda 包。优先把活动依赖装到同一解释器。
3. Craft 使用 paper_coev/craft_coop/.venv，Python 3.11.15、JAX 0.4.35。重建 CUDA 库和 cuda_nvcc，注意 craft_coop/env.sh 中 LD_LIBRARY_PATH 依赖 /home/ubuntu/yunpan/miniconda3/envs/competition。核实版本后创建 paper_coev/.tmp、paper_coev/.cache、paper_coev/craft_coop/tmp 和 paper_coev/craft_coop/cache。新环境如调整了路径或脚本，保留封存原件并单独记录改动。
4. 无 GPU 可先用 NumPy 复算主表和交换结果。上述恢复说明按原机核对，尚未实际在另一台主机从零部署。

## 第四批　原始主实验末态

[extra 清单](20261227-extra.sha256) 追加 P9 神族六组末态权重、早期 SMAC P6、P7、P8 和 P10、P11 匹配到的留出 JSON。P10、P11 原始局部状态 NPZ、完整中间模型和调用系统日志未包含。涉及这些文件的全链审计需另取原件。P9 中给出配对表、起点和末态及二轮 112/open2 权重，不依赖 P10 或 P11。

## 第五批　交叉实验与早期 Craft 逐局证据

- [P9 交叉协议](../paper_coev/p9_exchange/PROTOCOL.md)及 [Craft 结果](../paper_coev/runs/p9_exchange/craft/REPORT.md)。从仓库根目录运行 python3 paper_coev/p9_exchange/score.py craft --recheck 可复算配对表。
- [Craft P5 到 P7 的逐局矩阵](../paper_coev/reviews/20261227_recovery/README.md)按原始索引保存，含同一轨迹在不同别名下的引用。全量状态与动作未打包。

## P9 交叉交换完整归档

[研究结论](../paper_coev/runs/p9_exchange/REPORT.md) · [配对结果图](../paper_coev/runs/p9_exchange/results.pdf) · [代码和复算](../paper_coev/p9_exchange/README.md) · [新增清单](20261227-exchange.sha256) · [局势和探索提示草案](../paper_coev/p9_exchange/next_smac/README.md)

两环境 60 个新分支的终态、60 个复用分支的原权重、全部 104,064 局配对结果和每条轨迹留存。使用库内 P9 原提案和同轮原始预算。复算不需要密钥。实验之后才编写的 SMAC 候选提示与局势只做过离线检查。没有将它们用于选择实验结果。

在干净仓库根目录核对 12 月 27 日各批清单和最终配对表。

    sha256sum -c --quiet docs/20261227-*.sha256
    OPENBLAS_NUM_THREADS=1 python3 paper_coev/p9_exchange/score.py craft --recheck
    OPENBLAS_NUM_THREADS=1 python3 paper_coev/p9_exchange/score.py smac --recheck
    OPENBLAS_NUM_THREADS=1 python3 paper_coev/p9_exchange/analysis/verify.py

完整安装还需要游戏和对应环境。原服务器的缓存、系统日志、账号和认证文件不在仓库内。各批次哈希对应本次快照，历史清单继续反映原日期的内容。
