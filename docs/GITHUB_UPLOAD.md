# GitHub 研究快照（2026-12-11）

源目录：`/home/ubuntu/yunpan/RSI-STAR`。按用户要求保留关键研究内容，排除无用 smoke 和运行垃圾；不是完整磁盘备份。

包含研究源码、测试与安装检查脚本、配置、许可证、协议、历史报告与汇总、当前 paper_coev/baselines 有效运行的评估 JSON、能力卡、训练指标和小于 95 MiB 的模型/数据文件。嵌套仓库以普通目录导入，保留原有许可证。

排除游戏安装、Python 环境、缓存、临时目录、smoke 运行产物、逐帧/逐局原始轨迹目录、旧 artifacts 下的二进制模型、历史 JSONL、大部分运行日志和 Git 内部目录。V3 外部基线日志保留用于核对未完成训练。大于等于 95 MiB 的文件另列于 upload_exclusions.json，不进入普通 Git。

纳入 21997 个源文件，合计 707.5 MiB。逐文件 SHA256 见 upload_manifest.json；清单不含发布时增加的本说明、上传清单、排除清单和根 .gitignore。部分历史报告引用的本地轨迹/环境/大模型没有随此快照上传，恢复那些实验需要另行取得相关产物。

阅读最新结果时请同时阅读 [V3 复核](../paper_coev/reviews/20261211_v3_readiness/REVIEW.md)：原 MORNING_REPORT 中 DMAWM 的 400K 完成标记不成立，不能将其 34% 作为等预算最终结果。

研究入口：
- [项目说明](../README.md)
- [目录导航](目录导航.md)
- [最新复核与实验建议](../paper_coev/reviews/20261211_v3_readiness/REVIEW.md)
- [V3 原始报告](../paper_coev/runs/bicoskill_v3_main_s101/MORNING_REPORT.md)

此文件记录快照范围，不代表已经成功推送；实际远端状态须在推送后核验。
