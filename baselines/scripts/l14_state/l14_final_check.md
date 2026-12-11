## 终局安全核查回执

| 项 | 结果 |
|---|---|
| SC2_x64 进程（全机） | 0 |
| GPU 计算进程（全机） | 0 |
| 本工单残留进程（看门狗/驱动） | 0 |
| BASELINE_LOCK.json 文件哈希相对开工 | **变了** |
| repos HEAD 与 patch 哈希对照 BASELINE_LOCK.json（含 smacv2 577ab5a2） | 全部一致 |
| launch_baseline.py / resource_gate.py / ood_benchmark.py / common.py 相对开工 | 未变 |
| 66 个受保护源码（对照 rl_v4/g11_logs/protected_sources.json） | 全部未变 |
| 根盘 / 可用 | 5.54 GB（熔断线 1.5 GB） |
| 数据盘可用 | 192.3 GB（熔断线 40 GB） |
| 看门狗事件记录（scripts/l14_state/INCIDENTS.jsonl） | 1 条（ARM_STOP）；ARM_STOP 为误报：日志扫描命中收尾步骤自身日志里报告表头的字面量「NaN 指标」；该分支只处理 rollout / ppo_train 进程，本工单没有此类进程，没有 STOP 标记，未终止任何东西 |

