## 7. 终局安全核查回执

| 项 | 结果 |
|---|---|
| SC2_x64 进程（`ps aux \| grep SC2_x64`） | 0（/proc exe 口径 0） |
| GPU 计算进程 | 全机 0，GPU 0 上 0 |
| 看门狗进程 | 0 |
| 本工单残留进程（不含本汇总脚本） | 0 |
| BASELINE_LOCK.json 哈希相对开工未变，且等于 DELIVERY_C1.json 登记值 | 是 / 是 |
| DELIVERY_C1.json 哈希相对开工未变 | 是 |
| DELIVERY_C1.json 登记的 24 个文件（交付文件 + 未改动的 baselines 核心）sha256 | 全部一致 |
| 各仓库 HEAD / patch 哈希对照 BASELINE_LOCK.json | 全部一致 |
| 66 个受保护源码 SHA-256 | 66 个，变化 0 |
| paper_coev/ 顶层与 baselines/ 顶层既有脚本、patches/ 相对开工 | 44 个文件，变化 0，新增 0 |
| paper_coev/ 下本轮 run 目录之外的新文件 | 0 |
| L-14 QMIX 300558 权重 SHA-256 相对开工 | 是 |
| 5 个冻结面板文件 SHA-256 相对冻结时 | 全部未变 |
| api_calls | 0（驱动不向任何步骤进程传递 API key / token；本工单用到的 21 个脚本中没有网络客户端 import：无） |
| 根盘 / 可用 | 5.07 GB（熔断线 1.5 GB） |
| 数据盘可用 | 192.4 GB（熔断线 30 GB） |
| 驱动回收的本工单遗留 SC2 / 超时步骤 | 0 |

看门狗事件（`scripts/l15_state/INCIDENTS.jsonl`）：0 条。

