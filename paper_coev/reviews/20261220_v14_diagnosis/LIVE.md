# BiCoSkill V14 的规划、训练和部署记录

2026-12-20 22:20:21 +0800

[服务器进度](../../runs/bicoskill_v14_1m_s7100/V14_STATUS.md) · [全部已验收的模型输入和输出](../20261220_v14_context/ALL_CALLS.md) · [s7400 中文说明](../20261220_v14_context/S7400.md)

已有 104/352 次通过校验的规划。下表按 D 组的实际执行顺序列出每次实验输入与输出。各轮选题前三次调用由 C、D 共用，接下来的续训和部署由 D 独立决策。

独立测试尚未完成并核验。试训选择、部署候选和练习队伍的开发记录均不能用作最终盲测结果。

## 第 2 轮

| 种子 | 查轨迹 | 初稿 | 回放后修订 | 续训 | 部署前查轨迹 | 重排 | 挑选部署 |
|---|---|---|---|---|---|---|---|
| 7100 | [输入](../../runs/bicoskill_v14_1m_s7100/calls/survey_demand_s7100_adaptive_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/survey_demand_s7100_adaptive_2/attempt_00/response.json) | [输入](../../runs/bicoskill_v14_1m_s7100/calls/draft_demand_s7100_adaptive_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/draft_demand_s7100_adaptive_2/attempt_00/response.json) | [输入](../../runs/bicoskill_v14_1m_s7100/calls/demand_s7100_adaptive_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/demand_s7100_adaptive_2/attempt_00/response.json) | [输入](../../runs/bicoskill_v14_1m_s7100/calls/continue_deploy_s7100_D_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/continue_deploy_s7100_D_2/attempt_00/response.json) | — | — | — |
| 7200 | [输入](../../runs/bicoskill_v14_1m_s7100/calls/survey_demand_s7200_adaptive_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/survey_demand_s7200_adaptive_2/attempt_00/response.json) | [输入](../../runs/bicoskill_v14_1m_s7100/calls/draft_demand_s7200_adaptive_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/draft_demand_s7200_adaptive_2/attempt_00/response.json) | [输入](../../runs/bicoskill_v14_1m_s7100/calls/demand_s7200_adaptive_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/demand_s7200_adaptive_2/attempt_00/response.json) | [输入](../../runs/bicoskill_v14_1m_s7100/calls/continue_deploy_s7200_D_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/continue_deploy_s7200_D_2/attempt_00/response.json) | — | — | — |
| 7300 | [输入](../../runs/bicoskill_v14_1m_s7100/calls/survey_demand_s7300_adaptive_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/survey_demand_s7300_adaptive_2/attempt_00/response.json) | [输入](../../runs/bicoskill_v14_1m_s7100/calls/draft_demand_s7300_adaptive_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/draft_demand_s7300_adaptive_2/attempt_00/response.json) | [输入](../../runs/bicoskill_v14_1m_s7100/calls/demand_s7300_adaptive_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/demand_s7300_adaptive_2/attempt_00/response.json) | [输入](../../runs/bicoskill_v14_1m_s7100/calls/continue_deploy_s7300_D_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/continue_deploy_s7300_D_2/attempt_00/response.json) | — | — | — |
| 7400 | [输入](../../runs/bicoskill_v14_1m_s7100/calls/survey_demand_s7400_adaptive_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/survey_demand_s7400_adaptive_2/attempt_00/response.json) | [输入](../../runs/bicoskill_v14_1m_s7100/calls/draft_demand_s7400_adaptive_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/draft_demand_s7400_adaptive_2/attempt_00/response.json) | [输入](../../runs/bicoskill_v14_1m_s7100/calls/demand_s7400_adaptive_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/demand_s7400_adaptive_2/attempt_00/response.json) | [输入](../../runs/bicoskill_v14_1m_s7100/calls/continue_deploy_s7400_D_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/continue_deploy_s7400_D_2/attempt_00/response.json) | — | — | — |
| 7500 | [输入](../../runs/bicoskill_v14_1m_s7100/calls/survey_demand_s7500_adaptive_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/survey_demand_s7500_adaptive_2/attempt_00/response.json) | [输入](../../runs/bicoskill_v14_1m_s7100/calls/draft_demand_s7500_adaptive_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/draft_demand_s7500_adaptive_2/attempt_00/response.json) | [输入](../../runs/bicoskill_v14_1m_s7100/calls/demand_s7500_adaptive_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/demand_s7500_adaptive_2/attempt_00/response.json) | [输入](../../runs/bicoskill_v14_1m_s7100/calls/continue_deploy_s7500_D_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/continue_deploy_s7500_D_2/attempt_00/response.json) | — | — | — |
| 7600 | [输入](../../runs/bicoskill_v14_1m_s7100/calls/survey_demand_s7600_adaptive_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/survey_demand_s7600_adaptive_2/attempt_00/response.json) | [输入](../../runs/bicoskill_v14_1m_s7100/calls/draft_demand_s7600_adaptive_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/draft_demand_s7600_adaptive_2/attempt_00/response.json) | [输入](../../runs/bicoskill_v14_1m_s7100/calls/demand_s7600_adaptive_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/demand_s7600_adaptive_2/attempt_00/response.json) | [输入](../../runs/bicoskill_v14_1m_s7100/calls/continue_deploy_s7600_D_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/continue_deploy_s7600_D_2/attempt_00/response.json) | — | — | — |
| 7700 | [输入](../../runs/bicoskill_v14_1m_s7100/calls/survey_demand_s7700_adaptive_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/survey_demand_s7700_adaptive_2/attempt_00/response.json) | [输入](../../runs/bicoskill_v14_1m_s7100/calls/draft_demand_s7700_adaptive_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/draft_demand_s7700_adaptive_2/attempt_00/response.json) | [输入](../../runs/bicoskill_v14_1m_s7100/calls/demand_s7700_adaptive_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/demand_s7700_adaptive_2/attempt_00/response.json) | [输入](../../runs/bicoskill_v14_1m_s7100/calls/continue_deploy_s7700_D_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/continue_deploy_s7700_D_2/attempt_00/response.json) | — | — | — |
| 7800 | [输入](../../runs/bicoskill_v14_1m_s7100/calls/survey_demand_s7800_adaptive_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/survey_demand_s7800_adaptive_2/attempt_00/response.json) | [输入](../../runs/bicoskill_v14_1m_s7100/calls/draft_demand_s7800_adaptive_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/draft_demand_s7800_adaptive_2/attempt_00/response.json) | [输入](../../runs/bicoskill_v14_1m_s7100/calls/demand_s7800_adaptive_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/demand_s7800_adaptive_2/attempt_00/response.json) | [输入](../../runs/bicoskill_v14_1m_s7100/calls/continue_deploy_s7800_D_2/attempt_00/prompt.txt) · [输出](../../runs/bicoskill_v14_1m_s7100/calls/continue_deploy_s7800_D_2/attempt_00/response.json) | — | — | — |

| 种子 | 续训对象 | 指标 | +8 步均差 / 可测局 | 单元净胜差 | 提名确认净胜差 | 实际采用 | 练习 |
|---|---|---|---:|---:|---:|---|---|
| 7100 | a · Ranged rally with protected shooter release | cohesion | — | — | — | — | — |
| 7200 | b · Selective cover against weakened enemies | trade | — | — | — | — | — |
| 7300 | a · Stalker follow-up fire | trade | — | — | — | — | — |
| 7400 | b · Wounded Stalker rotation under cover | survival | — | — | — | — | — |
| 7500 | a · Stalker target convergence | trade | — | — | — | — | — |
| 7600 | b · Colossus covering fire through rally release | trade | — | — | — | — | — |
| 7700 | a · Wide Colossus rally with staggered firing release | cohesion | — | — | — | — | — |
| 7800 | b · Bring a stalled teammate into reach | readiness | — | — | — | — | — |

## 第 3 轮

| 种子 | 查轨迹 | 初稿 | 回放后修订 | 续训 | 部署前查轨迹 | 重排 | 挑选部署 |
|---|---|---|---|---|---|---|---|
| 7100 | — | — | — | — | — | — | — |
| 7200 | — | — | — | — | — | — | — |
| 7300 | — | — | — | — | — | — | — |
| 7400 | — | — | — | — | — | — | — |
| 7500 | — | — | — | — | — | — | — |
| 7600 | — | — | — | — | — | — | — |
| 7700 | — | — | — | — | — | — | — |
| 7800 | — | — | — | — | — | — | — |

单元比较在独立 128 个开发开局中把新技能加在现役之前。每种指标的正方向表示该目标改善。提名在另外 192 个开发开局确认，净负回退。练习部署单列，第三轮不再指定新练习队伍。各种子复用同一批开局。
