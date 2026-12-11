# H1 覆盖改进、H2 独立复验与修改案例

本模块新增事件/目标绑定适配器，复用冻结的攻击执行器和 H2 子技能。协议见 [冻结研究协议](../../后续实验_H1覆盖与H2复验_协议_20261109.md)，本轮输出为 `artifacts/coverage_followup_v1_20261109`。

本轮 400 局已完成并通过最终审计。结果与边界见 [研究报告](../../后续研究_H1覆盖_H2复验与H3标签_20261109.md)；`final_audit.json` 记录原始计数和哈希，`rsi_cases/` 保存分维度案例。覆盖改善不代表条件时机学习或组合胜率优势。

`runtime.py` 中 `legacy` 与上一轮锚点一致；`alternative` 在正在攻击的单位存在另一个合法目标时建立锚点，并以当前血量、距离和编号绑定目标。`broad` 只用于已记录的离线提案筛查，没有进入本轮真实对局。所有模式继续使用原始固定目标、单次、四槽执行合同。新事件并非原 Skill 语义完全不变，效果属于事件和绑定的组合修改。

`preflight.py` 只使用旧 H1 开发 BASE 轨迹验证当前信息下的机会，不以未来轨迹作为在线条件；它检查的后续 BASE 路径仅为开发诊断。`study.py` 冻结协议、清单、源码及原始结果；`analysis.py` 复用单调用审计并比较覆盖；`finalize.py` 从原始事件独立重算预算、终局和修改案例。

## 审计修正

初版 `analysis.py` 的离线构造参数省略了显式 false 的配置项。实际动作相同，但内部完整记忆哈希无法匹配。原文件及运行代码保持冻结；[audit_v2.py](audit_v2.py) 从真实 CLI 参数重建完整构造参数再重演。修正只涉及审计配置重建，不改变比较、阈值或轨迹；其源码快照及说明保存在 `audit_amendment/` 与 `audit_revision.json`。

后续采用如下入口，不使用原 `study.py audit`：

```bash
SMAC_skills/sc2_skill_adapter/.venv/bin/python skill_evolution/coverage_followup/audit_v2.py --study artifacts/coverage_followup_v1_20261109/h1 --split fresh
SMAC_skills/sc2_skill_adapter/.venv/bin/python skill_evolution/coverage_followup/audit_v2.py --study artifacts/coverage_followup_v1_20261109/h2 --split replication
SMAC_skills/sc2_skill_adapter/.venv/bin/python skill_evolution/coverage_followup/finalize.py --root artifacts/coverage_followup_v1_20261109
```

这些命令拒绝覆盖已生成结果。可在 Python 中调用审计函数只读重算，而不再次写入已有文件。

## 实验与样本边界

- H1：2 个运行验收场景和 16 个新验证场景，两个事件版本 × 四个调用分支，共 144 局。主指标是延迟分支的真实动作覆盖；完整对局胜负及非零收益标签另报，不训练触发树。
- H2：32 个新复验场景 × 原八臂，共 256 局。预声明主比较为 lag4 交互，全部延迟与单技能结果保留；发现集与复验集分开，不晋升组合。
- H3：输出事件/绑定修改的多维验证记录，以及 H2 假设复验记录。覆盖改善不能自动转换成胜率偏好，观察性预览不能当作独立补丁验证，模型训练仍未进行。

本轮 `prepare` 使用固定生成种子并拒绝与历史重复。重放原场景时应另建输出目录，复制已冻结的协议、清单和源码快照，明确是重复验证；它不增加独立样本。新的研究轮次需另立生成种子、预算与协议，不直接改写现有目录。
