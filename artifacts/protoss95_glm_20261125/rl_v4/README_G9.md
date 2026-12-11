# G-9：可调用爆虫响应技能与上下层反馈复测

本交付仅为 CPU 验证的基础设施。SC2 新对局、GPU 训练与 GLM API 调用均为 **0**。本轮没有训练出新技能或证明胜率改善。只新增或扩展 `rl_v4/`，G-7/G-8 原回执、旧实现及封存检查点不变。

## 模块与边界

| 模块 | 职责 |
| --- | --- |
| `zerg_option_shell.py` / `schedules/p0_legacy_zerg.json` | 严格 JSON 调度、K0/K1 可替换技能槽、公开条件触发、窗口退出与后继动作、实际历史 GRU 预热。 |
| `option_rollout.py` / `option_data.py` | 完整窗口轨迹采集、训练分片校验；支持零次/一次/多次调用。 |
| `ppo_train.py` / `bc_filtered.py` | 可选逐单位 ratio 裁剪；窗口 BC 只监督被标记单位动作，仍前向完整历史。 |
| `reward_sandbox.py` / `rewards/bane_problem_example.py` | 保留 `relative_v1`，新增 `unit_relational_v1` 公开关系与后继效果投影。 |
| `option_analysis.py` / `capability_card.py` | 冻结来源配对、按共同首次入口分层、能力效果、反例和未知区。 |
| `closed_loop_eval.py` / `upper_prompt_contract.py` | 四格复测、多训练种子汇总、真实/旧能力描述反馈消融、离线 GLM 提示词与证据引用审计。 |
| `test_g9*.py` / `DELIVERY_G9.json` | 原 78 项与新增测试总验收、66 个受保护文件与两个旧回执零变化证明。 |

冻结专家为 `z_v1:base=clean,fm=on,fm_len=48,fm_moves=1,fm_thr=10.0`。执行壳只在本目录复制原 `CleanZergBase.act` 并增加实例级分支开关，其他 helper、状态及 C++ 前推只读复用；不修改原文件、不猴补丁进程全局策略。

**P0/K0 严格执行原专家，包括原 FM 调用。** P0 的窗口是有界观察/替换槽：退出后原专家仍可在下一拍执行自身的防爆虫逻辑，不能把它误读成原专家“停止避让”。P1 使用 `mode="conditional"`，未触发时跳过防爆虫分支，保留集火、对跳虫走位等其他分支；FM 仍可能独立选出移动动作。

K1 在激活窗口内替换指定 scope；默认不调用 FM 覆写动作，未接管单位执行调度后的规则基令。**因此 P0 下 K1/K0 的差别包含窗口内 FM 停用，不能把全部效果只归因于神经权重。** 若需分解这两项，下一执行器另做等调度/FM 配置对照。窗口外恢复共享规则/FM。

## 生命周期与历史

- `all_live` 接管所有存活单位；`threatened_units` 使用原规则的威胁半径：刺蛇 3.8、跳虫 3.6，非单位碰撞半径。动态 scope 可变化，失去 scope 的单位当拍交回规则。
- 全部规则由 `validate_schedule(obj)` 校验并填充默认值，拒绝未知字段、非法类型与非有限数。P0 的 `legacy_parity` 参数冻结；修改触发/退出参数应改为 `conditional`。
- 每局创建新 OptionTeam/Tracker/规则状态/FeatureBuilder/Actor-Critic GRU。每拍推进网络，包括未触发及交接期。当前与历史中未执行的专家命令不输入网络；两个历史动作通道均记实际命令，专家建议仅保留在审计 `base_action` 中。
- `option_step` 从 0 起，窗口外为 -1；`option_window_id` 每局从 0 编号，窗口外为 -1。事件的 `entry_step` 包含、`end_step` 不包含，亦提供 enter/exit aliases。
- 一次终止的当拍优先交接，不同拍再次进入；冷却与 `post_handover.duration_beats` 均阻止抢占交接。窗口 scope 暂时为空可保留生命周期，但不计算策略损失。
- `allow_policy_handover` 可在贪心评估读取现有全队 scalar termination head；**本工单不训练该终止头**。随机 PPO 采集拒绝此选项及 FM 覆写，避免遗漏行为概率。
- 事件 `bane_eliminated` 为兼容约定，可能仅意味着“无可见爆虫”；同时保存 `elimination_confirmed=false` 与 visibility 标记。能力卡不把它直接统计为击杀。

## 窗口训练与回放

完整分片仍保留前置热身、窗口之间及终局。`control_mask[T,5]` 只标记实际由神经策略采样的单位，`window_mask[T,5]` 为当前技能作用域；K0 BC 的 control 全 False、window_mask 可 True。

`--ratio-mode joint` 保持原计算默认；`per_agent` 从记录的行为分布取每个实际动作的对数概率，以共享 A_t 分别裁剪、在受控单位决策上平均。回放同时检查联合 log-prob、逐单位 log-prob、每拍价值；阈值沿用 G-8 的 K=0 默认 2e-5 / K>0 最大 1e-6，报告实测误差。没有窗口时策略梯度为零、Critic 仍训练，GAE 不在交接处截断。

RND、MI、KL、组基线、终局血量项和奖励沙盒默认关闭，可独立启用。全批无受控拍时跳过 RND；窗口批次没有两个受控 z 时跳过 MI 并记录原因，同时保留已训练的模块和优化器状态，后续恢复时不会重新初始化；MI 不能跨 option id 合并段。K>0 用不同 `--latent-z` 与不同 `--sample-seed` 采集、合并同一冻结模型/调度分片即可作 MI 对照。组基线仍需同开局且独立动作种子，不可复制轨迹充组。

`--control-mask-only` 在 BC 中优先使用 window_mask，再使用 control_mask。只接受完整、合法、实际执行命令等于专家标签的示范；循环前缀参与前向和反向传播，动作 NLL 仅计算窗口作用域。验证集仍按开局分组留出并保留胜负，动作准确率分母也只计窗口；若整个训练/验证集无监督窗口会明确报错。

## 公开关系奖励口径

`unit_relational_v1` 只投影现有公开张量，不读取 metadata 的胜负、终局 HP、隐藏敌方状态或专家建议。包括：

- 标量：`step/latent_z/in_option/option_step`，当前/下一拍可见爆虫数，`visible_bane_hp_drop`，`next_multi_ally_hit`。
- 长度 5：存活、兵种、归一化 HP、当前/下一拍 HP 变化、冷却就绪、当前/下一拍冷却重置、最近爆虫/友军中心距、可攻击标记、实际动作及 next_alive。
- 虫族 kind=0 跳虫、1 刺蛇、2 爆虫，死亡为 -1；没有匹配单位的距离为 99。使用合法/可见掩码屏蔽无效 token。
- `visible_bane_hp_drop` 单位为 HP，只对前后都可见的同一敌槽计正向 HP 减少，消失不奖励击杀。
- `next_multi_ally_hit` 数本拍活着、下一拍 HP 比例下降超过 0.15 的友军，包括公开确认死亡者。原 FeatureBuilder 的死亡 summary 为零，投影用上一拍公开友军 HP 补足实际损失，避免死亡反而漏计。
- “多人同时掉血”只是风险代理，无法凭此断言爆虫溅射；`cooldown_reset_observed` 也是出枪代理，不等同命中或伤害归因。
- 最后一拍没有后继决策帧：next_HP_delta/next_shot/HP_drop 均为 0，next_alive/可见数保持当前。终局效果缺失不能视为成功。

奖励样例仅轻罚多人受损、微奖刺蛇出枪代理与可观察爆虫 HP 减少，不指定移动方向。它尚未实测有效。AST 限制保持无 import/exec/属性/循环，每局跨全部窗口和 z 共享 L1 上限 0.25；不能在每个窗口重新领取预算。

## 下一执行器的 CLI 顺序

在 `artifacts/protoss95_glm_20261125/` 下执行；环境采集示例均带 `--dry-run`。训练命令也先干跑；确认后由下一执行器移除该标志。所有示例输出只在 `rl_v4/runs/g9/`，已存在输出目录/模型会拒绝覆盖。这里没有替执行器调用 API 或启动训练。

```bash
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/home/ubuntu/yunpan/RSI-STAR/.tmp_rlv4
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

# 1. CPU 总验收；不要执行旧验收主入口去覆盖 G7/G8 回执。
python -m rl_v4.test_g9

# 2. 开发窗口专家示范（只有拿到真实示范后才能执行 BC）。
python -m rl_v4.option_rollout --mode window_bc_collect --library K0 \
  --schedule rl_v4/schedules/p0_legacy_zerg.json \
  --manifest ../tz90_20261129/manifests/z_dev.json --start 0 --count 10 \
  --output rl_v4/runs/g9/demo --dry-run

python -m rl_v4.bc_filtered --race zerg --shards rl_v4/runs/g9/demo \
  --init-checkpoint ../tz90_20261129/zerg_rl/runs/bc_s3_h128/model_best.pt \
  --control-mask-only --epochs 3 --output rl_v4/runs/g9/bc/model.pt --dry-run

# 3. 同一冻结 S_bane 随机采集完整轨迹，再做窗口 PPO。
python -m rl_v4.option_rollout --mode option_train --library K1 \
  --weights rl_v4/runs/g9/bc/model.npz --schedule rl_v4/schedules/p0_legacy_zerg.json \
  --manifest ../tz90_20261129/manifests/z_ppo_train_12k.json --start 0 --count 10 \
  --training-seed 101 --sample-seed 101 --group-size 2 \
  --output rl_v4/runs/g9/train101 --dry-run

python -m rl_v4.ppo_train --race zerg --checkpoint rl_v4/runs/g9/bc/model.pt \
  --shards rl_v4/runs/g9/train101 --ratio-mode per_agent --seed 101 --device cpu \
  --epochs 2 --output rl_v4/runs/g9/ppo101/model.pt --dry-run

# 问题奖励的独立实验才额外添加：
# --reward-schema unit_relational_v1 \
# --reward-hook rl_v4/rewards/bane_problem_example.py:reward --reward-cap 0.25

# 4. 开发集先做 K0/P0 与 K1/P0；后续确认用独立清单。
python -m rl_v4.option_rollout --mode option_eval --library K0 --training-seed 101 \
  --schedule rl_v4/schedules/p0_legacy_zerg.json \
  --manifest ../tz90_20261129/manifests/z_dev.json --count 10 \
  --output rl_v4/runs/g9/dev_k0p0 --dry-run
python -m rl_v4.option_rollout --mode option_eval --library K1 --training-seed 101 \
  --weights rl_v4/runs/g9/ppo101/model.npz --schedule rl_v4/schedules/p0_legacy_zerg.json \
  --manifest ../tz90_20261129/manifests/z_dev.json --count 10 \
  --output rl_v4/runs/g9/dev_k1p0 --dry-run

# 下面是离线统计；须先有完整采集产物。
python -m rl_v4.capability_card --k0 rl_v4/runs/g9/dev_k0p0 \
  --k1 rl_v4/runs/g9/dev_k1p0 --output rl_v4/runs/g9/card

# 5. gap.json 是冻结的 K0 问题摘要；两个分支使用相同内容与预算。
# grounded 读取完整开发能力卡；stale 只含固定 K0 描述。
python -m rl_v4.upper_prompt_contract --mode grounded --gap rl_v4/runs/g9/gap.json \
  --card rl_v4/runs/g9/card/capability_card.json --p0 rl_v4/schedules/p0_legacy_zerg.json \
  --proposal-budget 3 --output rl_v4/runs/g9/upper_grounded
python -m rl_v4.upper_prompt_contract --mode stale --gap rl_v4/runs/g9/gap.json \
  --p0 rl_v4/schedules/p0_legacy_zerg.json --proposal-budget 3 \
  --output rl_v4/runs/g9/upper_stale

# 收到响应后：使用同一输入另存新目录，加 --response RESPONSE.json
# --llm-config LLM_CONFIG.json；将输出proposal_audit.json及p1_00..02.json。
# LLM_CONFIG应记录模型版本、temperature、seed、最大token和调用预算。

# 6. 冻结开发选择的P1后，对新清单用option_eval分别跑四格。
# 以下4个目录均为独立确认产物，不是开发能力卡输入。
python -m rl_v4.closed_loop_eval \
  --k0p0 rl_v4/runs/g9/confirm_k0p0 --k1p0 rl_v4/runs/g9/confirm_k1p0 \
  --k0p1 rl_v4/runs/g9/confirm_k0p1 --k1p1 rl_v4/runs/g9/confirm_k1p1 \
  --output rl_v4/runs/g9/cross
# 同K1旧描述消融再加：--k1p1-stale DIR \
# --grounded-audit GROUNDED_PROPOSAL_AUDIT.json --stale-audit STALE_PROPOSAL_AUDIT.json
```

四格每个 `--k0p0` 等参数可重复，传多个独立训练种子的目录。每个种子内保持同清单、同原生初态、同 evaluator/source hash；同库保持权重、潜变量和版本，同调度保持相同规范化 JSON。采集各臂之前冻结全部源码，不要在臂间修改代码。样本仍按整局配对，不能把窗口当独立胜负样本。

## 能力卡与上层证据审计

能力卡只接收开发面板，正式确认数据禁止回流。两个策略按同一 P0 比较，按 K0 共同首次入口分层并核对执行前缀和公开状态；后续入口受先前动作影响，只作为各自过程统计。小于 15 局、区间跨零或证据冲突的格保持未知/不确定，不强制入库。

每臂胜率给 Wilson 区间；配对净收益与双重差分用整局联合 bootstrap，精确 McNemar 用救/丢数。多训练种子分别报告检验与胜率，并等权汇总；共享开局时用训练种子和开局交叉重采样，不把重复开局的种子复制当独立样本。分母同时报告全量、开局有爆虫及 K0/P0 实际触发子集。

能力卡保留接口/触发、适用表、效果画像、退出/交接、Top-5丢胜反例、未知区，不因 MI 或动作分歧大而入库。胜负阶段归因仅是减员时点初筛；退出观察无法确认爆虫死亡时，击杀率保留未知。无爆虫局另外检验命令是否零干扰。

`build_upper_prompt(mode,gap_summary,capability_card,p0_schedule,proposal_budget=3)` 返回确定性的 prompt bundle。`parse_upper_response(response,bundle,llm_config)` 要求恰好指定数量的合法调度及结构化 rationale：每项证据用 JSON pointer 和原值引用，禁止编造字段/数值。语义因果解释仍需执行检验。stale 不读取 K1 实测卡；两分支 gap 必须在看 K1 前冻结，不能把真实卡结果偷塞到共同问题摘要。

同 K1 反馈消融要求两个经过审核的 proposal audit、匹配的模型配置/输入结构/预算/P0/gap 和已评估调度哈希。能力卡的 K0/K1 权重、库、潜变量、专家和源码身份必须与该训练种子的实际评估一致，不能把另一模型的卡片用于解释本次调度收益。多种子时重复传入 `--grounded-audit` 与 `--stale-audit`，两个列表按相同顺序一一对应，每个种子提供一对审计；缺失、重复或多余种子均拒收。记录 `coevolution_mechanism="system_context_and_schedule_update_frozen_llm"`；上下层更新的是系统记忆与调度，不是 GLM 权重。
