# G-10：医疗艇镜像特化策略 t_v3

本交付为候选代码与 CPU 单测，**SC2 新对局、GPU 训练、API 调用均为 0**。尚未证明胜率提升或达到 90%。只在本 `terran/` 目录新增文件；现役策略、加载器、虫族长任务目录和封存文件不变。

## 加载与固定基线

只读检查确认：`run_eval.py` 的 `_run_episode` 调用 `policies.make_policy`；注册表对任意 `t_` 前缀按 `terran/{mod_name}.py` 使用 `importlib.util.spec_from_file_location` 动态加载，再调用 `make_policy(variant)`。因此 `t_v3:...` 已可直接调用，**无需修改 run_eval.py 或 policies.py**，也不需要外部 runner。

`t_v3.TerranPolicy.needs_base=True`，接口为 `act(public_state, base_actions) -> (actions, tag)`。先完整调用：

```text
t_v2:medfix=conflict_only,spreadfix=intercept,fm=off
```

再按开关介入。与 `t_v2` 原构造器的默认 off/off 不同，`t_v3` 显式固定上述现役基线。允许显式填写这三个参数，但拒绝其他取值，防止消融同时更换底盘或开启 FM。所有新开关默认关闭；全关直接返回基线命令和 tag。

`has_med/is_spread` 复用现役首拍固定标签（全部存活友军最大两两距 > 6 为分散）。在该镜像环境中，我方开局有医疗艇即可确定为医疗艇镜像格，无须窥探敌方未出现的单位。无医疗艇开局，或现存医疗艇已全部死亡，均直接返回现役输出。

## 四项候选的准确执行语义

| 参数 | 触发与动作 | 边界 |
| --- | --- | --- |
| `firstkill=on` | 当前有存活医疗艇和可见敌方地面单位时，为交战射手统一估算击杀拍数，优先最快可击杀目标，同等条件偏向陆战队员。就绪射手按共享 `reserved_dmg` 分配，已足够覆盖的目标不再抢占额外可分流火力。 | 只改原攻击命令或就绪且有合法攻击目标的停驻；绝不劫持移动。正在接近的近邻最早下一拍贡献估计火力，正在撤离者不贡献。冷却未就绪者不预占即时伤害。 |
| `save_marine=on` | HP ≤ `save_hp` 且位于可见敌方射程内或刚掉血的陆战队员，附近 ≤6 格存在有能量医疗艇接应时，优先救最低血者；只选一拍后最近威胁距离增加、不增加可攻击它的敌人数、且保持接应距离的合法移动。 | 默认 `save_hp=22,save_max_units=1`。没有改善路线就保留原指令；保留最后一名可执行一枪收尾的射手，已撤离或正在移动的队友不能充当替代者。 |
| `med_prio=marine_save` | 有合法治疗机会时，优先将治疗从 HP>60 的劫掠者或更健康陆战队员转给 HP≤26 且受压的陆战队员。按合法选择数从少到多分配，每名伤员至多一架医疗艇治疗。无可分配伤员时朝生化核心背离可见敌方地面质心 1.8 格的后方位置移动。 | 保留有效治疗；不为后撤打断可用治疗。濒死劫掠者不被低优先级一概替换。无可见敌方方向时不凭空假定敌方位置。后方点是目标，一拍未必到达。 |
| `spread_cohere=on` | 仅分散医疗艇格：劫掠者离最近地面队友 >3.2 格、至少两个可见敌方地面单位在原生射程内，同时其他队友正在接近或已有两人形成支援核心时，向余下生化核心回拉。 | 仅选择能接近核心且不增加敌方射程威胁数量的合法方向；孤立且无人接应时不伪称已形成协同。 |

组合顺序为救陆战队员 → 孤立劫掠者合流 → 集火 → 医疗分配。救援/合流选中的单位当拍不再被集火逻辑抢回；地面单位的 6–10 表示攻击敌军，医疗艇的 6–10 表示治疗友军，两者分别处理。全部输出使用原 `legal_mask` / `validate_actions` 检验。

移动使用合法命令候选，但评分端点按地面每拍 1.125 格、医疗艇 1.25 格截断，不能把两格命令目的地当作一拍已经到达。伤害使用当前零升级原生数值（陆战队员对陆战队员 6、对劫掠者 5；劫掠者分别 10/19）；击杀拍数是排序近似，包含公开己方冷却和可见敌方医疗艇的单目标 4.5 HP/拍回血假设，不读取敌方冷却、能量或命令，不等价于精确物理前推。

`policy.telemetry` 每拍记录实际命令修改、救援名单、合流名单、集火对象/伤害预留及治疗分配，可在交互调用中检查；现有 `run_eval --trace` 记录其原本支持的逐拍状态与实际动作，本工单不改变其日志格式。

## CPU 验收

在项目根目录执行（不启动环境）：

```bash
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/home/ubuntu/yunpan/RSI-STAR/.tmp_tz90
export CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
/home/ubuntu/yunpan/miniconda3/envs/competition/bin/python \
  artifacts/tz90_20261129/terran/test_terran_v3.py
```

该测试使用真实冻结控制器做多拍零差异比较；机制测试固定合法基令，检查四项开关是否完成指定动作、负条件是否保持基令。另检查组合保护、唯一收尾者、参数拒收、隐藏字段不影响动作、实例隔离，以及原生无 Torch 解释器的注册表导入。`g10_logs/sources_after.json` 保存 66 个受保护文件及额外 12 个现有人族/接口文件的前后 SHA-256。冻结源码与历史 66 文件清单在开始时也完全一致。

## GLM 下一轮单因素与组合复测

以下命令**本次没有执行**。它们沿用现有 evaluator，需由后续执行器自行分配 CPU/SC2 并发，避免与虫族任务争用。约 12 分钟是外部时间预算目标，本交付不能保证运行耗时。

`--compare-to` 必须是现有结果目录标签 **`t_v2_conf_nofm`**，不是完整策略字符串。当前两个开发面板均有 `runs/{t_dev,t_dev2}/t_v2_conf_nofm/`；写错时旧 evaluator 可能不产生配对比较。检查输出 `paired` 非空，逐局场景/seed 与基线相同。

先固定相同开局区间，分别试四个单因素、全开组合及一个更窄的救援＋医疗组合：

```bash
cd /home/ubuntu/yunpan/RSI-STAR
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/home/ubuntu/yunpan/RSI-STAR/.tmp_tz90
G10_PY=/home/ubuntu/yunpan/RSI-STAR/SMAC_skills/sc2_skill_adapter/.venv/bin/python

# 默认四开关全关，真实引擎复核可先单独跑少量：
"$G10_PY" artifacts/tz90_20261129/run_eval.py \
  --race terran --split t_dev --arm 't_v3:' --compare-to t_v2_conf_nofm \
  --start 0 --count 2 --workers 1 --trace --out-tag g10_off_v1

# 6 个候选 × 2 个面板 × 30 局 = 360 局开发筛查。
for G10_SPLIT in t_dev t_dev2; do
  while IFS=';' read -r G10_TAG G10_VARIANT; do
    "$G10_PY" artifacts/tz90_20261129/run_eval.py \
      --race terran --split "$G10_SPLIT" --arm "t_v3:$G10_VARIANT" \
      --compare-to t_v2_conf_nofm --start 0 --count 30 --workers 20 --trace \
      --out-tag "g10_${G10_TAG}_v1"
  done <<'G10_ARMS'
firstkill;firstkill=on
save;save_marine=on,save_hp=22,save_max_units=1
med;med_prio=marine_save
cohere;spread_cohere=on
save_med;save_marine=on,med_prio=marine_save
all;firstkill=on,save_marine=on,med_prio=marine_save,spread_cohere=on
G10_ARMS
done
```

冻结入选候选后，将相同命令的 `--count 30` 改为 `--count 300`，分别覆盖 `t_dev/t_dev2`。代码和参数完全不变时可继续同 tag，复用前 30 局；**任何代码/参数变更都必须换新 tag**，旧 evaluator 会直接复用已有 `result.json`，不能混用不同部署。筛查未胜不等于技能无价值，但只允许依据轨迹提出下一版条件，不在正式面板反复选参。

至少分别报告全量 600 局、有医疗艇、无医疗艇、集中/分散四格的救/丢/净及配对检验；无医疗艇格核对逐动作零介入。有医疗艇格继续检查首次阵亡对象与时间、首杀顺序、公开治疗效果、实际就绪开火、退避造成的输出损失、医疗艇相对核心的位置。不要把“下了治疗/攻击命令”当作已治疗/已命中。

L-9 中首次击杀与胜负的关联支持提出本候选，不能直接证明干预因果；原 `mrd=0.55` 只是治疗评分中的一项，仍与血量、危险和刚受伤量共同作用，不能断言它在所有场景都会抢走濒死陆战队员的治疗。是否入选应看同开局配对净收益，并在开发冻结后用新独立开局确认，不能以开发筛选后超过 90% 代替泛化确认。
