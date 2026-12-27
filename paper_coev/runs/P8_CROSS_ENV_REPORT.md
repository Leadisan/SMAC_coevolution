# BiCoSkill 第八轮跨环境总结报告（`smac_p8` 完成 + `craft_p8` 额度暂停说明）

- **日期**：2026-12-24
- **SMACv2 P8 报告**：[smac_p8/REPORT.md](file:///home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/smac_p8/REPORT.md) · [outcomes.json](file:///home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/smac_p8/outcomes.json) · [strata.json](file:///home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/smac_p8/strata.json) · [programs.csv](file:///home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/smac_p8/programs.csv) · [costs.json](file:///home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/smac_p8/costs.json)
- **对照基线报告**：[smac_p7/REPORT.md](file:///home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/smac_p7/REPORT.md) · [craft_coop_p7/REPORT.md](file:///home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/craft_coop_p7/REPORT.md)
- **外部链接访问限制声明**：本机为无头 Linux 环境且 `chrome_devtools` MCP 不可用，浏览器子代理无法打开 `https://chatgpt.com/s/cx_6b2c018c23a481918d6c1978c3d8cdbc`。本轮设计完全基于本地磁盘的 P7 源码与实测数据，未猜测任何未访问页面内容。

---

## 一、核心结论

**在 SMACv2 上，第八轮 (`smac_p8`, `gemini-4-neon-high`) 彻底解决了第七轮中新增技能 `D` 在近/远场景相互抵消的问题。** 通过四项结构性改进（`CTX_DIM=22` 条件观测增强、逐层有符号 logit 画像 + `skill_loo` 上行反馈、动态 `revise_gate`、紧凑技能库约束），完整方法 `11` 从 `49.69%` 跃升至 **`71.41%`**：

- **六项 Bonferroni 校正仍显著的三项核心对比**：
  - `11 − 00`（两项更新合计）：`+24.22 pp`，`adjusted [+12.34, +34.69]`（8/8 种子为正）
  - `11 − open`（中间反馈价值）：**`+18.28 pp`**，`adjusted [+7.34, +28.28]`（7/8 种子为正）
  - `11 − ppo`（相对全员 PPO）：**`+28.75 pp`**，`adjusted [+20.16, +37.19]`（8/8 种子为正）
- **单通道边际增量（`11 − 10`、`11 − 01`）**：均大幅转正，未校正 95% CI 均高于零，但因样本为 8 个微调种子且存在 3 个种子波动，六项 Bonferroni 校正后区间仍微跨零；而在冻结消融下，关闭 `D`（`noD`）掉 **`17.66 pp`**（8/8 种子）、关闭 `T`（`noT`）掉 **`16.56 pp`**（7/8 种子）。
- **近远场景抵消消除**：`11 − 10` 从 P7 的 `near -5.00 / far +4.69`（`far − near = +9.69 pp`）转为 P8 的 **`near +12.50 / far +11.25`**（`far − near = -1.25 pp`），四个子层全部为正。
- **跨环境状态**：`craft_coop_p7`（`gpt-6.3-astra`）已完成并验证双向反馈与双通道增量；`craft_p8`（`gemini-4-neon-high`）因 `agy` 5 小时配额限制（`429 RESOURCE_EXHAUSTED`）已安全暂停在 `6/32` 规划、`34/76` 阶段，所有已完成产物均已落盘可无缝续跑。

---

## 二、SMACv2：P7 与 P8 全量对比

### 2.1 主面板与 `3s2z` 迁移表现

| 指标 / 组别 | P7 (`gpt-6.3-astra`, 12,288 步) | P8 (`gemini-4-neon-high`, 18,432 步) | 变化 (P8 − P7) |
|---|---:|---:|---:|
| 共享基座 `base` (640) | — | 231/640 (36.09%) | — |
| 全员 PPO `ppo` (640) | 244/640 (38.12%) | 273/640 (42.66%) | +4.54 pp |
| `00` 保留首轮库 (640) | 271/640 (42.34%) | 302/640 (47.19%) | +4.85 pp |
| `01` 仅新增 D (640) | 268/640 (41.88%) | 396/640 (61.88%) | +20.00 pp |
| `10` 仅重组 T (640) | 319/640 (49.84%) | 381/640 (59.53%) | +9.69 pp |
| `open` 无中间反馈 (640) | 294/640 (45.94%) | 340/640 (53.12%) | +7.18 pp |
| **`11` 完整双向协同 (640)** | **318/640 (49.69%)** | **457/640 (71.41%)** | **+21.72 pp** |
| 冻结消融 `noD` (640) | 319/640 (49.84%) | 344/640 (53.75%) | +3.91 pp |
| 冻结消融 `noT` (640) | 296/640 (46.25%) | 351/640 (54.84%) | +8.59 pp |
| 冻结消融 `neither` (640) | 276/640 (43.12%) | 292/640 (45.62%) | +2.50 pp |
| `3s2z` OOD `11` (320) | 139/320 (43.44%) | 172/320 (53.75%) | +10.31 pp |
| `3s2z` OOD `ppo` (320) | 110/320 (34.38%) | 107/320 (33.44%) | -0.94 pp |

> 注：P8 的训练步数较 P7 增加了 50%（12,288 → 18,432），`ppo` 仅提高 +4.54 pp，而 `11` 提高了 +21.72 pp，增益主要来自方法结构改进而非单纯增加步数。

### 2.2 核心配对估计量（`11` 减对照，pp）

| 估计量 | P7 差值 [六项校正 CI] | P8 差值 [未校正 `ci95`] | P8 六项 Bonferroni `adjusted` | P8 正/负种子 |
|---|---:|---:|---:|---:|
| `11 − 00` | +7.34 [-1.88, +16.41] | +24.22 [+15.62, +32.34] | **[+12.34, +34.69]** | 8 / 0 |
| `11 − 10` (`D_given_T`) | -0.16 [-6.41, +6.41] | +11.88 [+1.09, +22.50] | [-2.50, +25.78] | 5 / 3 |
| `11 − 01` (`T_given_D`) | +7.81 [-1.20, +16.56] | +9.53 [+1.88, +16.88] | [-0.94, +19.06] | 5 / 3 |
| `11 − open` (`feedback`) | +3.75 [-4.69, +11.88] | +18.28 [+10.31, +25.94] | **[+7.34, +28.28]** | 7 / 1 |
| `11 − ppo` | +11.56 [+3.91, +19.69] | +28.75 [+22.50, +35.00] | **[+20.16, +37.19]** | 8 / 0 |
| 交互差 `11−10−01+00` | +0.31 [-8.39, +8.75] | -2.81 [-17.19, +10.62] | [-22.19, +14.38] | 3 / 5 |

### 2.3 近远分层抵消对比（`11` 减对照，pp）

| 对照 | P7 `near` | P7 `far` | P7 `far−near` | P8 `near` | P8 `far` | P8 `far−near` |
|---|---:|---:|---:|---:|---:|---:|
| `10` (`D_given_T`) | -5.00 | +4.69 | +9.69 | **+12.50** | **+11.25** | **-1.25** |
| `01` (`T_given_D`) | +6.88 | +8.75 | +1.88 | +10.62 | +8.44 | -2.19 |
| `open` | +4.06 | +3.44 | -0.62 | +17.50 | +19.06 | +1.56 |
| `ppo` | +6.88 | +16.25 | +9.38 | +25.94 | +31.56 | +5.62 |
| `noD` | -3.12 | +2.81 | +5.94 | +17.19 | +18.12 | +0.94 |
| `noT` | -0.31 | +7.19 | +7.50 | +11.88 | +21.25 | +9.38 |

### 2.4 技能库紧凑度（`113` 末轮 8 种子均值，来源 `programs.csv`）

| 版本 | 技能总数 `library` | 可区分技能 `distinguishable` | 更新权重数 `updated` | 特征总数 `features` | `revise_gates` | `routes` |
|---|---:|---:|---:|---:|---:|---:|
| SMACv2 P7 | 12.75 | 12.75 | 60.50 | 60.875 | — (无此机制) | 9.25 |
| **SMACv2 P8** | **8.25** | **6.00** | **30.125** | **31.00** | **5.625** | **5.25** |

P8 用少了约一半的特征维度（`31.0` vs `60.9`）和技能数（`8.25` vs `12.75`）取得了高出 `21.72 pp` 的主面板胜率。

---

## 三、双向反馈机制实证（来自 P8 真实决策轨迹）

1. **种子 `30102` 第 2 轮（[joint2.json](file:///home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/smac_p8/30102/plans/joint2.json)）— `skill_loo` 捕获符号翻转并即时关停**
   - 开发集 `skill_loo` 报告：`focus_fire_micro`（`delta_near=-4, delta_far=0`）、`vanguard_regroup`（`delta_near=-2, delta_far=0`），而 `rear_rapid_rally`（`delta_near=+1, delta_far=0`）。
   - `skill_profiles` 进一步定位到 `vanguard_regroup` 在四个分层中东移 logit 全部翻转为正（`east +0.78..+1.21` vs `west -0.78..-1.21`），导致追猎者先锋反向冲进近战。
   - 上层 LLM 立即对 `vanguard_regroup` 和 `focus_fire_micro` 下发 `revise_gate="0"`（保留权重结构但彻底关停输出），并将 `rear_rapid_rally` 收窄至未开火且满足距离/阵型条件的子集。

2. **种子 `30101` 第 3 轮（[113.json](file:///home/ubuntu/yunpan/RSI-STAR/paper_coev/runs/smac_p8/30101/plans/113.json)）— 前置目标达成后动态转向 + 精细门控收窄**
   - 第 2 轮开发集从 `16/32` 升至 `22/32`，四个分层全部达成 `8/8` 会合与协同攻击（`0 lead_dead_by_12`）。
   - 随后 `skill_loo` 发现 `clean_focus_fire` 存在精准近远抵消（`delta_far=+3, delta_near=-3`）。
   - 上层 LLM 一方面通过 `revise_gate` 收窄 `clean_focus_fire` / `focus_and_kite` / `vanguard_regroup` / `zealot_vanguard_pullback` 并关停 `stalker_cooldown_kite`，另一方面在第 3 轮将新增需求转向 `zealot_melee_surround`、`wounded_aggro_peel`、`positive_focus_fire`。

---

## 四、跨环境对照与 `craft_p8` 暂停状态

### 4.1 已完成的跨环境对照（`craft_coop_p7`, `gpt-6.3-astra`）

| 环境 / 版本 | LLM 模型 | `11` Full | `open` | `10` | `01` | `00` | `ppo` | `11 − open` [校正 CI] | `11 − ppo` [校正 CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Craftax-Coop P7 | `gpt-6.3-astra` | 97.89% | 91.76% | 95.57% | 86.77% | 80.49% | 50.61% | +6.13 [+3.38, +9.16] | +47.27 [+44.62, +49.92] |
| SMACv2 P7 | `gpt-6.3-astra` | 49.69% | 45.94% | 49.84% | 41.88% | 42.34% | 38.12% | +3.75 [-4.69, +11.88] | +11.56 [+3.91, +19.69] |
| **SMACv2 P8** | **`gemini-4-neon-high`** | **71.41%** | **53.12%** | **59.53%** | **61.88%** | **47.19%** | **42.66%** | **+18.28 [+7.34, +28.28]** | **+28.75 [+20.16, +37.19]** |

### 4.2 `craft_p8`（`gemini-4-neon-high`）暂停与续跑说明

- **已完成进度**：已冻结 4 个清单（`warm/coach/main/analysis.sha256`）并完成面板切分（`probe 1024, dev 1024, confirm 1024, test 2048`，与 `craft_coop_p7` 严格不重叠）；已完成 **`6/32` 份规划**（`30201/30202/30301/30302` 的 `init1`，以及 `30201/30301` 的 `open2`）和 **`34/76` 个阶段**（4 个 `warm` + 30 个 `main` 阶段，`main.0.log`: 16，`main.1.log`: 14）。
- **暂停原因**：`agy` 通道的 5 小时个人配额窗口在单条约 28K 字节的 `craft_p8` 提示下消耗极快，于 `07:35` 触发 `429 RESOURCE_EXHAUSTED`（剩余 42 个训练任务在 `queue7.py` 等待 18000s 后退出）。已主动停止 `finish.sh` 并保持现场干净，避免继续无效等待。
- **一键续跑命令**（待 `agy` 配额恢复后执行）：

```bash
cd /home/ubuntu/yunpan/RSI-STAR
rm -f paper_coev/runs/craft_coop_p8/logs/{main,coach,final}.exit
# 若需更多重试次数，可先调大 paper_coev/craft_p8/upper7.py 的重试上限（并刷新 coach.sha256）
bash paper_coev/craft_p8/main.sh > paper_coev/runs/craft_coop_p8/logs/main.resume.log 2>&1 &
bash paper_coev/craft_p8/coach.sh > paper_coev/runs/craft_coop_p8/logs/coach.resume.log 2>&1 && echo 0 > paper_coev/runs/craft_coop_p8/logs/coach.exit
bash paper_coev/craft_p8/finish.sh > paper_coev/runs/craft_coop_p8/logs/finish.resume.log 2>&1
```

---

## 五、成本与运行环境卫生校验

| 项目 | 数值 |
|---|---|
| `smac_p8` LLM 请求数 | `56`（报告模型 `gemini-4-neon-high`） |
| `smac_p8` Token 消耗 | 输入 `1,184,206` / 输出 `2,372,848` |
| `smac_p8` 清单校验 (`*.sha256`) | 全部 `OK`（`sha_rc=0`） |
| `SC2_x64` 残留进程 | `0` |
| 后台训练 / 规划进程 | `0` |
| GPU 0–3 状态 | 全部空闲（`0%`, `1 MiB`） |
