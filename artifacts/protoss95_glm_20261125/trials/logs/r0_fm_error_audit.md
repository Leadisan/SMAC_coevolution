# Forward-model error audit: first divergence of the games H1 won and H2 lost, sh1 games 1..600

Sample: 50 of the 238 games that H1 won and H2 lost (seed 0). 50 have a divergence beat with the same public state in both runs; in 41 of them the fate of every enemy known at that beat is certain inside the window, and only these are counted.
Predicted = ForwardModel(length=64).simulate of H1's and H2's executed plans from the public state of that beat (both cooldown belief samples, averaged); realized = the recorded state 8 beats (64 game loops) later in each run, counting the enemies visible at the beat. The divergence comes a median of 0 beats after the takeover.
A run ended inside the window in 0 of 41 games (its last recorded state is used); enemies not yet seen at the beat entered vision inside the window in 28 games.

## Predicted against realized changes over the 64 loops (each plan of each game is one pair)

| 量（HP + 护盾） | 预测均值 | 实际均值 | Pearson | Spearman | 平均绝对误差 |
|---|---:|---:|---:|---:|---:|
| 我方血盾变化 | -118.3 | -134.5 | 0.334 | 0.321 | 33.0 |
| 已知敌方血盾变化 | -166.6 | -136.8 | 0.162 | 0.266 | 38.6 |
| 血盾分差变化（我 − 敌） | +48.3 | +2.3 | -0.186 | -0.039 | 57.9 |
| 逐局方案差 (H1 − H2) 的血盾分差变化 | -32.1 | +26.7 | -0.122 | -0.056 | 59.5 |
| 逐局方案差 (H1 − H2)：前推自身评分 对 实际血盾分差变化 | -44.0 | +26.7 | -0.015 | 0.013 | 71.3 |

## Sign accuracy

| 口径 | 正确 / 总数 | 正确率 |
|---|---:|---:|
| 单方案：预测变化的符号 = 实际符号（只计实际变化超过 5 的） | 38 / 71 | 54% |
| 逐局方案差：预测 (H1 − H2) 的符号 = 实际符号（实际有差异的局） | 6 / 31 | 19% |
| 逐局方案差：前推评分 (H1 − H2) 的符号 = 实际符号 | 6 / 31 | 19% |

## Did the forward model prefer the plan that really was better inside 64 loops?

| 前推评分更看好 | 64 loop 内实际更好 | 局数 | 含义 |
|---|---|---:|---|
| H1 的方案（最终获胜） | H1 的方案 | 3 | 评分与窗口内实际一致：前推并未看错，是 H2 的搜索没有采纳 H1 的方案（候选遗漏、阈值或先验），或两方案评分接近 |
| H1 的方案（最终获胜） | H2 的方案（或无差异） | 0 | 窗口内 H2 的方案确实占优：64 loop 的眼界看不到终局 |
| H2 的方案（最终落败） | H1 的方案 | 25 | 前推在 64 loop 内就判错：模型误差 |
| H2 的方案（最终落败） | H2 的方案（或无差异） | 13 | 评分与窗口内实际一致（都偏向 H2 方案），但窗口内的优势没有保持到终局 |

Inside the 64-loop window H2's plan was really ahead (by more than 5 HP+shields) in 3 of 41 games; the forward model's value preferred H2's plan in 38.

## Typical misjudgments (one class per game, first match wins)

| 类型 | 局数 | 窗口内有对局提前结束 | 64 loop 内实为 H2 方案占优 | 窗口内有原先未见的敌人进入视野 | 平均最大幅度误差（血盾） | 分岔拍距接管拍的中位数 |
|---|---:|---:|---:|---:|---:|---:|
| T2 后果晚于 64 loop：8 拍后两方案血盾差相同 | 10 | 0 | 0 | 7 | 77.7 | 0 |
| T3 排序反转：前推看好 H2 方案，64 loop 内实为更差 | 25 | 0 | 0 | 16 | 96.0 | 0 |
| T4b 排序正确，击杀时点错（谁在 64 loop 内倒下） | 3 | 0 | 2 | 3 | 26.7 | 0 |
| T5 排序正确，幅度失真（≥50 血盾） | 1 | 0 | 1 | 1 | 67.5 | 0 |
| T6 排序与幅度均正确 | 2 | 0 | 0 | 1 | 23.8 | 0 |

Projected deaths (either side, either plan) differ from the recorded deaths inside the window in 31 of 41 games.

## Examples: the 15 largest realized advantages and the 5 smallest (plans as five action ids, a = 10)

| 局 | 拍 | 存活 我/已知敌 | H1 方案 | H2 方案 | 预测 Δ H1 / H2 | 实际 Δ H1 / H2 | 前推评分 H1 / H2 | 类型 |
|---|---:|---|---|---|---:|---:|---:|---|
| 541 | 15 | 5/4 | 5 4 1 4 1 | 2 3 4 1 1 | +12 / +57 | -29 / -132 | +283 / +328 | T3 排序反转：前推看好 H2 方案，64 loop 内实为更差 |
| 244 | 9 | 5/4 | 2 4 3 4 5 | 2 2 5 4 2 | +38 / +142 | -13 / -109 | +265 / +369 | T3 排序反转：前推看好 H2 方案，64 loop 内实为更差 |
| 553 | 11 | 5/5 | 4 4 4 4 1 | 4 5 3 4 1 | -32 / -3 | +53 / -35 | -126 / -97 | T3 排序反转：前推看好 H2 方案，64 loop 内实为更差 |
| 187 | 9 | 5/4 | 1 9 2 1 5 | a 9 4 a a | +15 / +58 | -8 / -82 | +272 / +316 | T3 排序反转：前推看好 H2 方案，64 loop 内实为更差 |
| 257 | 11 | 5/4 | 1 4 4 4 1 | 3 3 3 3 5 | +70 / +99 | +31 / -43 | +508 / +576 | T3 排序反转：前推看好 H2 方案，64 loop 内实为更差 |
| 333 | 10 | 5/4 | 4 4 6 4 8 | 4 4 6 4 2 | +51 / +67 | +58 / -7 | +274 / +290 | T3 排序反转：前推看好 H2 方案，64 loop 内实为更差 |
| 204 | 15 | 5/5 | 4 4 4 4 3 | 2 5 4 3 3 | +22 / +50 | +79 / +16 | -32 / -4 | T3 排序反转：前推看好 H2 方案，64 loop 内实为更差 |
| 500 | 6 | 5/4 | 2 4 4 4 5 | 2 4 4 4 2 | +31 / +96 | +21 / -30 | +231 / +296 | T3 排序反转：前推看好 H2 方案，64 loop 内实为更差 |
| 344 | 16 | 5/4 | 4 4 7 4 5 | 1 2 7 4 5 | +40 / +86 | +93 / +43 | +273 / +319 | T3 排序反转：前推看好 H2 方案，64 loop 内实为更差 |
| 315 | 19 | 5/4 | 4 4 8 a 4 | 2 4 3 a 4 | +49 / +71 | +0 / -41 | +282 / +304 | T3 排序反转：前推看好 H2 方案，64 loop 内实为更差 |
| 366 | 13 | 5/4 | 2 4 9 4 1 | 2 1 9 4 1 | +27 / +39 | +23 / -18 | +211 / +223 | T3 排序反转：前推看好 H2 方案，64 loop 内实为更差 |
| 393 | 8 | 5/3 | 4 4 4 a 4 | 4 5 4 4 4 | +32 / +50 | +50 / +13 | +401 / +456 | T3 排序反转：前推看好 H2 方案，64 loop 内实为更差 |
| 525 | 11 | 5/5 | 8 8 8 8 2 | 8 8 8 2 2 | +20 / +56 | -19 / -55 | +32 / +68 | T3 排序反转：前推看好 H2 方案，64 loop 内实为更差 |
| 176 | 8 | 5/1 | 4 4 4 4 1 | 4 4 2 4 2 | +94 / +129 | +17 / -17 | +882 / +916 | T3 排序反转：前推看好 H2 方案，64 loop 内实为更差 |
| 577 | 14 | 5/2 | 2 2 4 4 4 | 3 4 4 4 4 | +58 / +85 | -5 / -38 | +633 / +700 | T3 排序反转：前推看好 H2 方案，64 loop 内实为更差 |
| 55 | 3 | 5/4 | 4 5 4 2 5 | 4 3 1 2 5 | +48 / +65 | +51 / +49 | +523 / +540 | T2 后果晚于 64 loop：8 拍后两方案血盾差相同 |
| 108 | 9 | 5/5 | 4 1 9 7 3 | 2 1 9 7 3 | +54 / +82 | +27 / +29 | +45 / +74 | T2 后果晚于 64 loop：8 拍后两方案血盾差相同 |
| 355 | 8 | 5/4 | 4 2 4 4 9 | 2 2 1 2 5 | +0 / +88 | +17 / +19 | +152 / +279 | T2 后果晚于 64 loop：8 拍后两方案血盾差相同 |
| 371 | 9 | 5/4 | 4 4 9 1 2 | 5 4 9 1 5 | -2 / +50 | +17 / +15 | +184 / +257 | T2 后果晚于 64 loop：8 拍后两方案血盾差相同 |
| 397 | 8 | 5/3 | a 4 1 4 1 | 4 4 1 1 1 | +61 / +126 | +13 / +13 | +710 / +775 | T2 后果晚于 64 loop：8 拍后两方案血盾差相同 |
## Control: the same procedure on games that H1 and H2 both won

| 量 | 主样本（H1 胜、H2 负，41 局） | 对照组（都胜，37 局可用，共 268 局，种子 1） |
|---|---:|---:|
| 前推评分更看好 H2 的方案 | 38 | 36 |
| 64 loop 内实际：H1 方案更好 / H2 方案更好 / 无差异 | 28 / 3 / 10 | 27 / 6 / 4 |
| 前推评分与窗口内实际一致（都看好 H1 方案） | 3 | 1 |
| 逐局方案差 预测均值 → 实际均值（血盾） | -32.1 → +26.7 | -32.2 → +20.7 |
| 逐局方案差 Pearson / Spearman | -0.122 / -0.056 | -0.251 / -0.157 |
| 逐局方案差符号正确率 | 6 / 31 | 6 / 33 |

