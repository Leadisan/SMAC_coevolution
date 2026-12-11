# bc_g8k_h128（12 轮）纯神经 full_team 对冻结 G：100 组独立整局配对

评估目录 `../rl_v3/runs/eval_bc_g8k_nat`，100 组配对（200 局），模式 pure_full_team。同一开局上冻结 G 与纯神经 full_team 贪心各下一局；这些开局此前未使用过。

## 胜率配对

| 组 | 配对数 | G 胜 | G 胜率 | 纯神经胜 | 纯神经胜率 | 救回 | 丢胜 | 净 | 符号检验 p |
|---|---|---|---|---|---|---|---|---|---|
| 总体 | 100 | 97 | 97.0% | 65 | 65.0% | 1 | 33 | -32 | 0.000 |
| 进程 p1 | 20 | 19 | 95.0% | 15 | 75.0% | 0 | 4 | -4 | 0.125 |
| 进程 p2 | 20 | 20 | 100.0% | 13 | 65.0% | 0 | 7 | -7 | 0.016 |
| 进程 p3 | 20 | 19 | 95.0% | 12 | 60.0% | 0 | 7 | -7 | 0.016 |
| 进程 p4 | 20 | 20 | 100.0% | 11 | 55.0% | 0 | 9 | -9 | 0.004 |
| 进程 p5 | 20 | 19 | 95.0% | 14 | 70.0% | 1 | 6 | -5 | 0.125 |

| 组 | 配对数 | G 胜 | G 胜率 | 纯神经胜 | 纯神经胜率 | 救回 | 丢胜 | 净 | 符号检验 p |
|---|---|---|---|---|---|---|---|---|---|
| 分散出生 | 52 | 51 | 98.1% | 33 | 63.5% | 0 | 18 | -18 | 0.000 |
| 集中出生 | 48 | 46 | 95.8% | 32 | 66.7% | 1 | 15 | -14 | 0.001 |
| 难子群：分散出生且追猎者 ≥ 3 | 25 | 24 | 96.0% | 13 | 52.0% | 0 | 11 | -11 | 0.001 |
| 分散出生且追猎者 ≤ 2 | 27 | 27 | 100.0% | 20 | 74.1% | 0 | 7 | -7 | 0.016 |
| 含巨像 | 43 | 42 | 97.7% | 34 | 79.1% | 1 | 9 | -8 | 0.021 |
| 不含巨像 | 57 | 55 | 96.5% | 31 | 54.4% | 0 | 24 | -24 | 0.000 |

## 与 G 的首次分歧

| 指标 | 数值 |
|---|---|
| 在某一拍偏离了 G 的对局 | 100 of 100 |
| 首次分歧拍（1 起）中位数 | 1.0 |
| 前 10 拍就分歧 | 100 (100%) |
| 前 5 拍就分歧 | 99 (99%) |
| 从未偏离 G（整局命令完全相同） | 0 |
| 分歧前一致的拍数：合计 / 中位数 | 130 / 1.0 |
| 前缀结束时的情况 | first_action_difference 100 |

首次分歧拍的分布：1–2 拍 91 局，3–5 拍 8 局，6–10 拍 1 局，11–20 拍 0 局，> 20 拍 0 局。

首次分歧里各个单位的动作类型（单位·次）：集结期·west → north 23，集结期·该停却走 22，集结期·east → north 17，集结期·south → north 16，交战期·选靶 13，集结期·south → west 11，集结期·该走却停 11，集结期·east → south 11，集结期·north → west 8，交战期·放弃攻击 8，集结期·west → south 7，交战期·该走却停 7，交战期·west → north 6，交战期·east → south 6，交战期·该停却走 6，交战期·south → east 4，交战期·east → 攻击 4，交战期·east → north 4，交战期·north → 攻击 3，交战期·north → east 3，集结期·north → east 2，交战期·south → north 2，交战期·west → south 2，交战期·east → west 2，集结期·north → south 1，交战期·north → south 1，交战期·stop → 攻击 1，交战期·north → west 1，交战期·south → west 1。

| 组 | 配对数 | G 胜 | G 胜率 | 纯神经胜 | 纯神经胜率 | 救回 | 丢胜 | 净 | 符号检验 p |
|---|---|---|---|---|---|---|---|---|---|
| 首次分歧发生在交战期（有人已有合法攻击目标） | 33 | 31 | 93.9% | 26 | 78.8% | 1 | 6 | -5 | 0.125 |
| 首次分歧发生在集结期（无合法攻击目标） | 67 | 66 | 98.5% | 39 | 58.2% | 0 | 27 | -27 | 0.000 |

| 组 | 配对数 | G 胜 | G 胜率 | 纯神经胜 | 纯神经胜率 | 救回 | 丢胜 | 净 | 符号检验 p |
|---|---|---|---|---|---|---|---|---|---|
| 首次分歧在前 5 拍 | 99 | 96 | 97.0% | 64 | 64.6% | 1 | 33 | -32 | 0.000 |
| 首次分歧在 6–10 拍 | 1 | 1 | 100.0% | 1 | 100.0% | 0 | 0 | +0 | 1.000 |
| 首次分歧在 10 拍之后或从未分歧 | 0 | 0 | — | 0 | — | 0 | 0 | — | — |

纯神经在全部 100 局里与“G 在它自己的轨迹上的建议”不同的单位·拍共 11341 个，按类型：该走却停 1813，south → 攻击 958，south → north 844，west → 攻击 784，north → 攻击 702，south → west 621，east → north 563，south → east 561，east → 攻击 553，west → north 499，选靶 467，west → south 421，north → west 412，east → west 352，放弃攻击 317，该停却走 289，north → south 277，east → south 266，west → east 236，north → east 235，stop → 攻击 171。

## G 胜而纯神经负的对局：首次分歧逐局核查

共 33 局。下面列出前 5 局（按进程与序号）。“阶段”按当拍公开状态判断：G 这边有存活单位存在合法攻击目标记为交战期，否则为集结期。

- **p1 第 2 局（种子 327800001，分散出生，阵容 追猎 3 狂热 2 巨像 0）**：G 胜（83 拍），纯神经 loss（82 拍）。首次分歧在第 1 拍，集结期。当拍有 1 个单位与 G 不同：zealot u0：G stop → 纯神经 west（该停却走）。
  - 交战期里第一次不听 G 的建议（在纯神经自己的轨迹上）：第 13 拍（首次接敌是第 13 拍），zealot u1：G 建议 east → 纯神经 south（east → south）；stalker u2：G 建议 east → 纯神经 stop（该走却停）；stalker u3：G 建议 east → 纯神经 stop（该走却停）。
  - 之后：纯神经整局有 28 拍与 G 在它自己轨迹上的建议不同（该走却停 23，west → 攻击 5，west → north 4，north → east 4，该停却走 3，east → north 2，选靶 2，north → west 1，east → south 1，north → 攻击 1，放弃攻击 1，west → east 1，south → 攻击 1，south → east 1）；首次减员在第 22 拍（G 的那局第 25 拍）。
- **p1 第 6 局（种子 327800005，分散出生，阵容 追猎 3 狂热 2 巨像 0）**：G 胜（54 拍），纯神经 loss（66 拍）。首次分歧在第 1 拍，集结期。当拍有 1 个单位与 G 不同：stalker u4：G stop → 纯神经 west（该停却走）。
  - 交战期里第一次不听 G 的建议（在纯神经自己的轨迹上）：第 12 拍（首次接敌是第 12 拍），zealot u0：G 建议 east → 纯神经 west（east → west）；zealot u1：G 建议 east → 纯神经 stop（该走却停）；stalker u2：G 建议 east → 纯神经 stop（该走却停）；stalker u3：G 建议 attack → 纯神经 stop（放弃攻击 → stop）；stalker u4：G 建议 north → 纯神经 stop（该走却停）。
  - 之后：纯神经整局有 55 拍与 G 在它自己轨迹上的建议不同（该走却停 30，north → south 18，west → south 12，放弃攻击 6，west → 攻击 6，选靶 6，north → east 6，south → 攻击 6，该停却走 4，south → north 3，north → 攻击 3，north → west 3，stop → 攻击 3，east → north 2，south → east 2，east → 攻击 2，south → west 1，east → west 1，west → east 1）；首次减员在第 27 拍（G 的那局第 23 拍）。
- **p1 第 8 局（种子 327800007，集中出生，阵容 追猎 1 狂热 4 巨像 0）**：G 胜（92 拍），纯神经 loss（77 拍）。首次分歧在第 1 拍，集结期。当拍有 2 个单位与 G 不同：zealot u0：G east → 纯神经 north（east → north）；stalker u4：G west → 纯神经 north（west → north）。
  - 交战期里第一次不听 G 的建议（在纯神经自己的轨迹上）：第 15 拍（首次接敌是第 15 拍），zealot u0：G 建议 east → 纯神经 north（east → north）；zealot u1：G 建议 south → 纯神经 west（south → west）；zealot u2：G 建议 east → 纯神经 north（east → north）；zealot u3：G 建议 east → 纯神经 north（east → north）。
  - 之后：纯神经整局有 70 拍与 G 在它自己轨迹上的建议不同（west → east 41，east → north 33，south → north 26，south → west 24，south → east 22，north → 攻击 17，west → north 10，放弃攻击 9，west → south 9，选靶 6，east → 攻击 6，east → west 5，south → 攻击 5，west → 攻击 2，north → east 2，east → south 1，该走却停 1，stop → 攻击 1）；首次减员在第 40 拍（G 的那局第 22 拍）。
- **p1 第 13 局（种子 327800012，集中出生，阵容 追猎 2 狂热 2 巨像 1）**：G 胜（58 拍），纯神经 loss（56 拍）。首次分歧在第 1 拍，集结期。当拍有 3 个单位与 G 不同：zealot u1：G east → 纯神经 south（east → south）；zealot u2：G east → 纯神经 south（east → south）；stalker u4：G north → 纯神经 south（north → south）。
  - 交战期里第一次不听 G 的建议（在纯神经自己的轨迹上）：第 3 拍（首次接敌是第 3 拍），zealot u1：G 建议 west → 纯神经 south（west → south）；zealot u2：G 建议 west → 纯神经 south（west → south）；stalker u4：G 建议 west → 纯神经 south（west → south）。
  - 之后：纯神经整局有 37 拍与 G 在它自己轨迹上的建议不同（east → 攻击 17，north → 攻击 12，west → south 8，south → 攻击 5，east → south 4，south → east 4，放弃攻击 4，north → south 2，该走却停 2，west → 攻击 2，east → north 2，stop → 攻击 1，south → north 1，选靶 1）；首次减员在第 11 拍（G 的那局第 24 拍）。
- **p2 第 1 局（种子 327810000，集中出生，阵容 追猎 4 狂热 1 巨像 0）**：G 胜（52 拍），纯神经 loss（81 拍）。首次分歧在第 1 拍，交战期。当拍有 2 个单位与 G 不同：stalker u1：G attack → 纯神经 attack（选靶（攻击对象不同））；stalker u3：G attack → 纯神经 attack（选靶（攻击对象不同））。
  - 交战期里第一次不听 G 的建议（在纯神经自己的轨迹上）：第 1 拍（首次接敌是第 1 拍），stalker u1：G 建议 attack → 纯神经 attack（选靶（攻击对象不同））；stalker u3：G 建议 attack → 纯神经 attack（选靶（攻击对象不同））。
  - 之后：纯神经整局有 68 拍与 G 在它自己轨迹上的建议不同（west → 攻击 24，选靶 19，south → north 15，east → 攻击 13，north → 攻击 13，east → south 12，east → north 10，south → east 7，west → north 6，north → east 4，该走却停 4，north → south 3，south → 攻击 2，该停却走 2，west → east 1）；首次减员在第 17 拍（G 的那局第 18 拍）。

