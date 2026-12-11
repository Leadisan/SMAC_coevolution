# nat1 games 1..1000: routability of frozen G versus PPO g22 from the takeover beat

The takeover beat is the first beat in which frozen G's public scheduler reports combat (the neural policy's first decision). 1000 games have one; 0 ended before any takeover and are G's games for every model (G wins 0 of them, counted as routed to G).
Before that beat every model executes G: same takeover step in 2000/2000 and identical command prefix in 2000/2000 comparisons of BC and g10 with g22.
Features: 10 opening parameters (spawn spacing, rosters) and 33 of the beat observation and the commands of the beat before it, 43 in all. No enemy visible at the beat in 180 games. Labels over all 1000 games: G 912, BC 836, g10 863, g22 875 wins; oracle over G and g22 960.

Protocol: 5-fold CV stratified on the four outcome patterns, inner 3-fold CV for every regularisation choice on the training part only, 5 repeats with different fold assignments. A game is routed to g22 when P(g22 wins | beat) > P(G wins | beat), both out-of-fold.

## Table: held-out routing (mean over 5 repeats; min-max of the routed total)

| 特征 | 模型 | 留出路由总胜率 /1000（最小–最大） | 路由到 g22 的局数 | 对 G 912：救/丢/净/p | 对 g22 875：救/丢/净/p | 占 oracle 差距（960−912=48） | AUROC：G 胜 | g22 胜 | G 胜局中识别 g22 失手 | G 负局中识别 g22 救回 | Brier G / g22 | ECE G / g22 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 全部 | Logistic 回归 | 907.0（902–913） | 330 | 10.6 / 15.6 / -5.0 / 0.541 | 69.4 / 37.4 / +32.0 | -10% | 0.681 | 0.690 | 0.659 | 0.713 | 0.0772 / 0.1040 | 0.010 / 0.014 |
| 全部 | 浅层梯度提升 | 908.6（902–914） | 332 | 12.0 / 15.4 / -3.4 / 0.597 | 69.6 / 36.0 / +33.6 | -7% | 0.708 | 0.756 | 0.744 | 0.698 | 0.0760 / 0.0980 | 0.014 / 0.021 |
| 全部 | 单棵决策树（深度 2） | 911.0（911–911） | 157 | 12.0 / 13.0 / -1.0 / 1.000 | 72.0 / 36.0 / +36.0 | -2% | 0.648 | 0.607 | 0.564 | 0.655 | 0.0783 / 0.1065 | 0.021 / 0.029 |
| 仅开局参数 | Logistic 回归 | 911.4（908–914） | 154 | 5.8 / 6.4 / -0.6 / 0.804 | 78.6 / 42.2 / +36.4 | -1% | 0.575 | 0.593 | 0.605 | 0.561 | 0.0798 / 0.1081 | 0.011 / 0.013 |
| 仅开局参数 | 浅层梯度提升 | 909.6（907–915） | 191 | 9.0 / 11.4 / -2.4 / 0.629 | 73.6 / 39.0 / +34.6 | -5% | 0.582 | 0.602 | 0.592 | 0.611 | 0.0801 / 0.1079 | 0.009 / 0.011 |
| 仅开局参数 | 单棵决策树（深度 2） | 900.0（900–900） | 276 | 10.0 / 22.0 / -12.0 / 0.050 | 63.0 / 38.0 / +25.0 | -25% | 0.527 | 0.539 | 0.546 | 0.485 | 0.0817 / 0.1112 | 0.025 / 0.025 |
| 仅该拍观测与历史 | Logistic 回归 | 905.4（901–909） | 316 | 10.2 / 16.8 / -6.6 / 0.503 | 68.2 / 37.8 / +30.4 | -14% | 0.685 | 0.687 | 0.655 | 0.705 | 0.0774 / 0.1038 | 0.011 / 0.016 |
| 仅该拍观测与历史 | 浅层梯度提升 | 907.6（905–910） | 319 | 12.0 / 16.4 / -4.4 / 0.608 | 68.6 / 36.0 / +32.6 | -9% | 0.709 | 0.758 | 0.745 | 0.700 | 0.0759 / 0.0978 | 0.009 / 0.022 |
| 仅该拍观测与历史 | 单棵决策树（深度 2） | 911.0（911–911） | 157 | 12.0 / 13.0 / -1.0 / 1.000 | 72.0 / 36.0 / +36.0 | -2% | 0.648 | 0.607 | 0.564 | 0.655 | 0.0783 / 0.1065 | 0.021 / 0.029 |

Reference: always G = 912; always g22 = 875; oracle = 960. Game bootstrap (2000 resamples) of the first repeat with all features, 95% interval: logistic [884, 920], boosting [894, 928].

## Readable single trees fitted on all 1000 games with a takeover beat (a description of the data, not a held-out score)

P(G wins):

```
|--- ally_effective_health <= 714.50
|   |--- ally_shield <= 243.50
|   |   |--- class: True
|   |--- ally_shield >  243.50
|   |   |--- class: True
|--- ally_effective_health >  714.50
|   |--- hp_balance <= 0.01
|   |   |--- class: True
|   |--- hp_balance >  0.01
|   |   |--- class: True
```

P(g22 wins):

```
|--- enemy_share_of_visible_hp <= 0.51
|   |--- ally_health <= 413.00
|   |   |--- class: True
|   |--- ally_health >  413.00
|   |   |--- class: True
|--- enemy_share_of_visible_hp >  0.51
|   |--- class: False
```

## Reliability of the routing score P(g22 wins) − P(G wins), out-of-fold (boosting, all features, first repeat)

| 按分数等分的十档（分数范围） | 局数 | 实际 g22 胜 − G 胜 | 路由到 g22 | 路由后胜局 | G 胜局 | g22 胜局 |
|---|---:|---:|---:|---:|---:|---:|
| -0.522 … -0.124 | 100 | -23 | 0 | 82 | 82 | 59 |
| -0.122 … -0.069 | 100 | -9 | 0 | 92 | 92 | 83 |
| -0.069 … -0.047 | 100 | -3 | 0 | 94 | 94 | 91 |
| -0.047 … -0.032 | 100 | -2 | 0 | 91 | 91 | 89 |
| -0.032 … -0.021 | 100 | +1 | 0 | 92 | 92 | 93 |
| -0.021 … -0.013 | 100 | +0 | 0 | 91 | 91 | 91 |
| -0.012 … -0.004 | 100 | -2 | 0 | 95 | 95 | 93 |
| -0.004 … +0.009 | 100 | -1 | 69 | 92 | 94 | 93 |
| +0.009 … +0.028 | 100 | +2 | 100 | 94 | 92 | 94 |
| +0.028 … +0.192 | 100 | +0 | 100 | 89 | 89 | 89 |

## Four opening cells, same routing (held-out decisions of that repeat)

| 格 | 局数 | G 胜 | g22 胜 | 路由到 g22 | 路由后胜 | 对 G：救 / 丢 / 净 |
|---|---:|---:|---:|---:|---:|---:|
| 集中·无巨像 | 284 | 255 | 251 | 93 | 257 | 6 / 4 / +2 |
| 集中·有巨像 | 207 | 198 | 180 | 21 | 196 | 0 / 2 / -2 |
| 分散·无巨像 | 301 | 265 | 264 | 130 | 267 | 6 / 4 / +2 |
| 分散·有巨像 | 208 | 194 | 180 | 25 | 192 | 1 / 3 / -2 |

Took 89 s, 2026-12-06 14:22:27.
