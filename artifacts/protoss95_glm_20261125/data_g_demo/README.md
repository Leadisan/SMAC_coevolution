# data_g_demo：冻结部署 G 的纯净演示集

**用途**：给 `rl_v3/` 的模仿学习提供“G 会怎么做”的逐拍演示，同时作为回归基准（新策略未训练或关闭技能时必须逐命令复现这里的数据）。

**唯一来源**：冻结臂 `trials/arms/k_kiteafter.json` —— `skills/support14.py`，`variant="hold=on|p_f_len=64|enroute=always|hold_muster=on|contact=1|combat=kite"`。
采集器 `trials/gdemo.py` 每次运行都先核对该臂的模块、变体和全部 128 个源文件的哈希，不一致就拒绝运行。这里没有任何其他部署的数据。

## 两个子集

| 子集 | 局数 | 开局 | 开局清单 |
|---|---:|---|---|
| `nat/` | 4000 | 自然开局，种子 320000000–320003999（连续） | `trials/manifests/gdemo_nat.json` |
| `hard/` | 4000 | 难子群富集：从种子 320100000–320123999 共 24000 个自然开局里，取“追猎者 ≥3 且分散出生”的前 4000 个（口径同 `trials/enrich.py`，共 4741 个符合） | `trials/manifests/gdemo_hard.json` |

种子段 320000000 起此前从未使用，与 dev1–5、sh1、sh2、nat1、final1–5 以及旧的强化学习种子段 310000000–319999999 都不重叠。取用到的和抽取过的全部种子都已写入 `trials/used_seeds.json`，之后的面板工具会拒绝再用。

**重要**：一局的开局是“它在所属清单里的那条记录”（清单的第 k 次抽样），不是“用该局的 sc2_seed 单独生成一局”。要重放某一局，必须用清单里的记录（`trials/gdemo.py check` 就是这样做的）。

## 文件与读取

每个子集目录下是 `part_<工作进程>_<序号>.npz`，每片至多 25 局，按清单顺序。用 `load.py` 读：

```python
import load                                   # 在本目录下
for g in load.games('nat'):                   # 或 'hard'；load.games('nat', seeds={320000007}) 只取指定种子
    g['exec']            # int8   [T,5]  G 给出的命令（本集合里恒等于 g['base']）
    g['legal']           # uint8  [T,5,11] 合法动作掩码
    g['ally']            # float32 [T,5,9]
    g['enemy']           # float32 [T,5,7]
    g['outcome']         # 'win' / 'loss' / ...
load.summary('nat')      # 局数、胜场、胜率、平均拍数
```

### 每局一个值的字段

| 键 | 类型 | 含义 |
|---|---|---|
| `len` | int32 | 决策拍数 T |
| `seed` | int64 | 开局的 sc2_seed |
| `sha` | str | 开局参数的哈希（与清单记录一致） |
| `outcome` | str | 终局：`win`、`loss`，平局/超时为其他取值 |
| `reward` | float32 | 环境回报 |
| `dead_allies`, `dead_enemies` | int8 | 终局时双方阵亡数 |
| `beat_of_last` | int16 | 最后一拍的序号 |
| `roster` | int8[3] | 我方 狂热者 / 追猎者 / 巨像 数量（双方相同） |
| `spawn_ally`, `spawn_enemy` | float32[5,2] | 双方出生位置，顺序与阵容列表一致 |
| `dispersed` | uint8 | 1 = 分散出生（我方出生位置最大间距 > 6） |

### 逐拍字段（沿拍轴拼接；第 k 局占 `[sum(len[:k]), sum(len[:k+1]))`）

| 键 | 类型 | 含义 |
|---|---|---|
| `ally` | float32[·,5,9] | 依次为 unit_type_id、x、y、health、shield、weapon_cooldown_loops（未报告为 −1）、alive(0/1)、energy、radius |
| `enemy` | float32[·,5,7] | 依次为 unit_type_id、x、y、health、shield、visible(0/1)、radius。**不可见的敌人整行是 0：意思是“未知”，不是死亡** |
| `legal` | uint8[·,5,11] | 0 无操作（仅阵亡时合法）、1 停、2/3/4/5 北/南/东/西、6+j 攻击 e{j} |
| `base` | int8[·,5] | **G 的输出命令**（新架构里的 base_action） |
| `exec` | int8[·,5] | **实际执行的命令**（exec_action）。本集合里逐拍断言 `exec == base` |
| `dist` | float32[·,5,5] | 我方 i 到可见敌人 j 的中心距离（不可见为 0） |
| `reach` | float32[·,5,5] | 我方 i 对敌人 j 的**武器射程，不含半径**（狂热者 0.1、追猎者 6、巨像 7；不可见为 0）。真实可打到的中心距离 = `reach + radius_i + radius_j` |
| `limit` | float32[·,5] | 游戏允许下攻击命令的中心距离上限（狂热者 2、追猎者 6、巨像 7） |
| `flags` | uint8[·,5,5] | 位 1：我方 i 在自身真实射程内能打到敌人 j；位 2：我方 i 在敌人 j 的真实射程内；位 4：掩码允许 i 攻击 j。不可见为 0 |
| `move` | float16[·,5,4,2] | 移动命令 2/3/4/5 的**下令目标点**（距当前位置 2 格），不是实际位移；该移动不合法时为 NaN。实测每拍位移：追猎者 1.48、狂热者 1.12、巨像 1.12 |
| `beat` | int16[·] | 决策拍序号（200 − 剩余步数） |
| `phase` | int8[·] | G 内部阶段：0 集结、1 交战、−1 其他。由公开信息确定性推出，仅供分析参考，新策略的特征不应依赖它 |

兵种 id：狂热者 73、追猎者 74、巨像 4。满血盾：150 / 160 / 350。坐标为 SC2 世界坐标，北为 +y，东为 +x，地图 32×32。

## 自检（必须通过才算可用）

`python3 trials/gdemo.py check 20 20261127`：从两个子集随机抽 20 局，用冻结跑法（`trials/run.py play`，臂 `k_kiteafter`）重放同一开局，逐拍比对命令。完整输出在 `consistency_check.txt`，结论一行：

```
consistency check: 20 games, 1317 beats, 0 commands differ (frozen runner via run.py play vs. the sampler's G)
```

## 统计（`python3 trials/gdemo.py stats`）

| 子集 | 局数 | 胜 | 胜率 | 未胜（其中平局/超时） | 平均拍数 | 磁盘 |
|---|---:|---:|---:|---:|---:|---:|
| `nat` | 4000 | 3593 | 89.83% | 407（8） | 62.3 | 22.6 MB |
| `hard` | 4000 | 3275 | 81.88% | 725（20） | 68.9 | 22.7 MB |

合计 45.3 MB。本目录所在的数据盘剩余约 136 GB。

## 注意

- 这里的胜率是 G 在**这两批开局**上的成绩，不要拿去和别的批次比高低。
- 平局/超时计入未胜。
- `nat` 的 4000 个种子连续；`hard` 的种子是从 24000 个里筛出来的，不连续。
