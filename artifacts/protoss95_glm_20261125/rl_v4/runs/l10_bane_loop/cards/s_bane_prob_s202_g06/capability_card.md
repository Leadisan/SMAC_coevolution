# 爆虫威胁响应技能能力卡

开发证据；不自动入库。多人同时掉血是代理指标，失去视野不记为确证击杀。

整局配对：600 局；K0 401 胜，K1 386 胜；救 19 / 丢 34。

## 接口与触发

{"executors": "schedule scope: all_live or threatened_units", "target": "currently visible enemy Banelings", "entry": "frozen JSON scheduler", "primitive_actions": "native legal 11-way action mask", "termination": "visible-threat exit, bounded duration, or episode end", "handover": "same frozen post_handover contract for K0 and K1"}

```json
{
  "K0": {
    "total_games": 600,
    "triggered_games": 192,
    "trigger_rate": 0.32,
    "windows": 207,
    "duration": {
      "mean": 3.3864734299516908,
      "median": 3.0,
      "p90": 6.0
    },
    "entry_unit_kind_counts": {
      "0": 348,
      "1": 358,
      "2": 192
    }
  },
  "K1": {
    "total_games": 600,
    "triggered_games": 192,
    "trigger_rate": 0.32,
    "windows": 222,
    "duration": {
      "mean": 4.657657657657658,
      "median": 3.0,
      "p90": 12.0
    },
    "entry_unit_kind_counts": {
      "0": 370,
      "1": 370,
      "2": 191
    }
  }
}
```

## 适用条件（按共同首次进入状态分层）

| 条件 | n | K0 | K1 | 救/丢/净 | p | 证据 |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| opening_cell=compact|has_baneling | 112 | 75 | 63 | 10/22/-12 | 0.0501 | uncertain |
| opening_cell=spread|has_baneling | 121 | 73 | 70 | 9/12/-3 | 0.6636 | uncertain |
| opening_cell=no_baneling | 367 | 253 | 253 | 0/0/0 | 1 | uncertain |
| entry_bane_dist=<=3.0 | 117 | 78 | 65 | 10/23/-13 | 0.03508 | negative |
| entry_bane_dist=(3.0,4.0] | 75 | 41 | 39 | 9/11/-2 | 0.8238 | uncertain |
| entry_bane_dist=>4.0 | 0 | 0 | 0 | 0/0/0 | 1 | uncertain_low_n |
| visible_bane_count=1 | 169 | 102 | 89 | 17/30/-13 | 0.07894 | uncertain |
| visible_bane_count=>=2 | 23 | 17 | 15 | 2/4/-2 | 0.6875 | uncertain |
| ready_hydras_at_entry=0 | 102 | 66 | 57 | 9/18/-9 | 0.1221 | uncertain |
| ready_hydras_at_entry=1 | 62 | 38 | 31 | 6/13/-7 | 0.1671 | uncertain |
| ready_hydras_at_entry=>=2 | 28 | 15 | 16 | 4/3/1 | 1 | uncertain |
| ally_clump_at_entry=<=2.5 | 180 | 112 | 100 | 19/31/-12 | 0.1189 | uncertain |
| ally_clump_at_entry=>2.5 | 12 | 7 | 4 | 0/3/-3 | 0.25 | uncertain_low_n |
| bane_killable_soon=yes | 20 | 9 | 12 | 3/0/3 | 0.25 | uncertain |
| bane_killable_soon=no | 172 | 110 | 92 | 16/34/-18 | 0.01535 | negative |

## 战术结果与行为画像

```json
{
  "K0": {
    "total_games": 600,
    "triggered_games": 192,
    "trigger_rate": 0.32,
    "windows": 207,
    "duration": {
      "mean": 3.3864734299516908,
      "median": 3.0,
      "p90": 6.0
    },
    "entry_unit_kind_counts": {
      "0": 348,
      "1": 358,
      "2": 192
    },
    "multi_hit_game_rate": 0.515625,
    "hydra_shot_rate": 0.3981776765375854,
    "hydra_shots": 874,
    "hydra_opportunities": 2195,
    "action_counts": {
      "attack_bane": 342,
      "attack_other": 357,
      "away_move": 960,
      "lateral_move": 287,
      "toward_move": 526,
      "stop": 176,
      "unknown_move": 0
    },
    "action_proportions": {
      "attack_bane": 0.12915407854984895,
      "attack_other": 0.13481873111782477,
      "away_move": 0.36253776435045315,
      "lateral_move": 0.10838368580060423,
      "toward_move": 0.1986404833836858,
      "stop": 0.06646525679758308,
      "unknown_move": 0.0
    },
    "action_opportunities": 2648,
    "termination_counts": {
      "bane_eliminated": 182,
      "timeout": 6,
      "episode_end": 12,
      "bane_exited": 7
    },
    "handover_attackable_mean": 0.32247863247863245,
    "end_live_delta_mean": -1.205128205128205,
    "confirmed_bane_eliminations": 0,
    "bane_distance_exits": 7,
    "unconfirmed_bane_disappearances": 182,
    "confirmed_bane_elimination_window_rate": 0.0,
    "bane_distance_exit_window_rate": 0.033816425120772944,
    "unconfirmed_disappearance_window_rate": 0.8792270531400966,
    "failure_stage_proxies": {
      "loss_with_window_casualty": 60,
      "loss_with_post_handover_casualty": 9,
      "later_or_unattributed_loss": 130
    }
  },
  "K1": {
    "total_games": 600,
    "triggered_games": 192,
    "trigger_rate": 0.32,
    "windows": 222,
    "duration": {
      "mean": 4.657657657657658,
      "median": 3.0,
      "p90": 12.0
    },
    "entry_unit_kind_counts": {
      "0": 370,
      "1": 370,
      "2": 191
    },
    "multi_hit_game_rate": 0.5260416666666666,
    "hydra_shot_rate": 0.34976708074534163,
    "hydra_shots": 901,
    "hydra_opportunities": 2576,
    "action_counts": {
      "attack_bane": 369,
      "attack_other": 466,
      "away_move": 1484,
      "lateral_move": 287,
      "toward_move": 750,
      "stop": 128,
      "unknown_move": 0
    },
    "action_proportions": {
      "attack_bane": 0.10591274397244546,
      "attack_other": 0.13375430539609645,
      "away_move": 0.425947187141217,
      "lateral_move": 0.08237657864523536,
      "toward_move": 0.21526980482204364,
      "stop": 0.03673938002296211,
      "unknown_move": 0.0
    },
    "action_opportunities": 3484,
    "termination_counts": {
      "bane_eliminated": 169,
      "bane_exited": 8,
      "timeout": 29,
      "episode_end": 16
    },
    "handover_attackable_mean": 0.30542071197411,
    "end_live_delta_mean": -1.4223300970873787,
    "confirmed_bane_eliminations": 0,
    "bane_distance_exits": 8,
    "unconfirmed_bane_disappearances": 169,
    "confirmed_bane_elimination_window_rate": 0.0,
    "bane_distance_exit_window_rate": 0.036036036036036036,
    "unconfirmed_disappearance_window_rate": 0.7612612612612613,
    "failure_stage_proxies": {
      "loss_with_window_casualty": 79,
      "later_or_unattributed_loss": 128,
      "loss_with_post_handover_casualty": 7
    }
  }
}
```

## 终止、交接与失败初筛

```json
{
  "K0": {
    "termination_counts": {
      "bane_eliminated": 182,
      "timeout": 6,
      "episode_end": 12,
      "bane_exited": 7
    },
    "handover_attackable_mean": 0.32247863247863245,
    "failure_stage_proxies": {
      "loss_with_window_casualty": 60,
      "loss_with_post_handover_casualty": 9,
      "later_or_unattributed_loss": 130
    }
  },
  "K1": {
    "termination_counts": {
      "bane_eliminated": 169,
      "bane_exited": 8,
      "timeout": 29,
      "episode_end": 16
    },
    "handover_attackable_mean": 0.30542071197411,
    "failure_stage_proxies": {
      "loss_with_window_casualty": 79,
      "later_or_unattributed_loss": 128,
      "loss_with_post_handover_casualty": 7
    }
  }
}
```

## 反例（最多五例）

```json
[
  {
    "sc2_seed": 314100060,
    "scenario_sha256": "472a94f2b6ed4037d4b9b4fd5198c9805dc86d9dbdf18b21835a66df0e701f9d",
    "opening_cell": "compact|has_baneling",
    "entry_features": {
      "ally_clump_at_entry": 2.9396088175129704,
      "ally_kinds": {
        "u0": 9,
        "u1": 105,
        "u3": 107,
        "u4": 107
      },
      "bane_killable_soon": false,
      "enemy_bane_min_hp": 30.0,
      "entry_bane_dist": 3.4205262752974153,
      "live_ally_count": 4,
      "opening_cell": "compact|has_baneling",
      "ready_hydras_at_entry": 1,
      "visible_bane_count": 1
    },
    "windows": [
      {
        "entry_step": 8,
        "end_step": 19,
        "duration_beats": 11,
        "reason": "bane_eliminated"
      }
    ],
    "key_hp_events": [
      {
        "step": 10,
        "units": [
          0,
          1
        ],
        "hp_delta": [
          -0.20466665923595428,
          -0.33885714411735535,
          0.0,
          0.0,
          0.0
        ]
      },
      {
        "step": 19,
        "units": [
          3,
          4
        ],
        "hp_delta": [
          0.0,
          0.0,
          0.0,
          -0.38866665959358215,
          -0.2074444442987442
        ]
      }
    ],
    "failure_stage_proxy": "loss_with_window_casualty",
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s202/w12/00360_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_prob_s202/eval_g06/w12/00360_000/episode.npz"
  },
  {
    "sc2_seed": 314100239,
    "scenario_sha256": "ddad5a0b7a0fe23bd8fea046b86df2b0101e9a56113b9355c2c66eb672d5c0b7",
    "opening_cell": "spread|has_baneling",
    "entry_features": {
      "ally_clump_at_entry": 1.188183487513608,
      "ally_kinds": {
        "u0": 9,
        "u1": 9,
        "u2": 105,
        "u3": 107,
        "u4": 107
      },
      "bane_killable_soon": false,
      "enemy_bane_min_hp": 30.0,
      "entry_bane_dist": 3.346846276720818,
      "live_ally_count": 5,
      "opening_cell": "spread|has_baneling",
      "ready_hydras_at_entry": 2,
      "visible_bane_count": 2
    },
    "windows": [
      {
        "entry_step": 13,
        "end_step": 20,
        "duration_beats": 7,
        "reason": "bane_eliminated"
      }
    ],
    "key_hp_events": [
      {
        "step": 17,
        "units": [
          1,
          4
        ],
        "hp_delta": [
          0.0,
          -1.0,
          0.0,
          0.0,
          -0.38733333349227905
        ]
      },
      {
        "step": 19,
        "units": [
          0,
          2
        ],
        "hp_delta": [
          -0.39933332800865173,
          0.0,
          -0.3408571481704712,
          0.0,
          0.0
        ]
      }
    ],
    "failure_stage_proxy": "loss_with_window_casualty",
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s202/w17/00539_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_prob_s202/eval_g06/w17/00539_000/episode.npz"
  },
  {
    "sc2_seed": 314000019,
    "scenario_sha256": "0a52f10549f472eed3a82b19de1a034e83e592a62b1be450547f0a2a43e8bda6",
    "opening_cell": "compact|has_baneling",
    "entry_features": {
      "ally_clump_at_entry": 0.6886806226401317,
      "ally_kinds": {
        "u0": 9,
        "u1": 105,
        "u2": 105,
        "u3": 105,
        "u4": 107
      },
      "bane_killable_soon": false,
      "enemy_bane_min_hp": 30.0,
      "entry_bane_dist": 1.4926814797538015,
      "live_ally_count": 5,
      "opening_cell": "compact|has_baneling",
      "ready_hydras_at_entry": 1,
      "visible_bane_count": 1
    },
    "windows": [
      {
        "entry_step": 11,
        "end_step": 23,
        "duration_beats": 12,
        "reason": "timeout"
      }
    ],
    "key_hp_events": [
      {
        "step": 24,
        "units": [
          2,
          3,
          4
        ],
        "hp_delta": [
          0.0,
          0.0,
          -1.0,
          -0.6937142610549927,
          -0.3883333206176758
        ]
      }
    ],
    "failure_stage_proxy": "loss_with_window_casualty",
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s202/w00/00019_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_prob_s202/eval_g06/w00/00019_000/episode.npz"
  },
  {
    "sc2_seed": 314000066,
    "scenario_sha256": "0f92312cb0c60c808ef4430b5b2304caf14f8694736834d5756125720fc90f67",
    "opening_cell": "compact|has_baneling",
    "entry_features": {
      "ally_clump_at_entry": 0.9378070163951622,
      "ally_kinds": {
        "u0": 9,
        "u2": 105,
        "u3": 105,
        "u4": 107
      },
      "bane_killable_soon": false,
      "enemy_bane_min_hp": 30.0,
      "entry_bane_dist": 2.4423228697287347,
      "live_ally_count": 4,
      "opening_cell": "compact|has_baneling",
      "ready_hydras_at_entry": 1,
      "visible_bane_count": 2
    },
    "windows": [
      {
        "entry_step": 12,
        "end_step": 16,
        "duration_beats": 4,
        "reason": "bane_eliminated"
      }
    ],
    "key_hp_events": [
      {
        "step": 16,
        "units": [
          2,
          3,
          4
        ],
        "hp_delta": [
          0.0,
          0.0,
          -0.3402857184410095,
          -1.0,
          -0.3875555694103241
        ]
      }
    ],
    "failure_stage_proxy": "loss_with_window_casualty",
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s202/w02/00066_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_prob_s202/eval_g06/w02/00066_000/episode.npz"
  },
  {
    "sc2_seed": 314000159,
    "scenario_sha256": "310d6721c342fd0f243833120ab82be2fbeb8f1cda95d462f92498cac2422151",
    "opening_cell": "compact|has_baneling",
    "entry_features": {
      "ally_clump_at_entry": 0.7321973777609452,
      "ally_kinds": {
        "u0": 9,
        "u1": 9,
        "u2": 105,
        "u3": 105,
        "u4": 107
      },
      "bane_killable_soon": false,
      "enemy_bane_min_hp": 18.0,
      "entry_bane_dist": 1.4396961484980093,
      "live_ally_count": 5,
      "opening_cell": "compact|has_baneling",
      "ready_hydras_at_entry": 0,
      "visible_bane_count": 1
    },
    "windows": [
      {
        "entry_step": 2,
        "end_step": 3,
        "duration_beats": 1,
        "reason": "bane_exited"
      },
      {
        "entry_step": 8,
        "end_step": 14,
        "duration_beats": 6,
        "reason": "episode_end"
      }
    ],
    "key_hp_events": [
      {
        "step": 3,
        "units": [
          1,
          2,
          3
        ],
        "hp_delta": [
          0.0,
          -1.0,
          -1.0,
          -1.0,
          0.0015555555000901222
        ]
      }
    ],
    "failure_stage_proxy": "loss_with_window_casualty",
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s202/w05/00159_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_prob_s202/eval_g06/w05/00159_000/episode.npz"
  }
]
```

## 未知区域

```json
[
  {
    "dimension": "opening_cell",
    "condition": "compact|has_baneling",
    "n": 112,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.21428571428571427,
      -0.008928571428571428
    ]
  },
  {
    "dimension": "opening_cell",
    "condition": "spread|has_baneling",
    "n": 121,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.09917355371900827,
      0.049586776859504134
    ]
  },
  {
    "dimension": "opening_cell",
    "condition": "no_baneling",
    "n": 367,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      0.0,
      0.0
    ]
  },
  {
    "dimension": "entry_bane_dist",
    "condition": "(3.0,4.0]",
    "n": 75,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.14666666666666667,
      0.09333333333333334
    ]
  },
  {
    "dimension": "entry_bane_dist",
    "condition": ">4.0",
    "n": 0,
    "reason": "n<15",
    "paired_difference_bootstrap95": null
  },
  {
    "dimension": "visible_bane_count",
    "condition": "1",
    "n": 169,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.15384615384615385,
      0.005917159763313609
    ]
  },
  {
    "dimension": "visible_bane_count",
    "condition": ">=2",
    "n": 23,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.30434782608695654,
      0.13043478260869565
    ]
  },
  {
    "dimension": "ready_hydras_at_entry",
    "condition": "0",
    "n": 102,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.18627450980392157,
      0.00980392156862745
    ]
  },
  {
    "dimension": "ready_hydras_at_entry",
    "condition": "1",
    "n": 62,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.24193548387096775,
      0.03225806451612903
    ]
  },
  {
    "dimension": "ready_hydras_at_entry",
    "condition": ">=2",
    "n": 28,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.14285714285714285,
      0.21428571428571427
    ]
  },
  {
    "dimension": "ally_clump_at_entry",
    "condition": "<=2.5",
    "n": 180,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.14444444444444443,
      0.016666666666666666
    ]
  },
  {
    "dimension": "ally_clump_at_entry",
    "condition": ">2.5",
    "n": 12,
    "reason": "n<15",
    "paired_difference_bootstrap95": [
      -0.5,
      0.0
    ]
  },
  {
    "dimension": "bane_killable_soon",
    "condition": "yes",
    "n": 20,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      0.0,
      0.3
    ]
  }
]
```

## 证据限制

```json
[
  "Strata and p values are exploratory; multiple comparisons do not automatically admit a skill.",
  "First-entry strata use common pre-action evidence; later windows are endogenous to each policy.",
  "Simultaneous HP losses are public proxies, not proof of Baneling splash causation.",
  "An unseen Baneling is not a confirmed kill; disappearance is reported as unknown.",
  "Cooldown resets are observed-shot proxies, not guaranteed damage or a causal damage attribution.",
  "Episode-end last transitions without a subsequent public frame are unobserved.",
  "Command directions describe chosen actions, not guaranteed physical displacement."
]
```
