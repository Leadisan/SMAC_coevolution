# 爆虫威胁响应技能能力卡

开发证据；不自动入库。多人同时掉血是代理指标，失去视野不记为确证击杀。

整局配对：600 局；K0 401 胜，K1 387 胜；救 16 / 丢 30。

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
    "windows": 215,
    "duration": {
      "mean": 4.413953488372093,
      "median": 3.0,
      "p90": 11.599999999999994
    },
    "entry_unit_kind_counts": {
      "0": 363,
      "1": 361,
      "2": 193
    }
  }
}
```

## 适用条件（按共同首次进入状态分层）

| 条件 | n | K0 | K1 | 救/丢/净 | p | 证据 |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| opening_cell=compact|has_baneling | 112 | 75 | 69 | 10/16/-6 | 0.3269 | uncertain |
| opening_cell=spread|has_baneling | 121 | 73 | 65 | 6/14/-8 | 0.1153 | uncertain |
| opening_cell=no_baneling | 367 | 253 | 253 | 0/0/0 | 1 | uncertain |
| entry_bane_dist=<=3.0 | 117 | 78 | 68 | 9/19/-10 | 0.08716 | uncertain |
| entry_bane_dist=(3.0,4.0] | 75 | 41 | 37 | 7/11/-4 | 0.4807 | uncertain |
| entry_bane_dist=>4.0 | 0 | 0 | 0 | 0/0/0 | 1 | uncertain_low_n |
| visible_bane_count=1 | 169 | 102 | 92 | 15/25/-10 | 0.1539 | uncertain |
| visible_bane_count=>=2 | 23 | 17 | 13 | 1/5/-4 | 0.2188 | uncertain |
| ready_hydras_at_entry=0 | 102 | 66 | 59 | 11/18/-7 | 0.2649 | uncertain |
| ready_hydras_at_entry=1 | 62 | 38 | 30 | 3/11/-8 | 0.05737 | uncertain |
| ready_hydras_at_entry=>=2 | 28 | 15 | 16 | 2/1/1 | 1 | uncertain |
| ally_clump_at_entry=<=2.5 | 180 | 112 | 101 | 16/27/-11 | 0.1263 | uncertain |
| ally_clump_at_entry=>2.5 | 12 | 7 | 4 | 0/3/-3 | 0.25 | uncertain_low_n |
| bane_killable_soon=yes | 20 | 9 | 10 | 1/0/1 | 1 | uncertain |
| bane_killable_soon=no | 172 | 110 | 95 | 15/30/-15 | 0.0357 | negative |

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
    "windows": 215,
    "duration": {
      "mean": 4.413953488372093,
      "median": 3.0,
      "p90": 11.599999999999994
    },
    "entry_unit_kind_counts": {
      "0": 363,
      "1": 361,
      "2": 193
    },
    "multi_hit_game_rate": 0.515625,
    "hydra_shot_rate": 0.3830313014827018,
    "hydra_shots": 930,
    "hydra_opportunities": 2428,
    "action_counts": {
      "attack_bane": 458,
      "attack_other": 489,
      "away_move": 1394,
      "lateral_move": 187,
      "toward_move": 669,
      "stop": 100,
      "unknown_move": 0
    },
    "action_proportions": {
      "attack_bane": 0.1389141643918714,
      "attack_other": 0.1483166515013649,
      "away_move": 0.42280861389141644,
      "lateral_move": 0.056718228692750984,
      "toward_move": 0.20291173794358508,
      "stop": 0.030330603579011222,
      "unknown_move": 0.0
    },
    "action_opportunities": 3297,
    "termination_counts": {
      "bane_eliminated": 177,
      "timeout": 19,
      "episode_end": 14,
      "bane_exited": 5
    },
    "handover_attackable_mean": 0.3018242122719735,
    "end_live_delta_mean": -1.3930348258706469,
    "confirmed_bane_eliminations": 0,
    "bane_distance_exits": 5,
    "unconfirmed_bane_disappearances": 177,
    "confirmed_bane_elimination_window_rate": 0.0,
    "bane_distance_exit_window_rate": 0.023255813953488372,
    "unconfirmed_disappearance_window_rate": 0.8232558139534883,
    "failure_stage_proxies": {
      "loss_with_window_casualty": 75,
      "later_or_unattributed_loss": 130,
      "loss_with_post_handover_casualty": 8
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
      "bane_eliminated": 177,
      "timeout": 19,
      "episode_end": 14,
      "bane_exited": 5
    },
    "handover_attackable_mean": 0.3018242122719735,
    "failure_stage_proxies": {
      "loss_with_window_casualty": 75,
      "later_or_unattributed_loss": 130,
      "loss_with_post_handover_casualty": 8
    }
  }
}
```

## 反例（最多五例）

```json
[
  {
    "sc2_seed": 314100051,
    "scenario_sha256": "0011d9aa5c0ddea15cc63a9cdfec6e0203f384b27739ade1451883ca9337eed8",
    "opening_cell": "spread|has_baneling",
    "entry_features": {
      "ally_clump_at_entry": 0.9699077275699971,
      "ally_kinds": {
        "u0": 9,
        "u1": 105,
        "u2": 105,
        "u3": 107,
        "u4": 107
      },
      "bane_killable_soon": false,
      "enemy_bane_min_hp": 30.0,
      "entry_bane_dist": 1.7582400291200295,
      "live_ally_count": 5,
      "opening_cell": "spread|has_baneling",
      "ready_hydras_at_entry": 0,
      "visible_bane_count": 1
    },
    "windows": [
      {
        "entry_step": 16,
        "end_step": 19,
        "duration_beats": 3,
        "reason": "bane_eliminated"
      }
    ],
    "key_hp_events": [
      {
        "step": 17,
        "units": [
          0,
          2
        ],
        "hp_delta": [
          -1.0,
          0.0037142857909202576,
          -0.33885714411735535,
          0.0,
          -0.1317777782678604
        ]
      },
      {
        "step": 19,
        "units": [
          1,
          2
        ],
        "hp_delta": [
          0.0,
          -0.7391428351402283,
          -0.3391428589820862,
          0.0,
          -0.13188889622688293
        ]
      }
    ],
    "failure_stage_proxy": "loss_with_window_casualty",
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s101/w11/00351_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_init/eval_g00/w11/00351_000/episode.npz"
  },
  {
    "sc2_seed": 314000009,
    "scenario_sha256": "787491e130fe44399e4765b03cb6a7823e217ee2623d287bf4296db1ba35302b",
    "opening_cell": "spread|has_baneling",
    "entry_features": {
      "ally_clump_at_entry": 1.0211762825291228,
      "ally_kinds": {
        "u0": 9,
        "u1": 105,
        "u2": 107,
        "u3": 107,
        "u4": 107
      },
      "bane_killable_soon": false,
      "enemy_bane_min_hp": 30.0,
      "entry_bane_dist": 2.3272580432775385,
      "live_ally_count": 5,
      "opening_cell": "spread|has_baneling",
      "ready_hydras_at_entry": 1,
      "visible_bane_count": 1
    },
    "windows": [
      {
        "entry_step": 9,
        "end_step": 11,
        "duration_beats": 2,
        "reason": "bane_eliminated"
      }
    ],
    "key_hp_events": [
      {
        "step": 11,
        "units": [
          0,
          4
        ],
        "hp_delta": [
          -1.0,
          0.0,
          0.0,
          0.0,
          -0.3875555694103241
        ]
      }
    ],
    "failure_stage_proxy": "loss_with_window_casualty",
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s101/w00/00009_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_init/eval_g00/w00/00009_000/episode.npz"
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
        "end_step": 13,
        "duration_beats": 2,
        "reason": "bane_eliminated"
      }
    ],
    "key_hp_events": [
      {
        "step": 13,
        "units": [
          0,
          1,
          2,
          3
        ],
        "hp_delta": [
          -0.6016666889190674,
          -1.0,
          -1.0,
          -1.0,
          0.0
        ]
      }
    ],
    "failure_stage_proxy": "loss_with_window_casualty",
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s101/w00/00019_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_init/eval_g00/w00/00019_000/episode.npz"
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
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s101/w02/00066_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_init/eval_g00/w02/00066_000/episode.npz"
  },
  {
    "sc2_seed": 314000086,
    "scenario_sha256": "885a6f7854655725812425be41efd826054d274af9e3e4e60b9bd0af75e84c7f",
    "opening_cell": "compact|has_baneling",
    "entry_features": {
      "ally_clump_at_entry": 0.7239399146338029,
      "ally_kinds": {
        "u1": 105,
        "u2": 105,
        "u3": 105,
        "u4": 107
      },
      "bane_killable_soon": false,
      "enemy_bane_min_hp": 30.0,
      "entry_bane_dist": 3.0139054397907032,
      "live_ally_count": 4,
      "opening_cell": "compact|has_baneling",
      "ready_hydras_at_entry": 0,
      "visible_bane_count": 1
    },
    "windows": [
      {
        "entry_step": 11,
        "end_step": 23,
        "duration_beats": 12,
        "reason": "bane_eliminated"
      }
    ],
    "key_hp_events": [
      {
        "step": 23,
        "units": [
          2,
          3
        ],
        "hp_delta": [
          0.0,
          0.0,
          -0.895714282989502,
          -1.0,
          0.0015555555000901222
        ]
      }
    ],
    "failure_stage_proxy": "loss_with_window_casualty",
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s101/w02/00086_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_init/eval_g00/w02/00086_000/episode.npz"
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
      -0.14285714285714285,
      0.03593749999999878
    ]
  },
  {
    "dimension": "opening_cell",
    "condition": "spread|has_baneling",
    "n": 121,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.14049586776859505,
      0.0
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
    "condition": "<=3.0",
    "n": 117,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.1794871794871795,
      0.0
    ]
  },
  {
    "dimension": "entry_bane_dist",
    "condition": "(3.0,4.0]",
    "n": 75,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.16,
      0.05333333333333334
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
      -0.1301775147928994,
      0.01775147928994083
    ]
  },
  {
    "dimension": "visible_bane_count",
    "condition": ">=2",
    "n": 23,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.391304347826087,
      0.0
    ]
  },
  {
    "dimension": "ready_hydras_at_entry",
    "condition": "0",
    "n": 102,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.17647058823529413,
      0.029411764705882353
    ]
  },
  {
    "dimension": "ready_hydras_at_entry",
    "condition": "1",
    "n": 62,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.24193548387096775,
      -0.016129032258064516
    ]
  },
  {
    "dimension": "ready_hydras_at_entry",
    "condition": ">=2",
    "n": 28,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.07142857142857142,
      0.14285714285714285
    ]
  },
  {
    "dimension": "ally_clump_at_entry",
    "condition": "<=2.5",
    "n": 180,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.13333333333333333,
      0.011111111111111112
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
      0.15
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
