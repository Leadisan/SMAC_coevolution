# 爆虫威胁响应技能能力卡

开发证据；不自动入库。多人同时掉血是代理指标，失去视野不记为确证击杀。

整局配对：600 局；K0 401 胜，K1 385 胜；救 17 / 丢 33。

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
    "windows": 217,
    "duration": {
      "mean": 4.6728110599078345,
      "median": 3.0,
      "p90": 12.0
    },
    "entry_unit_kind_counts": {
      "0": 359,
      "1": 364,
      "2": 191
    }
  }
}
```

## 适用条件（按共同首次进入状态分层）

| 条件 | n | K0 | K1 | 救/丢/净 | p | 证据 |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| opening_cell=compact|has_baneling | 112 | 75 | 66 | 10/19/-9 | 0.136 | uncertain |
| opening_cell=spread|has_baneling | 121 | 73 | 66 | 7/14/-7 | 0.1892 | uncertain |
| opening_cell=no_baneling | 367 | 253 | 253 | 0/0/0 | 1 | uncertain |
| entry_bane_dist=<=3.0 | 117 | 78 | 67 | 10/21/-11 | 0.07076 | uncertain |
| entry_bane_dist=(3.0,4.0] | 75 | 41 | 36 | 7/12/-5 | 0.3593 | uncertain |
| entry_bane_dist=>4.0 | 0 | 0 | 0 | 0/0/0 | 1 | uncertain_low_n |
| visible_bane_count=1 | 169 | 102 | 87 | 14/29/-15 | 0.03154 | negative |
| visible_bane_count=>=2 | 23 | 17 | 16 | 3/4/-1 | 1 | uncertain |
| ready_hydras_at_entry=0 | 102 | 66 | 55 | 8/19/-11 | 0.05224 | uncertain |
| ready_hydras_at_entry=1 | 62 | 38 | 32 | 6/12/-6 | 0.2379 | uncertain |
| ready_hydras_at_entry=>=2 | 28 | 15 | 16 | 3/2/1 | 1 | uncertain |
| ally_clump_at_entry=<=2.5 | 180 | 112 | 99 | 17/30/-13 | 0.07894 | uncertain |
| ally_clump_at_entry=>2.5 | 12 | 7 | 4 | 0/3/-3 | 0.25 | uncertain_low_n |
| bane_killable_soon=yes | 20 | 9 | 12 | 4/1/3 | 0.375 | uncertain |
| bane_killable_soon=no | 172 | 110 | 91 | 13/32/-19 | 0.006609 | negative |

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
    "windows": 217,
    "duration": {
      "mean": 4.6728110599078345,
      "median": 3.0,
      "p90": 12.0
    },
    "entry_unit_kind_counts": {
      "0": 359,
      "1": 364,
      "2": 191
    },
    "multi_hit_game_rate": 0.515625,
    "hydra_shot_rate": 0.35398230088495575,
    "hydra_shots": 920,
    "hydra_opportunities": 2599,
    "action_counts": {
      "attack_bane": 403,
      "attack_other": 480,
      "away_move": 1552,
      "lateral_move": 224,
      "toward_move": 695,
      "stop": 115,
      "unknown_move": 0
    },
    "action_proportions": {
      "attack_bane": 0.11617180743730182,
      "attack_other": 0.13836840588065724,
      "away_move": 0.4473911790141251,
      "lateral_move": 0.06457192274430672,
      "toward_move": 0.20034592101470164,
      "stop": 0.03315076390890746,
      "unknown_move": 0.0
    },
    "action_opportunities": 3469,
    "termination_counts": {
      "bane_eliminated": 170,
      "bane_exited": 7,
      "timeout": 24,
      "episode_end": 16
    },
    "handover_attackable_mean": 0.29742951907131004,
    "end_live_delta_mean": -1.4378109452736318,
    "confirmed_bane_eliminations": 0,
    "bane_distance_exits": 7,
    "unconfirmed_bane_disappearances": 170,
    "confirmed_bane_elimination_window_rate": 0.0,
    "bane_distance_exit_window_rate": 0.03225806451612903,
    "unconfirmed_disappearance_window_rate": 0.783410138248848,
    "failure_stage_proxies": {
      "loss_with_window_casualty": 78,
      "later_or_unattributed_loss": 129,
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
      "bane_eliminated": 170,
      "bane_exited": 7,
      "timeout": 24,
      "episode_end": 16
    },
    "handover_attackable_mean": 0.29742951907131004,
    "failure_stage_proxies": {
      "loss_with_window_casualty": 78,
      "later_or_unattributed_loss": 129,
      "loss_with_post_handover_casualty": 8
    }
  }
}
```

## 反例（最多五例）

```json
[
  {
    "sc2_seed": 314000044,
    "scenario_sha256": "5e0b865ecdd94a3178f81af563241a2cae49c35fb14e975dd8e71cefa8c856c4",
    "opening_cell": "spread|has_baneling",
    "entry_features": {
      "ally_clump_at_entry": 0.9382670195631945,
      "ally_kinds": {
        "u0": 9,
        "u1": 105,
        "u2": 107,
        "u3": 107,
        "u4": 107
      },
      "bane_killable_soon": true,
      "enemy_bane_min_hp": 18.14,
      "entry_bane_dist": 3.7088003451250917,
      "live_ally_count": 5,
      "opening_cell": "spread|has_baneling",
      "ready_hydras_at_entry": 2,
      "visible_bane_count": 1
    },
    "windows": [
      {
        "entry_step": 17,
        "end_step": 20,
        "duration_beats": 3,
        "reason": "bane_eliminated"
      }
    ],
    "key_hp_events": [
      {
        "step": 20,
        "units": [
          0,
          3,
          4
        ],
        "hp_delta": [
          -0.20100000500679016,
          0.0,
          0.0,
          -0.3888888955116272,
          -0.3888888955116272
        ]
      }
    ],
    "failure_stage_proxy": "loss_with_window_casualty",
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s202/w01/00044_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_prob_s202/eval_g12/w01/00044_000/episode.npz"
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
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_prob_s202/eval_g12/w02/00066_000/episode.npz"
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
        "reason": "timeout"
      }
    ],
    "key_hp_events": [
      {
        "step": 24,
        "units": [
          2,
          3
        ],
        "hp_delta": [
          0.0,
          0.0,
          -0.8997142910957336,
          -1.0,
          -0.1317777782678604
        ]
      }
    ],
    "failure_stage_proxy": "loss_with_post_handover_casualty",
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s202/w02/00086_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_prob_s202/eval_g12/w02/00086_000/episode.npz"
  },
  {
    "sc2_seed": 314000103,
    "scenario_sha256": "87034e05d35697e182d97b1ce1f7767632720f18d1bf80dddf5a54397a4b4468",
    "opening_cell": "compact|has_baneling",
    "entry_features": {
      "ally_clump_at_entry": 0.6879629350481031,
      "ally_kinds": {
        "u1": 9,
        "u2": 9,
        "u3": 105,
        "u4": 105
      },
      "bane_killable_soon": false,
      "enemy_bane_min_hp": 10.09,
      "entry_bane_dist": 1.7118843418876175,
      "live_ally_count": 4,
      "opening_cell": "compact|has_baneling",
      "ready_hydras_at_entry": 0,
      "visible_bane_count": 3
    },
    "windows": [
      {
        "entry_step": 11,
        "end_step": 23,
        "duration_beats": 12,
        "reason": "timeout"
      },
      {
        "entry_step": 24,
        "end_step": 25,
        "duration_beats": 1,
        "reason": "episode_end"
      }
    ],
    "key_hp_events": [
      {
        "step": 13,
        "units": [
          1,
          2,
          3
        ],
        "hp_delta": [
          0.0,
          -1.0,
          -0.6636666655540466,
          -1.0,
          0.0
        ]
      }
    ],
    "failure_stage_proxy": "loss_with_window_casualty",
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s202/w03/00103_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_prob_s202/eval_g12/w03/00103_000/episode.npz"
  },
  {
    "sc2_seed": 314000143,
    "scenario_sha256": "8a34785068d4ba204c5e82cf0f46f1a75d3b8b6567d4d3f9041cccd137f05aef",
    "opening_cell": "compact|has_baneling",
    "entry_features": {
      "ally_clump_at_entry": 1.069513908277962,
      "ally_kinds": {
        "u0": 9,
        "u1": 105,
        "u2": 107,
        "u3": 107,
        "u4": 107
      },
      "bane_killable_soon": false,
      "enemy_bane_min_hp": 30.0,
      "entry_bane_dist": 3.5179813814174756,
      "live_ally_count": 5,
      "opening_cell": "compact|has_baneling",
      "ready_hydras_at_entry": 1,
      "visible_bane_count": 1
    },
    "windows": [
      {
        "entry_step": 11,
        "end_step": 17,
        "duration_beats": 6,
        "reason": "bane_eliminated"
      }
    ],
    "key_hp_events": [
      {
        "step": 17,
        "units": [
          2,
          3
        ],
        "hp_delta": [
          0.0,
          0.0,
          -0.5206666588783264,
          -0.2074444442987442,
          0.0
        ]
      }
    ],
    "failure_stage_proxy": "loss_with_window_casualty",
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s202/w04/00143_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_prob_s202/eval_g12/w04/00143_000/episode.npz"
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
      -0.17857142857142858,
      0.017857142857142856
    ]
  },
  {
    "dimension": "opening_cell",
    "condition": "spread|has_baneling",
    "n": 121,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.1322314049586777,
      0.01652892561983471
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
      -0.008547008547008548
    ]
  },
  {
    "dimension": "entry_bane_dist",
    "condition": "(3.0,4.0]",
    "n": 75,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.18666666666666668,
      0.04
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
    "condition": ">=2",
    "n": 23,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.2608695652173913,
      0.17391304347826086
    ]
  },
  {
    "dimension": "ready_hydras_at_entry",
    "condition": "0",
    "n": 102,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.20588235294117646,
      -0.00980392156862745
    ]
  },
  {
    "dimension": "ready_hydras_at_entry",
    "condition": "1",
    "n": 62,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.24193548387096775,
      0.04838709677419355
    ]
  },
  {
    "dimension": "ready_hydras_at_entry",
    "condition": ">=2",
    "n": 28,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.10714285714285714,
      0.17857142857142858
    ]
  },
  {
    "dimension": "ally_clump_at_entry",
    "condition": "<=2.5",
    "n": 180,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.15,
      0.0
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
      -0.05,
      0.35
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
