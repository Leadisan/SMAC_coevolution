# 爆虫威胁响应技能能力卡

开发证据；不自动入库。多人同时掉血是代理指标，失去视野不记为确证击杀。

整局配对：600 局；K0 401 胜，K1 384 胜；救 12 / 丢 29。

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
    "windows": 213,
    "duration": {
      "mean": 3.84037558685446,
      "median": 3.0,
      "p90": 10.0
    },
    "entry_unit_kind_counts": {
      "0": 359,
      "1": 360,
      "2": 190
    }
  }
}
```

## 适用条件（按共同首次进入状态分层）

| 条件 | n | K0 | K1 | 救/丢/净 | p | 证据 |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| opening_cell=compact|has_baneling | 112 | 75 | 65 | 6/16/-10 | 0.05248 | uncertain |
| opening_cell=spread|has_baneling | 121 | 73 | 66 | 6/13/-7 | 0.1671 | uncertain |
| opening_cell=no_baneling | 367 | 253 | 253 | 0/0/0 | 1 | uncertain |
| entry_bane_dist=<=3.0 | 117 | 78 | 66 | 7/19/-12 | 0.02896 | negative |
| entry_bane_dist=(3.0,4.0] | 75 | 41 | 36 | 5/10/-5 | 0.3018 | uncertain |
| entry_bane_dist=>4.0 | 0 | 0 | 0 | 0/0/0 | 1 | uncertain_low_n |
| visible_bane_count=1 | 169 | 102 | 88 | 10/24/-14 | 0.02431 | negative |
| visible_bane_count=>=2 | 23 | 17 | 14 | 2/5/-3 | 0.4531 | uncertain |
| ready_hydras_at_entry=0 | 102 | 66 | 59 | 8/15/-7 | 0.21 | uncertain |
| ready_hydras_at_entry=1 | 62 | 38 | 28 | 3/13/-10 | 0.02127 | negative |
| ready_hydras_at_entry=>=2 | 28 | 15 | 15 | 1/1/0 | 1 | uncertain |
| ally_clump_at_entry=<=2.5 | 180 | 112 | 97 | 12/27/-15 | 0.0237 | negative |
| ally_clump_at_entry=>2.5 | 12 | 7 | 5 | 0/2/-2 | 0.5 | uncertain_low_n |
| bane_killable_soon=yes | 20 | 9 | 10 | 1/0/1 | 1 | uncertain |
| bane_killable_soon=no | 172 | 110 | 92 | 11/29/-18 | 0.006427 | negative |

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
    "windows": 213,
    "duration": {
      "mean": 3.84037558685446,
      "median": 3.0,
      "p90": 10.0
    },
    "entry_unit_kind_counts": {
      "0": 359,
      "1": 360,
      "2": 190
    },
    "multi_hit_game_rate": 0.5572916666666666,
    "hydra_shot_rate": 0.4092116917626218,
    "hydra_shots": 924,
    "hydra_opportunities": 2258,
    "action_counts": {
      "attack_bane": 447,
      "attack_other": 453,
      "away_move": 1119,
      "lateral_move": 187,
      "toward_move": 625,
      "stop": 91,
      "unknown_move": 0
    },
    "action_proportions": {
      "attack_bane": 0.15297741273100615,
      "attack_other": 0.15503080082135523,
      "away_move": 0.38295687885010266,
      "lateral_move": 0.06399726214921286,
      "toward_move": 0.2138945927446954,
      "stop": 0.031143052703627654,
      "unknown_move": 0.0
    },
    "action_opportunities": 2922,
    "termination_counts": {
      "bane_eliminated": 174,
      "bane_exited": 7,
      "episode_end": 15,
      "timeout": 17
    },
    "handover_attackable_mean": 0.31523569023569026,
    "end_live_delta_mean": -1.3484848484848484,
    "confirmed_bane_eliminations": 0,
    "bane_distance_exits": 7,
    "unconfirmed_bane_disappearances": 174,
    "confirmed_bane_elimination_window_rate": 0.0,
    "bane_distance_exit_window_rate": 0.03286384976525822,
    "unconfirmed_disappearance_window_rate": 0.8169014084507042,
    "failure_stage_proxies": {
      "loss_with_window_casualty": 79,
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
      "bane_eliminated": 174,
      "bane_exited": 7,
      "episode_end": 15,
      "timeout": 17
    },
    "handover_attackable_mean": 0.31523569023569026,
    "failure_stage_proxies": {
      "loss_with_window_casualty": 79,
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
    "sc2_seed": 314000146,
    "scenario_sha256": "9409d213330bbe8ca940994816b6f1dc534d71ad0806b7cf4f466ac5c9fc7be1",
    "opening_cell": "compact|has_baneling",
    "entry_features": {
      "ally_clump_at_entry": 1.183817975872978,
      "ally_kinds": {
        "u0": 9,
        "u1": 9,
        "u2": 105,
        "u3": 107,
        "u4": 107
      },
      "bane_killable_soon": false,
      "enemy_bane_min_hp": 30.0,
      "entry_bane_dist": 2.3848765167194714,
      "live_ally_count": 5,
      "opening_cell": "compact|has_baneling",
      "ready_hydras_at_entry": 1,
      "visible_bane_count": 2
    },
    "windows": [
      {
        "entry_step": 2,
        "end_step": 7,
        "duration_beats": 5,
        "reason": "bane_eliminated"
      }
    ],
    "key_hp_events": [
      {
        "step": 3,
        "units": [
          0,
          2
        ],
        "hp_delta": [
          -0.6016666889190674,
          0.0,
          -1.0,
          0.0,
          0.0
        ]
      },
      {
        "step": 7,
        "units": [
          3,
          4
        ],
        "hp_delta": [
          0.0,
          0.0,
          0.0,
          -0.38733333349227905,
          -0.3878888785839081
        ]
      }
    ],
    "failure_stage_proxy": "loss_with_window_casualty",
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s101/w04/00146_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_sparse_s101/eval_g12/w04/00146_000/episode.npz"
  },
  {
    "sc2_seed": 314100036,
    "scenario_sha256": "37e45608f8969c2e435bfa3ec5c61e2e69d09ae2e1e3308460a1d804ceee4f5d",
    "opening_cell": "compact|has_baneling",
    "entry_features": {
      "ally_clump_at_entry": 0.688233245346374,
      "ally_kinds": {
        "u0": 9,
        "u1": 9,
        "u2": 105,
        "u3": 107,
        "u4": 107
      },
      "bane_killable_soon": false,
      "enemy_bane_min_hp": 30.0,
      "entry_bane_dist": 2.0478752403405824,
      "live_ally_count": 5,
      "opening_cell": "compact|has_baneling",
      "ready_hydras_at_entry": 1,
      "visible_bane_count": 1
    },
    "windows": [
      {
        "entry_step": 7,
        "end_step": 8,
        "duration_beats": 1,
        "reason": "bane_eliminated"
      },
      {
        "entry_step": 15,
        "end_step": 16,
        "duration_beats": 1,
        "reason": "bane_eliminated"
      }
    ],
    "key_hp_events": [
      {
        "step": 8,
        "units": [
          0,
          1,
          2
        ],
        "hp_delta": [
          -0.6666666865348816,
          -1.0,
          -1.0,
          0.0,
          0.0
        ]
      },
      {
        "step": 16,
        "units": [
          3,
          4
        ],
        "hp_delta": [
          0.0,
          0.0,
          0.0,
          -0.4712222218513489,
          -0.3885555565357208
        ]
      }
    ],
    "failure_stage_proxy": "loss_with_window_casualty",
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s101/w11/00336_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_sparse_s101/eval_g12/w11/00336_000/episode.npz"
  },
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
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_sparse_s101/eval_g12/w11/00351_000/episode.npz"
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
          2,
          3
        ],
        "hp_delta": [
          0.0,
          0.0,
          -1.0,
          -1.0,
          0.0
        ]
      }
    ],
    "failure_stage_proxy": "loss_with_window_casualty",
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s101/w00/00019_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_sparse_s101/eval_g12/w00/00019_000/episode.npz"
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
        "reason": "episode_end"
      }
    ],
    "key_hp_events": [
      {
        "step": 14,
        "units": [
          0,
          4
        ],
        "hp_delta": [
          -0.6056666374206543,
          0.0,
          0.0,
          0.0,
          -0.38733333349227905
        ]
      }
    ],
    "failure_stage_proxy": "loss_with_window_casualty",
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s101/w02/00066_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_sparse_s101/eval_g12/w02/00066_000/episode.npz"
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
      -0.16964285714285715,
      -0.008928571428571428
    ]
  },
  {
    "dimension": "opening_cell",
    "condition": "spread|has_baneling",
    "n": 121,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.1322314049586777,
      0.008264462809917356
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
      -0.17333333333333334,
      0.02666666666666667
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
      -0.34782608695652173,
      0.08695652173913043
    ]
  },
  {
    "dimension": "ready_hydras_at_entry",
    "condition": "0",
    "n": 102,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.16666666666666666,
      0.0196078431372549
    ]
  },
  {
    "dimension": "ready_hydras_at_entry",
    "condition": ">=2",
    "n": 28,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.10714285714285714,
      0.10714285714285714
    ]
  },
  {
    "dimension": "ally_clump_at_entry",
    "condition": ">2.5",
    "n": 12,
    "reason": "n<15",
    "paired_difference_bootstrap95": [
      -0.4166666666666667,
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
