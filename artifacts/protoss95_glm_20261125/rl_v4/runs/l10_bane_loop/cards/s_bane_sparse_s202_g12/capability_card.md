# 爆虫威胁响应技能能力卡

开发证据；不自动入库。多人同时掉血是代理指标，失去视野不记为确证击杀。

整局配对：600 局；K0 401 胜，K1 381 胜；救 17 / 丢 37。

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
    "windows": 223,
    "duration": {
      "mean": 4.403587443946188,
      "median": 3.0,
      "p90": 12.0
    },
    "entry_unit_kind_counts": {
      "0": 373,
      "1": 371,
      "2": 193
    }
  }
}
```

## 适用条件（按共同首次进入状态分层）

| 条件 | n | K0 | K1 | 救/丢/净 | p | 证据 |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| opening_cell=compact|has_baneling | 112 | 75 | 64 | 11/22/-11 | 0.08014 | uncertain |
| opening_cell=spread|has_baneling | 121 | 73 | 64 | 6/15/-9 | 0.07835 | uncertain |
| opening_cell=no_baneling | 367 | 253 | 253 | 0/0/0 | 1 | uncertain |
| entry_bane_dist=<=3.0 | 117 | 78 | 64 | 11/25/-14 | 0.02882 | negative |
| entry_bane_dist=(3.0,4.0] | 75 | 41 | 35 | 6/12/-6 | 0.2379 | uncertain |
| entry_bane_dist=>4.0 | 0 | 0 | 0 | 0/0/0 | 1 | uncertain_low_n |
| visible_bane_count=1 | 169 | 102 | 85 | 14/31/-17 | 0.01609 | negative |
| visible_bane_count=>=2 | 23 | 17 | 14 | 3/6/-3 | 0.5078 | uncertain |
| ready_hydras_at_entry=0 | 102 | 66 | 56 | 9/19/-10 | 0.08716 | uncertain |
| ready_hydras_at_entry=1 | 62 | 38 | 28 | 6/16/-10 | 0.05248 | uncertain |
| ready_hydras_at_entry=>=2 | 28 | 15 | 15 | 2/2/0 | 1 | uncertain |
| ally_clump_at_entry=<=2.5 | 180 | 112 | 95 | 17/34/-17 | 0.02409 | negative |
| ally_clump_at_entry=>2.5 | 12 | 7 | 4 | 0/3/-3 | 0.25 | uncertain_low_n |
| bane_killable_soon=yes | 20 | 9 | 10 | 2/1/1 | 1 | uncertain |
| bane_killable_soon=no | 172 | 110 | 89 | 15/36/-21 | 0.004601 | negative |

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
    "windows": 223,
    "duration": {
      "mean": 4.403587443946188,
      "median": 3.0,
      "p90": 12.0
    },
    "entry_unit_kind_counts": {
      "0": 373,
      "1": 371,
      "2": 193
    },
    "multi_hit_game_rate": 0.546875,
    "hydra_shot_rate": 0.39011651265568503,
    "hydra_shots": 971,
    "hydra_opportunities": 2489,
    "action_counts": {
      "attack_bane": 421,
      "attack_other": 501,
      "away_move": 1379,
      "lateral_move": 241,
      "toward_move": 761,
      "stop": 124,
      "unknown_move": 0
    },
    "action_proportions": {
      "attack_bane": 0.12284797198716078,
      "attack_other": 0.14619200466880652,
      "away_move": 0.4023927633498687,
      "lateral_move": 0.07032389845345784,
      "toward_move": 0.22206011088415523,
      "stop": 0.03618325065655092,
      "unknown_move": 0.0
    },
    "action_opportunities": 3427,
    "termination_counts": {
      "bane_eliminated": 172,
      "bane_exited": 8,
      "timeout": 28,
      "episode_end": 15
    },
    "handover_attackable_mean": 0.31057692307692303,
    "end_live_delta_mean": -1.3701923076923077,
    "confirmed_bane_eliminations": 0,
    "bane_distance_exits": 8,
    "unconfirmed_bane_disappearances": 172,
    "confirmed_bane_elimination_window_rate": 0.0,
    "bane_distance_exit_window_rate": 0.03587443946188341,
    "unconfirmed_disappearance_window_rate": 0.7713004484304933,
    "failure_stage_proxies": {
      "loss_with_window_casualty": 82,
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
      "bane_eliminated": 172,
      "bane_exited": 8,
      "timeout": 28,
      "episode_end": 15
    },
    "handover_attackable_mean": 0.31057692307692303,
    "failure_stage_proxies": {
      "loss_with_window_casualty": 82,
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
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s202/w11/00336_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_sparse_s202/eval_g12/w11/00336_000/episode.npz"
  },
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
        "end_step": 14,
        "duration_beats": 6,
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
        "step": 14,
        "units": [
          3,
          4
        ],
        "hp_delta": [
          0.0,
          0.0,
          0.0,
          -0.3875555694103241,
          -0.2653333246707916
        ]
      }
    ],
    "failure_stage_proxy": "loss_with_window_casualty",
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s202/w12/00360_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_sparse_s202/eval_g12/w12/00360_000/episode.npz"
  },
  {
    "sc2_seed": 314100089,
    "scenario_sha256": "e77e7a23e6284ee192d4c5cd1ec2eefa1c37c73b1f5ce3b473fdb2a6fc8b9283",
    "opening_cell": "compact|has_baneling",
    "entry_features": {
      "ally_clump_at_entry": 0.7599769733353748,
      "ally_kinds": {
        "u1": 105,
        "u2": 105,
        "u3": 107,
        "u4": 107
      },
      "bane_killable_soon": true,
      "enemy_bane_min_hp": 18.1,
      "entry_bane_dist": 3.401682230896944,
      "live_ally_count": 4,
      "opening_cell": "compact|has_baneling",
      "ready_hydras_at_entry": 2,
      "visible_bane_count": 1
    },
    "windows": [
      {
        "entry_step": 13,
        "end_step": 17,
        "duration_beats": 4,
        "reason": "bane_eliminated"
      }
    ],
    "key_hp_events": [
      {
        "step": 17,
        "units": [
          1,
          3,
          4
        ],
        "hp_delta": [
          0.0,
          -0.33885714411735535,
          0.0,
          -0.48088890314102173,
          -0.3875555694103241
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
          -0.32685714960098267,
          -0.33885714411735535,
          0.0,
          0.001444444409571588
        ]
      }
    ],
    "failure_stage_proxy": "loss_with_window_casualty",
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s202/w12/00389_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_sparse_s202/eval_g12/w12/00389_000/episode.npz"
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
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s202/w00/00009_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_sparse_s202/eval_g12/w00/00009_000/episode.npz"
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
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s202/w00/00019_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_sparse_s202/eval_g12/w00/00019_000/episode.npz"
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
      -0.19642857142857142,
      0.0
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
    "condition": "(3.0,4.0]",
    "n": 75,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.2,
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
      -0.391304347826087,
      0.13043478260869565
    ]
  },
  {
    "dimension": "ready_hydras_at_entry",
    "condition": "0",
    "n": 102,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.19607843137254902,
      0.0
    ]
  },
  {
    "dimension": "ready_hydras_at_entry",
    "condition": "1",
    "n": 62,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.3064516129032258,
      -0.016129032258064516
    ]
  },
  {
    "dimension": "ready_hydras_at_entry",
    "condition": ">=2",
    "n": 28,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.14285714285714285,
      0.14285714285714285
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
      -0.1,
      0.2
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
