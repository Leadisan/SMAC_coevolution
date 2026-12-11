# 爆虫威胁响应技能能力卡

开发证据；不自动入库。多人同时掉血是代理指标，失去视野不记为确证击杀。

整局配对：600 局；K0 401 胜，K1 389 胜；救 19 / 丢 31。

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
      "mean": 4.351351351351352,
      "median": 3.0,
      "p90": 12.0
    },
    "entry_unit_kind_counts": {
      "0": 367,
      "1": 372,
      "2": 192
    }
  }
}
```

## 适用条件（按共同首次进入状态分层）

| 条件 | n | K0 | K1 | 救/丢/净 | p | 证据 |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| opening_cell=compact|has_baneling | 112 | 75 | 69 | 12/18/-6 | 0.3616 | uncertain |
| opening_cell=spread|has_baneling | 121 | 73 | 67 | 7/13/-6 | 0.2632 | uncertain |
| opening_cell=no_baneling | 367 | 253 | 253 | 0/0/0 | 1 | uncertain |
| entry_bane_dist=<=3.0 | 117 | 78 | 68 | 11/21/-10 | 0.1102 | uncertain |
| entry_bane_dist=(3.0,4.0] | 75 | 41 | 39 | 8/10/-2 | 0.8145 | uncertain |
| entry_bane_dist=>4.0 | 0 | 0 | 0 | 0/0/0 | 1 | uncertain_low_n |
| visible_bane_count=1 | 169 | 102 | 91 | 16/27/-11 | 0.1263 | uncertain |
| visible_bane_count=>=2 | 23 | 17 | 16 | 3/4/-1 | 1 | uncertain |
| ready_hydras_at_entry=0 | 102 | 66 | 62 | 11/15/-4 | 0.5572 | uncertain |
| ready_hydras_at_entry=1 | 62 | 38 | 29 | 5/14/-9 | 0.06357 | uncertain |
| ready_hydras_at_entry=>=2 | 28 | 15 | 16 | 3/2/1 | 1 | uncertain |
| ally_clump_at_entry=<=2.5 | 180 | 112 | 102 | 19/29/-10 | 0.1934 | uncertain |
| ally_clump_at_entry=>2.5 | 12 | 7 | 5 | 0/2/-2 | 0.5 | uncertain_low_n |
| bane_killable_soon=yes | 20 | 9 | 10 | 1/0/1 | 1 | uncertain |
| bane_killable_soon=no | 172 | 110 | 97 | 18/31/-13 | 0.08543 | uncertain |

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
      "mean": 4.351351351351352,
      "median": 3.0,
      "p90": 12.0
    },
    "entry_unit_kind_counts": {
      "0": 367,
      "1": 372,
      "2": 192
    },
    "multi_hit_game_rate": 0.5625,
    "hydra_shot_rate": 0.38116410670978174,
    "hydra_shots": 943,
    "hydra_opportunities": 2474,
    "action_counts": {
      "attack_bane": 415,
      "attack_other": 464,
      "away_move": 1319,
      "lateral_move": 256,
      "toward_move": 791,
      "stop": 109,
      "unknown_move": 0
    },
    "action_proportions": {
      "attack_bane": 0.12373285629099583,
      "attack_other": 0.1383422778771616,
      "away_move": 0.3932617769827072,
      "lateral_move": 0.0763267740011926,
      "toward_move": 0.23583780560524747,
      "stop": 0.03249850924269529,
      "unknown_move": 0.0
    },
    "action_opportunities": 3354,
    "termination_counts": {
      "bane_eliminated": 171,
      "bane_exited": 9,
      "timeout": 30,
      "episode_end": 12
    },
    "handover_attackable_mean": 0.31936507936507935,
    "end_live_delta_mean": -1.2952380952380953,
    "confirmed_bane_eliminations": 0,
    "bane_distance_exits": 9,
    "unconfirmed_bane_disappearances": 171,
    "confirmed_bane_elimination_window_rate": 0.0,
    "bane_distance_exit_window_rate": 0.04054054054054054,
    "unconfirmed_disappearance_window_rate": 0.7702702702702703,
    "failure_stage_proxies": {
      "loss_with_window_casualty": 74,
      "later_or_unattributed_loss": 130,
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
      "bane_eliminated": 171,
      "bane_exited": 9,
      "timeout": 30,
      "episode_end": 12
    },
    "handover_attackable_mean": 0.31936507936507935,
    "failure_stage_proxies": {
      "loss_with_window_casualty": 74,
      "later_or_unattributed_loss": 130,
      "loss_with_post_handover_casualty": 7
    }
  }
}
```

## 反例（最多五例）

```json
[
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
        "end_step": 23,
        "duration_beats": 12,
        "reason": "timeout"
      },
      {
        "entry_step": 24,
        "end_step": 29,
        "duration_beats": 5,
        "reason": "bane_eliminated"
      }
    ],
    "key_hp_events": [
      {
        "step": 15,
        "units": [
          0,
          1
        ],
        "hp_delta": [
          -1.0,
          -0.34285715222358704,
          0.0,
          -0.1317777782678604,
          0.0
        ]
      },
      {
        "step": 17,
        "units": [
          1,
          3
        ],
        "hp_delta": [
          0.0,
          -0.3391428589820862,
          0.0,
          -0.2074444442987442,
          0.0
        ]
      }
    ],
    "failure_stage_proxy": "loss_with_window_casualty",
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s101/w04/00143_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_prob_s101/eval_g06/w04/00143_000/episode.npz"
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
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_prob_s101/eval_g06/w11/00351_000/episode.npz"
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
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_prob_s101/eval_g06/w00/00009_000/episode.npz"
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
        "end_step": 20,
        "duration_beats": 9,
        "reason": "bane_eliminated"
      }
    ],
    "key_hp_events": [
      {
        "step": 20,
        "units": [
          1,
          2,
          3
        ],
        "hp_delta": [
          0.0,
          -0.3391428589820862,
          -0.8668571710586548,
          -0.6779999732971191,
          0.0
        ]
      }
    ],
    "failure_stage_proxy": "loss_with_window_casualty",
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s101/w00/00019_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_prob_s101/eval_g06/w00/00019_000/episode.npz"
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
        "end_step": 15,
        "duration_beats": 4,
        "reason": "episode_end"
      }
    ],
    "key_hp_events": [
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
          -1.0,
          -1.0
        ]
      }
    ],
    "failure_stage_proxy": "loss_with_window_casualty",
    "K0_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/dev_k0p0_s101/w03/00103_000/episode.npz",
    "K1_path": "/home/ubuntu/yunpan/RSI-STAR/artifacts/protoss95_glm_20261125/rl_v4/runs/l10_bane_loop/s_bane_prob_s101/eval_g06/w03/00103_000/episode.npz"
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
      -0.15178571428571427,
      0.044642857142857144
    ]
  },
  {
    "dimension": "opening_cell",
    "condition": "spread|has_baneling",
    "n": 121,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.11570247933884298,
      0.024793388429752067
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
      0.00021367521367404767
    ]
  },
  {
    "dimension": "entry_bane_dist",
    "condition": "(3.0,4.0]",
    "n": 75,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.13333333333333333,
      0.08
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
      -0.14201183431952663,
      0.011834319526627219
    ]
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
      -0.13725490196078433,
      0.049019607843137254
    ]
  },
  {
    "dimension": "ready_hydras_at_entry",
    "condition": "1",
    "n": 62,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.2903225806451613,
      -0.016129032258064516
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
      -0.12777777777777777,
      0.022222222222222223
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
  },
  {
    "dimension": "bane_killable_soon",
    "condition": "no",
    "n": 172,
    "reason": "paired effect unresolved",
    "paired_difference_bootstrap95": [
      -0.1569767441860465,
      0.005813953488372093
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
