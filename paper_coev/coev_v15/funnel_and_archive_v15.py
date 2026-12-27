"""BiCoSkill V15 4-Stage Reachability Funnel, Dual-Archive Skill Incubation & Partner Co-Activation Gate.

Implements the 4 core bidirectional co-evolution & emergence mechanisms:
  - M1 (`analyze_stage_funnel_and_frontiers_v15`): Measures state-distribution reachability across
       `F1 Cohesive Contact -> F2 Sync Multi-Shooter Volley -> F3 Mid-Fight Positive Trade -> F4 Win`,
       both overall and specifically inside FAILED episodes (`won == False`)!
  - M2 (`build_counterfactual_skill_card_v15` + `DualSkillArchiveV15`): Non-myopic dual-archive
       (`K_active` U `K_incubate`). Preserves skills whose immediate whole-game delta WR <= 0 when
       they expand the failed-episode reachability funnel OR achieve positive in-window trade/cohesion
       with post-handover collapse!
  - M3 (`validate_skill_task_and_coactivation_v15` + `compute_2x2_supermodular_synergy_v15`):
       Enforces real trajectory trigger & partner co-occurrence (`>= 25%`) BEFORE spending RL budget,
       and quantifies supermodular interaction `Delta_int = (W11 - W01) - (W10 - W00)`!
  - M4 (`myopic_winrate_only_card_v15`): Strips failed-episode funnel & window-vs-post handover
       signals for the exact `BiCoSkill-Myopic` control arm!
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from jsonschema import Draft202012Validator

from paper_coev.coev_v15.features_v15 import GOAL_MODES_V15, ROLES_V15
from paper_coev.coev_v15.scheduler_v15 import (
    GROUP_SELECTORS_V15,
    PHASES_V15,
    PRESSURE_MODES_V15,
    make_when_v15,
    rule_matches_step_digest_v15,
    sanitize_program_v15,
)
from paper_coev.coev_v61.contracts_v61 import CELLS
from paper_coev.protocol import assert_paired

ARCHETYPES_V15: Tuple[str, ...] = (
    "regroup_and_form",
    "isolated_ally_rescue",
    "synchronized_focus_burst",
    "peel_and_cover_retreat",
    "cooldown_kite_tempo",
    "antisplash_flank_spread",
    "frontline_screen_division",
    "endgame_pursuit_and_hold",
)

PARTNER_GROUPS_V15: Tuple[str, ...] = ("none", *GROUP_SELECTORS_V15)


def skill_task_v15_schema(existing_skill_ids: Sequence[str]) -> Dict[str, Any]:
    """Strict JSON Schema for downward LLM `SkillTaskSpecV15` synthesis."""
    sk_list = sorted(set(str(s) for s in existing_skill_ids))
    partner_sk_enum = ["none", *sk_list]
    return {
        "type": "object",
        "properties": {
            "skill_name": {"type": "string", "pattern": "^[a-z][a-z0-9_]{2,32}$"},
            "bottleneck_hypothesis": {"type": "string", "minLength": 15},
            "expected_funnel_unlock": {
                "type": "string",
                "enum": ["F0_to_F1_cohesion", "F1_to_F2_sync_volley", "F2_to_F3_mid_survival_trade", "F3_to_F4_endgame_closeout"],
            },
            "behavior_archetype": {"type": "string", "enum": list(ARCHETYPES_V15)},
            "parent_skill_id": {"type": "string", "enum": sk_list},
            "partner_skill_id": {"type": "string", "enum": partner_sk_enum},
            "target_cells": {
                "type": "array",
                "minItems": 1,
                "uniqueItems": True,
                "items": {"type": "string", "enum": list(CELLS)},
            },
            "active_phase": {"type": "string", "enum": list(PHASES_V15)},
            "max_rule_steps_per_ep": {"type": "integer", "minimum": 4, "maximum": 120},
            "target_group": {"type": "string", "enum": list(GROUP_SELECTORS_V15)},
            "target_role": {"type": "string", "enum": list(ROLES_V15)},
            "target_goal_mode": {"type": "string", "enum": list(GOAL_MODES_V15)},
            "partner_group": {"type": "string", "enum": list(PARTNER_GROUPS_V15)},
            "partner_role": {"type": "string", "enum": list(ROLES_V15)},
            "partner_goal_mode": {"type": "string", "enum": list(GOAL_MODES_V15)},
            "trigger": {
                "type": "object",
                "properties": {
                    "min_live_spread": {"type": "number", "minimum": 0.0, "maximum": 30.0},
                    "max_live_spread": {"type": "number", "minimum": 1.0, "maximum": 40.0},
                    "pressured_mode": {"type": "string", "enum": list(PRESSURE_MODES_V15)},
                    "hp_thresh": {"type": "number", "minimum": 0.35, "maximum": 0.90},
                    "threat_dist": {"type": "number", "minimum": 0.35, "maximum": 0.95},
                    "require_isolated_ally": {"type": "boolean"},
                    "require_sync_volley_ready": {"type": "boolean"},
                    "require_enemy_splash_or_clump": {"type": "boolean"},
                    "require_low_hp_enemy": {"type": "boolean"},
                    "min_alive_allies": {"type": "integer", "minimum": 1, "maximum": 6},
                    "max_alive_allies": {"type": "integer", "minimum": 1, "maximum": 6},
                },
                "required": [
                    "min_live_spread",
                    "max_live_spread",
                    "pressured_mode",
                    "hp_thresh",
                    "threat_dist",
                    "require_isolated_ally",
                    "require_sync_volley_ready",
                    "require_enemy_splash_or_clump",
                    "require_low_hp_enemy",
                    "min_alive_allies",
                    "max_alive_allies",
                ],
                "additionalProperties": False,
            },
            "insert_priority": {"type": "integer", "minimum": 0, "maximum": 6},
        },
        "required": [
            "skill_name",
            "bottleneck_hypothesis",
            "expected_funnel_unlock",
            "behavior_archetype",
            "parent_skill_id",
            "partner_skill_id",
            "target_cells",
            "active_phase",
            "max_rule_steps_per_ep",
            "target_group",
            "target_role",
            "target_goal_mode",
            "partner_group",
            "partner_role",
            "partner_goal_mode",
            "trigger",
            "insert_priority",
        ],
        "additionalProperties": False,
    }


def task_to_trial_rule_v15(
    task: Dict[str, Any],
    new_skill_id: str,
    *,
    fallback_skill_id: str = "sk_focus_fire",
) -> Dict[str, Any]:
    """Convert a `SkillTaskSpecV15` into an executable multi-group tactical rule."""
    tr = task["trigger"]
    when = make_when_v15(
        opening_cells=task["target_cells"],
        phase=task["active_phase"],
        min_live_spread=float(tr["min_live_spread"]),
        max_live_spread=float(tr["max_live_spread"]),
        pressured_mode=str(tr["pressured_mode"]),
        hp_thresh=float(tr["hp_thresh"]),
        threat_dist=float(tr["threat_dist"]),
        require_isolated_ally=bool(tr["require_isolated_ally"]),
        require_sync_volley_ready=bool(tr["require_sync_volley_ready"]),
        require_enemy_splash_or_clump=bool(tr["require_enemy_splash_or_clump"]),
        require_low_hp_enemy=bool(tr["require_low_hp_enemy"]),
        min_alive_allies=int(tr["min_alive_allies"]),
        max_alive_allies=int(tr["max_alive_allies"]),
        max_rule_steps_per_ep=int(task["max_rule_steps_per_ep"]),
    )
    assigns: List[Dict[str, Any]] = [
        dict(
            group=str(task["target_group"]),
            skill_id=new_skill_id,
            role=str(task["target_role"]),
            goal_mode=str(task["target_goal_mode"]),
        )
    ]
    p_grp = str(task["partner_group"])
    p_sk = str(task["partner_skill_id"])
    if p_grp != "none" and p_grp != str(task["target_group"]):
        use_partner_sk = p_sk if p_sk != "none" else new_skill_id
        assigns.append(
            dict(
                group=p_grp,
                skill_id=use_partner_sk,
                role=str(task["partner_role"]),
                goal_mode=str(task["partner_goal_mode"]),
            )
        )
    if all(a["group"] != "remaining_allies" for a in assigns):
        rem_sk = p_sk if (p_sk != "none" and p_grp == "none") else fallback_skill_id
        assigns.append(
            dict(
                group="remaining_allies",
                skill_id=rem_sk,
                role="ranged_dps",
                goal_mode="weakest_enemy",
            )
        )
    return dict(rule_id=f"r_{new_skill_id}", when=when, assignments=assigns)


def insert_rule_into_program_v15(
    program: Dict[str, Any],
    rule: Dict[str, Any],
    priority: int = 0,
    plan_name: Optional[str] = None,
) -> Dict[str, Any]:
    p = sanitize_program_v15(program)
    rules = [r for r in p["tactical_rules"] if r["rule_id"] != rule["rule_id"]]
    idx = int(np.clip(int(priority), 0, len(rules)))
    rules.insert(idx, json.loads(json.dumps(rule)))
    p["tactical_rules"] = rules[:10]
    if plan_name is not None:
        p["plan_name"] = plan_name
    return sanitize_program_v15(p)


def build_practice_program_v15(
    base_program: Dict[str, Any],
    task: Dict[str, Any],
    new_skill_id: str,
    incubated_rules: Optional[Dict[str, Tuple[Dict[str, Any], int]]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build `(trial_rule, practice_program)` co-activating `new_skill_id` and any targeted incubated partner!"""
    fb_sk = str(base_program["default_fallback"]["skill_id"])
    trial_rule = task_to_trial_rule_v15(task, new_skill_id, fallback_skill_id=fb_sk)
    prog = json.loads(json.dumps(base_program))
    p_sk = str(task.get("partner_skill_id", "none"))
    if incubated_rules and p_sk in incubated_rules:
        inc_rule, inc_prio = incubated_rules[p_sk]
        prog = insert_rule_into_program_v15(prog, inc_rule, priority=inc_prio)
    prog = insert_rule_into_program_v15(
        prog,
        trial_rule,
        priority=int(task.get("insert_priority", 0)),
        plan_name=f"practice_{new_skill_id}",
    )
    return trial_rule, prog


def validate_skill_task_and_coactivation_v15(
    task: Dict[str, Any],
    existing_skill_ids: Sequence[str],
    explore_eval: Optional[Dict[str, Any]] = None,
    incubated_rules: Optional[Dict[str, Tuple[Dict[str, Any], int]]] = None,
    *,
    min_trigger_rate: float = 0.14,
    min_partner_cooccurrence: float = 0.25,
) -> Dict[str, Any]:
    """Validate syntax, group/trigger semantics, AND live trajectory trigger & partner co-occurrence!"""
    Draft202012Validator(skill_task_v15_schema(existing_skill_ids)).validate(task)

    sname = str(task["skill_name"])
    cand_sid = sname if sname.startswith("sk_") else f"sk_{sname}"
    if cand_sid in set(existing_skill_ids) or not re.match(r"^[a-z][a-z0-9_]{2,36}$", cand_sid):
        raise ValueError(f"Duplicate or invalid skill_name `{sname}` (existing={list(existing_skill_ids)})")

    tr = task["trigger"]
    if float(tr["min_live_spread"]) >= float(tr["max_live_spread"]):
        raise ValueError("trigger.min_live_spread must be strictly < trigger.max_live_spread")
    if int(tr["min_alive_allies"]) > int(tr["max_alive_allies"]):
        raise ValueError("trigger.min_alive_allies must be <= trigger.max_alive_allies")

    t_grp = str(task["target_group"])
    p_grp = str(task["partner_group"])
    if p_grp != "none" and p_grp == t_grp:
        raise ValueError(f"partner_group `{p_grp}` must differ from target_group `{t_grp}`")

    if "pressured" in t_grp or "pressured" in p_grp:
        if str(tr["pressured_mode"]) == "none":
            raise ValueError("Using pressured group selector requires trigger.pressured_mode != 'none'")
    if "isolated" in t_grp or "isolated" in p_grp:
        if not bool(tr["require_isolated_ally"]):
            raise ValueError("Using isolated group selector requires trigger.require_isolated_ally = true")

    stats = dict(trigger_ep_rate=1.0, trigger_eps=0, target_cell_eps=0, partner_cooccurrence_rate=1.0)
    if explore_eval is not None:
        trial_rule = task_to_trial_rule_v15(task, cand_sid)
        when = trial_rule["when"]
        t_cells = set(task["target_cells"])
        p_sk = str(task["partner_skill_id"])
        inc_when = incubated_rules[p_sk][0]["when"] if (incubated_rules and p_sk in incubated_rules) else None

        n_cell_eps = 0
        n_trig_eps = 0
        n_co_eps = 0
        for ep in explore_eval["episodes"]:
            digs = ep.get("planner_telemetry", {}).get("public_step_digest", [])
            if not digs:
                continue
            cell = digs[0]["cell"]
            if cell not in t_cells:
                continue
            n_cell_eps += 1
            used_new = 0
            used_inc = 0
            ep_new_hit = False
            ep_partner_hit = bool(
                p_sk != "none" and ep.get("planner_telemetry", {}).get("skill_step_counts", {}).get(p_sk, 0) > 0
            )
            # Also count same-rule multi-group co-assignment!
            same_rule_partner = any(a["skill_id"] == p_sk for a in trial_rule["assignments"]) if p_sk != "none" else False
            for d in digs:
                if rule_matches_step_digest_v15(when, d, rule_steps_used=used_new):
                    ep_new_hit = True
                    used_new += 1
                    if same_rule_partner:
                        ep_partner_hit = True
                if p_sk != "none" and (p_sk in d.get("sk", [])):
                    ep_partner_hit = True
                if inc_when is not None and rule_matches_step_digest_v15(inc_when, d, rule_steps_used=used_inc):
                    ep_partner_hit = True
                    used_inc += 1
            if ep_new_hit:
                n_trig_eps += 1
                if p_sk == "none" or ep_partner_hit:
                    n_co_eps += 1

        trig_rate = n_trig_eps / max(1, n_cell_eps)
        co_rate = n_co_eps / max(1, n_trig_eps) if n_trig_eps > 0 else 0.0
        stats = dict(
            target_cell_eps=int(n_cell_eps),
            trigger_eps=int(n_trig_eps),
            trigger_ep_rate=round(trig_rate, 4),
            partner_cooccurrence_rate=round(co_rate, 4),
        )
        if n_trig_eps < max(8, int(round(min_trigger_rate * n_cell_eps))):
            raise ValueError(
                f"Proposed trigger fires on ONLY {n_trig_eps}/{n_cell_eps} ({trig_rate*100:.1f}%) target-cell episodes "
                f"(minimum required >= {min_trigger_rate*100:.0f}%). Relax overly restrictive trigger thresholds "
                f"(e.g. widen phase/spread/hp_thresh/threat_dist or remove conflicting booleans)!"
            )
        if p_sk != "none" and co_rate < min_partner_cooccurrence:
            raise ValueError(
                f"Disjoint partner scope! `partner_skill_id={p_sk}` co-occurs in ONLY {n_co_eps}/{n_trig_eps} "
                f"({co_rate*100:.1f}%) triggered episodes (required >= {min_partner_cooccurrence*100:.0f}%). "
                f"Align `target_cells` with `{p_sk}`'s active cells or assign `{p_sk}` to `partner_group`!"
            )
    return stats


def analyze_stage_funnel_and_frontiers_v15(eval_res: Dict[str, Any]) -> Dict[str, Any]:
    """Compute overall + per-cell + FAILED-EPISODE 4-stage reachability funnel & post-handover bottlenecks!"""
    eps = eval_res["episodes"]
    n_tot = max(1, len(eps))
    failed_eps = [e for e in eps if not bool(e["won"])]
    n_fail = len(failed_eps)

    def _funnel_summary(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        m = len(sub)
        if m == 0:
            return dict(n=0, F1_cohesive_contact=0.0, F2_sync_volley=0.0, F3_mid_positive_trade=0.0, F4_win=0.0)
        f1 = sum(1 for e in sub if e.get("planner_telemetry", {}).get("funnel", {}).get("reached_F1_cohesive_contact", False))
        f2 = sum(1 for e in sub if e.get("planner_telemetry", {}).get("funnel", {}).get("reached_F2_sync_volley", False))
        f3 = sum(1 for e in sub if e.get("planner_telemetry", {}).get("funnel", {}).get("reached_F3_mid_positive_trade", False))
        f4 = sum(1 for e in sub if bool(e["won"]))
        f2_given_f1 = sum(
            1
            for e in sub
            if e.get("planner_telemetry", {}).get("funnel", {}).get("reached_F1_cohesive_contact", False)
            and e.get("planner_telemetry", {}).get("funnel", {}).get("reached_F2_sync_volley", False)
        )
        f3_given_f2 = sum(
            1
            for e in sub
            if e.get("planner_telemetry", {}).get("funnel", {}).get("reached_F2_sync_volley", False)
            and e.get("planner_telemetry", {}).get("funnel", {}).get("reached_F3_mid_positive_trade", False)
        )
        f4_given_f3 = sum(
            1
            for e in sub
            if e.get("planner_telemetry", {}).get("funnel", {}).get("reached_F3_mid_positive_trade", False)
            and bool(e["won"])
        )
        first_deaths = [
            e["planner_telemetry"]["funnel"]["first_death_step"]
            for e in sub
            if e.get("planner_telemetry", {}).get("funnel", {}).get("first_death_step") is not None
        ]
        en_rem = [float(e.get("planner_telemetry", {}).get("funnel", {}).get("cum_enemy_vit_removed", 0.0)) for e in sub]
        return dict(
            n=m,
            F1_cohesive_contact=round(f1 / m, 4),
            F2_sync_volley=round(f2 / m, 4),
            F3_mid_positive_trade=round(f3 / m, 4),
            F4_win=round(f4 / m, 4),
            P_F2_given_F1=round(f2_given_f1 / max(1, f1), 4),
            P_F3_given_F2=round(f3_given_f2 / max(1, f2), 4),
            P_Win_given_F3=round(f4_given_f3 / max(1, f3), 4),
            mean_first_death_step=(round(float(np.mean(first_deaths)), 2) if first_deaths else None),
            mean_enemy_vit_removed=round(float(np.mean(en_rem)), 3),
        )

    by_cell: Dict[str, Any] = {}
    for c in CELLS:
        c_eps = [e for e in eps if e.get("planner_telemetry", {}).get("opening_cell") == c]
        c_fail = [e for e in c_eps if not bool(e["won"])]
        by_cell[c] = dict(
            all=_funnel_summary(c_eps),
            failed_only=_funnel_summary(c_fail),
        )

    # Aggregate per-skill window vs post-handover statistics across all episodes & failed episodes
    sk_agg: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for e in eps:
        won = bool(e["won"])
        sw = e.get("planner_telemetry", {}).get("skill_windows", {})
        for sid, d in sw.items():
            if float(d.get("active_ep_steps", 0.0)) <= 0:
                continue
            sk_agg[sid]["won"].append(1.0 if won else 0.0)
            sk_agg[sid]["steps"].append(float(d.get("active_ep_steps", 0.0)))
            sk_agg[sid]["trade"].append(float(d.get("window_trade_delta", 0.0)))
            sk_agg[sid]["spread_red"].append(float(d.get("spread_reduction_sum", 0.0)))
            sk_agg[sid]["post8_loss"].append(float(d.get("post8_ally_vit_loss", 0.0)))
            sk_agg[sid]["post8_deaths"].append(1.0 if float(d.get("post8_deaths", 0.0)) > 0 else 0.0)

    skill_window_summary = {
        sid: dict(
            triggered_eps=len(v["won"]),
            triggered_win_rate=round(float(np.mean(v["won"])), 4),
            mean_active_steps=round(float(np.mean(v["steps"])), 2),
            mean_window_trade_delta=round(float(np.mean(v["trade"])), 4),
            mean_spread_reduction=round(float(np.mean(v["spread_red"])), 3),
            mean_post8_ally_vit_loss=round(float(np.mean(v["post8_loss"])), 4),
            post8_death_ep_rate=round(float(np.mean(v["post8_deaths"])), 4),
        )
        for sid, v in sorted(sk_agg.items())
    }

    overall = _funnel_summary(eps)
    failed_funnel = _funnel_summary(failed_eps)
    # Identify dominant bottleneck stage
    drops = {
        "F0_to_F1_cohesion_gap": round(1.0 - overall["F1_cohesive_contact"], 4),
        "F1_to_F2_sync_volley_gap": round(1.0 - overall["P_F2_given_F1"], 4),
        "F2_to_F3_mid_survival_trade_gap": round(1.0 - overall["P_F3_given_F2"], 4),
        "F3_to_F4_closeout_gap": round(1.0 - overall["P_Win_given_F3"], 4),
    }
    dominant_gap = max(drops.items(), key=lambda kv: kv[1])[0]

    return dict(
        wins=int(eval_res["wins"]),
        n=int(n_tot),
        win_rate=round(int(eval_res["wins"]) / n_tot, 4),
        overall_funnel=overall,
        failed_episodes_funnel=failed_funnel,
        n_failed_episodes=n_fail,
        stage_transition_gaps=drops,
        dominant_stage_bottleneck=dominant_gap,
        by_opening_cell=by_cell,
        skill_window_vs_post_handover=skill_window_summary,
    )


def build_counterfactual_skill_card_v15(
    skill_id: str,
    base_eval: Dict[str, Any],
    with_skill_eval: Dict[str, Any],
    task_spec: Dict[str, Any],
) -> Dict[str, Any]:
    """Build non-myopic matched-episode capability card separating whole-game WR, failed-ep funnel expansion, and post-handover drop!"""
    assert_paired(base_eval, with_skill_eval)
    b_eps = base_eval["episodes"]
    w_eps = with_skill_eval["episodes"]
    n = max(1, len(b_eps))
    t_cells = set(task_spec.get("target_cells", list(CELLS)))

    saved, broken = 0, 0
    cell_saved, cell_broken, cell_n = 0, 0, 0
    trig_eps = 0

    # Funnel progression specifically on episodes that `base_eval` LOST (`b["won"] == False`)!
    base_lost_idx = [i for i, b in enumerate(b_eps) if not bool(b["won"])]
    m_lost = max(1, len(base_lost_idx))

    def _f_rate(ep_list: Sequence[Dict[str, Any]], indices: Sequence[int], key: str) -> float:
        if not indices:
            return 0.0
        return sum(1 for i in indices if ep_list[i].get("planner_telemetry", {}).get("funnel", {}).get(key, False)) / len(indices)

    all_idx = list(range(len(b_eps)))
    df1_all = _f_rate(w_eps, all_idx, "reached_F1_cohesive_contact") - _f_rate(b_eps, all_idx, "reached_F1_cohesive_contact")
    df2_all = _f_rate(w_eps, all_idx, "reached_F2_sync_volley") - _f_rate(b_eps, all_idx, "reached_F2_sync_volley")
    df3_all = _f_rate(w_eps, all_idx, "reached_F3_mid_positive_trade") - _f_rate(b_eps, all_idx, "reached_F3_mid_positive_trade")

    df1_lost = _f_rate(w_eps, base_lost_idx, "reached_F1_cohesive_contact") - _f_rate(b_eps, base_lost_idx, "reached_F1_cohesive_contact")
    df2_lost = _f_rate(w_eps, base_lost_idx, "reached_F2_sync_volley") - _f_rate(b_eps, base_lost_idx, "reached_F2_sync_volley")
    df3_lost = _f_rate(w_eps, base_lost_idx, "reached_F3_mid_positive_trade") - _f_rate(b_eps, base_lost_idx, "reached_F3_mid_positive_trade")
    den_lost = float(
        np.mean([w_eps[i]["planner_telemetry"]["funnel"]["cum_enemy_vit_removed"] - b_eps[i]["planner_telemetry"]["funnel"]["cum_enemy_vit_removed"] for i in base_lost_idx])
    ) if base_lost_idx else 0.0

    win_trades: List[float] = []
    spread_reds: List[float] = []
    post8_losses: List[float] = []
    post8_deaths: List[float] = []

    for b, w in zip(b_eps, w_eps):
        bw, ww = bool(b["won"]), bool(w["won"])
        if (not bw) and ww:
            saved += 1
        elif bw and (not ww):
            broken += 1
        cell = w.get("planner_telemetry", {}).get("opening_cell", "compact_balanced")
        if cell in t_cells:
            cell_n += 1
            if (not bw) and ww:
                cell_saved += 1
            elif bw and (not ww):
                cell_broken += 1
        sw = w.get("planner_telemetry", {}).get("skill_windows", {}).get(skill_id)
        if sw and float(sw.get("active_ep_steps", 0.0)) > 0:
            trig_eps += 1
            win_trades.append(float(sw.get("window_trade_delta", 0.0)))
            spread_reds.append(float(sw.get("spread_reduction_sum", 0.0)))
            post8_losses.append(float(sw.get("post8_ally_vit_loss", 0.0)))
            post8_deaths.append(1.0 if float(sw.get("post8_deaths", 0.0)) > 0 else 0.0)

    net_wins = saved - broken
    cell_net = cell_saved - cell_broken
    mean_trade = float(np.mean(win_trades)) if win_trades else 0.0
    mean_sp_red = float(np.mean(spread_reds)) if spread_reds else 0.0
    mean_p8_loss = float(np.mean(post8_losses)) if post8_losses else 0.0
    p8_death_rate = float(np.mean(post8_deaths)) if post8_deaths else 0.0
    max_lost_funnel_gain = max(df1_lost, df2_lost, df3_lost)

    # Dual-Archive Recommendation Logic (M2!)
    post_handover_diagnosis = "none"
    if net_wins > 0 or (cell_net >= 2 and net_wins >= 0):
        rec_status = "PROMOTE_ACTIVE"
    elif trig_eps >= 5 and (
        max_lost_funnel_gain >= 0.035
        or den_lost >= 0.12
        or (mean_sp_red >= 0.80 and (p8_death_rate >= 0.12 or mean_p8_loss >= 0.22))
        or (mean_trade >= 0.02 and (p8_death_rate >= 0.12 or mean_p8_loss >= 0.22))
    ):
        rec_status = "INCUBATE_PARTNER_NEEDED"
        if p8_death_rate >= 0.15 or mean_p8_loss >= 0.25:
            post_handover_diagnosis = (
                f"Skill `{skill_id}` improved in-window state/funnel (failed-ep funnel gain={max_lost_funnel_gain*100:+.1f}pp, "
                f"spread_red={mean_sp_red:+.2f}, window_trade={mean_trade:+.3f}), BUT suffered post-handover collapse "
                f"(post-8-step death rate={p8_death_rate*100:.1f}%, post-8-step ally vit loss={mean_p8_loss:.3f}). "
                f"Needs a complementary post-handover partner skill (e.g. synchronized focus burst or pressured peel+cover) "
                f"or tighter handover window!"
            )
        else:
            post_handover_diagnosis = (
                f"Skill `{skill_id}` expanded reachable tactical states on base-failed episodes "
                f"(dF1={df1_lost*100:+.1f}pp, dF2={df2_lost*100:+.1f}pp, dF3={df3_lost*100:+.1f}pp, dEnemyDmg={den_lost:+.3f}), "
                f"unlocking downstream states that current successor skills do not yet convert into wins!"
            )
    else:
        rec_status = "REJECT_LOW_SIGNAL"

    return dict(
        skill_id=skill_id,
        behavior_archetype=task_spec.get("behavior_archetype"),
        target_cells=list(t_cells),
        triggered_episodes=int(trig_eps),
        trigger_rate=round(trig_eps / n, 4),
        base_wins=int(base_eval["wins"]),
        with_skill_wins=int(with_skill_eval["wins"]),
        net_wins=int(net_wins),
        net_wr_pp=round(100.0 * net_wins / n, 2),
        saved_losses=int(saved),
        broken_wins=int(broken),
        target_cell_net_wins=int(cell_net),
        target_cell_net_wr_pp=round(100.0 * cell_net / max(1, cell_n), 2),
        funnel_shift_all_pp=dict(
            dF1_cohesive_contact=round(100.0 * df1_all, 2),
            dF2_sync_volley=round(100.0 * df2_all, 2),
            dF3_mid_positive_trade=round(100.0 * df3_all, 2),
        ),
        funnel_shift_on_base_failed_pp=dict(
            n_base_failed=int(m_lost),
            dF1_cohesive_contact=round(100.0 * df1_lost, 2),
            dF2_sync_volley=round(100.0 * df2_lost, 2),
            dF3_mid_positive_trade=round(100.0 * df3_lost, 2),
            d_enemy_vit_removed=round(den_lost, 4),
        ),
        window_vs_post_handover=dict(
            mean_window_trade_delta=round(mean_trade, 4),
            mean_spread_reduction=round(mean_sp_red, 3),
            mean_post8_ally_vit_loss=round(mean_p8_loss, 4),
            post8_death_ep_rate=round(p8_death_rate, 4),
        ),
        archive_recommendation=rec_status,
        post_handover_diagnosis=post_handover_diagnosis,
    )


def myopic_winrate_only_card_v15(full_card: Dict[str, Any]) -> Dict[str, Any]:
    """Stripped win-rate-only card for Arm ④ `BiCoSkill-Myopic` (no failed-episode funnel, no window/post split!)."""
    return dict(
        skill_id=full_card["skill_id"],
        behavior_archetype=full_card["behavior_archetype"],
        target_cells=full_card["target_cells"],
        triggered_episodes=full_card["triggered_episodes"],
        base_wins=full_card["base_wins"],
        with_skill_wins=full_card["with_skill_wins"],
        net_wins=full_card["net_wins"],
        net_wr_pp=full_card["net_wr_pp"],
        target_cell_net_wins=full_card["target_cell_net_wins"],
        myopic_gate=("ACCEPT" if int(full_card["net_wins"]) > 0 else "REJECT_AND_ROLLBACK"),
    )


def compute_2x2_supermodular_synergy_v15(
    e00: Dict[str, Any],
    e10: Dict[str, Any],
    e01: Dict[str, Any],
    e11: Dict[str, Any],
    *,
    skill_a_id: str,
    skill_b_id: str,
    target_cells: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compute exact paired 2x2 factorial synergy `Delta_int = (W11 - W01) - (W10 - W00)` (M3!)."""
    assert_paired(e00, e10)
    assert_paired(e00, e01)
    assert_paired(e00, e11)

    def _calc(indices: Sequence[int]) -> Dict[str, Any]:
        m = max(1, len(indices))
        w00 = sum(1 for i in indices if bool(e00["episodes"][i]["won"]))
        w10 = sum(1 for i in indices if bool(e10["episodes"][i]["won"]))
        w01 = sum(1 for i in indices if bool(e01["episodes"][i]["won"]))
        w11 = sum(1 for i in indices if bool(e11["episodes"][i]["won"]))
        marg_a_alone = (w10 - w00) / m * 100.0
        marg_a_with_b = (w11 - w01) / m * 100.0
        inter_pp = marg_a_with_b - marg_a_alone
        return dict(
            n=len(indices),
            wins_00=w00,
            wins_10=w10,
            wins_01=w01,
            wins_11=w11,
            wr_00_pct=round(100.0 * w00 / m, 2),
            wr_10_pct=round(100.0 * w10 / m, 2),
            wr_01_pct=round(100.0 * w01 / m, 2),
            wr_11_pct=round(100.0 * w11 / m, 2),
            marginal_A_alone_pp=round(marg_a_alone, 2),
            marginal_A_with_B_pp=round(marg_a_with_b, 2),
            supermodular_interaction_pp=round(inter_pp, 2),
        )

    all_idx = list(range(len(e00["episodes"])))
    out: Dict[str, Any] = dict(
        skill_A=skill_a_id,
        skill_B=skill_b_id,
        full_panel=_calc(all_idx),
    )
    if target_cells:
        tc = set(target_cells)
        sub_idx = [
            i
            for i in all_idx
            if e00["episodes"][i].get("planner_telemetry", {}).get("opening_cell") in tc
        ]
        out["target_cells"] = list(tc)
        out["target_scope"] = _calc(sub_idx)
    return out


class DualSkillArchiveV15:
    """Manages `K_active` (deployed skills) and `K_incubate` (frontier-expanding skills awaiting partner/re-orchestration)."""

    def __init__(self, k0_skills: Sequence[str]):
        self.active_skills: Dict[str, Dict[str, Any]] = {
            sid: dict(skill_id=sid, status="active", origin="K0_reactive", round_added=0) for sid in k0_skills
        }
        self.incubated_skills: Dict[str, Dict[str, Any]] = {}
        self.incubated_rules: Dict[str, Tuple[Dict[str, Any], int]] = {}
        self.rejected_skills: Dict[str, Dict[str, Any]] = {}
        self.history: List[Dict[str, Any]] = []

    def available_for_planning(self) -> List[str]:
        return sorted(set(self.active_skills.keys()) | set(self.incubated_skills.keys()))

    def register_round_outcome(
        self,
        round_idx: int,
        skill_id: str,
        task_spec: Dict[str, Any],
        trial_rule: Dict[str, Any],
        card: Dict[str, Any],
        selected_program: Dict[str, Any],
        *,
        allow_incubation: bool = True,
    ) -> str:
        """Update `K_active` and `K_incubate` according to what `selected_program` deployed and `card` measured."""
        referenced = {str(selected_program["default_fallback"]["skill_id"])}
        for r in selected_program["tactical_rules"]:
            for a in r["assignments"]:
                referenced.add(str(a["skill_id"]))

        # Promote any previously incubated skill that is now actively deployed in `selected_program`!
        promoted_from_inc: List[str] = []
        for inc_sid in list(self.incubated_skills.keys()):
            if inc_sid in referenced:
                meta = self.incubated_skills.pop(inc_sid)
                meta["status"] = "active_promoted_from_incubation"
                meta["round_promoted"] = round_idx
                self.active_skills[inc_sid] = meta
                self.incubated_rules.pop(inc_sid, None)
                promoted_from_inc.append(inc_sid)

        if skill_id in referenced:
            status = "ACTIVE"
            self.active_skills[skill_id] = dict(
                skill_id=skill_id,
                status="active",
                round_added=round_idx,
                task_spec=task_spec,
                card_summary=card,
            )
        elif allow_incubation and card.get("archive_recommendation") in ("INCUBATE_PARTNER_NEEDED", "PROMOTE_ACTIVE"):
            status = "INCUBATED"
            self.incubated_skills[skill_id] = dict(
                skill_id=skill_id,
                status="incubated",
                round_added=round_idx,
                task_spec=task_spec,
                card_summary=card,
                post_handover_diagnosis=card.get("post_handover_diagnosis", ""),
            )
            self.incubated_rules[skill_id] = (trial_rule, int(task_spec.get("insert_priority", 0)))
        else:
            status = "REJECTED"
            self.rejected_skills[skill_id] = dict(
                skill_id=skill_id,
                status="rejected",
                round_added=round_idx,
                task_spec=task_spec,
                card_summary=card,
            )

        rec = dict(
            round=round_idx,
            skill_id=skill_id,
            status=status,
            promoted_from_incubation=promoted_from_inc,
            active_count=len(self.active_skills),
            incubated_count=len(self.incubated_skills),
        )
        self.history.append(rec)
        return status

    def summary_for_llm(self) -> Dict[str, Any]:
        return dict(
            active_skills={
                k: dict(
                    origin=v.get("origin", f"round_{v.get('round_added')}"),
                    status=v.get("status"),
                    archetype=v.get("task_spec", {}).get("behavior_archetype", "k0_reactive"),
                )
                for k, v in self.active_skills.items()
            },
            incubated_skills_awaiting_partner={
                k: dict(
                    round_added=v.get("round_added"),
                    archetype=v.get("task_spec", {}).get("behavior_archetype"),
                    target_cells=v.get("task_spec", {}).get("target_cells"),
                    post_handover_diagnosis=v.get("post_handover_diagnosis"),
                    funnel_shift_on_base_failed_pp=v.get("card_summary", {}).get("funnel_shift_on_base_failed_pp"),
                    window_vs_post_handover=v.get("card_summary", {}).get("window_vs_post_handover"),
                )
                for k, v in self.incubated_skills.items()
            },
            history=self.history,
        )


def autonomous_curriculum_task_v15(round_idx: int) -> Dict[str, Any]:
    """Non-LLM autonomous skill exploration schedule for Arm ② `Exploration-Only` (`0` LLM calls)."""
    presets = [
        dict(
            skill_name=f"auto_r1_regroup",
            bottleneck_hypothesis="Autonomous preset 1: pre-contact centroid convergence across all cells.",
            expected_funnel_unlock="F0_to_F1_cohesion",
            behavior_archetype="regroup_and_form",
            parent_skill_id="sk_focus_fire",
            partner_skill_id="none",
            target_cells=list(CELLS),
            active_phase="pre_contact",
            max_rule_steps_per_ep=16,
            target_group="remaining_allies",
            target_role="regroup",
            target_goal_mode="team_centroid",
            partner_group="none",
            partner_role="support",
            partner_goal_mode="team_centroid",
            trigger=dict(
                min_live_spread=4.5,
                max_live_spread=38.0,
                pressured_mode="none",
                hp_thresh=0.65,
                threat_dist=0.65,
                require_isolated_ally=False,
                require_sync_volley_ready=False,
                require_enemy_splash_or_clump=False,
                require_low_hp_enemy=False,
                min_alive_allies=3,
                max_alive_allies=6,
            ),
            insert_priority=0,
        ),
        dict(
            skill_name=f"auto_r2_peel",
            bottleneck_hypothesis="Autonomous preset 2: generic low-HP retreat across all cells without partner cover.",
            expected_funnel_unlock="F2_to_F3_mid_survival_trade",
            behavior_archetype="cooldown_kite_tempo",
            parent_skill_id="sk_kite_cooldown",
            partner_skill_id="none",
            target_cells=list(CELLS),
            active_phase="mid_battle",
            max_rule_steps_per_ep=14,
            target_group="pressured_unit",
            target_role="peel",
            target_goal_mode="safe_retreat_vec",
            partner_group="none",
            partner_role="support",
            partner_goal_mode="closest_threat",
            trigger=dict(
                min_live_spread=0.0,
                max_live_spread=38.0,
                pressured_mode="ranged_only",
                hp_thresh=0.60,
                threat_dist=0.65,
                require_isolated_ally=False,
                require_sync_volley_ready=False,
                require_enemy_splash_or_clump=False,
                require_low_hp_enemy=False,
                min_alive_allies=2,
                max_alive_allies=6,
            ),
            insert_priority=1,
        ),
        dict(
            skill_name=f"auto_r3_endgame",
            bottleneck_hypothesis="Autonomous preset 3: endgame low-count pursuit across all cells.",
            expected_funnel_unlock="F3_to_F4_endgame_closeout",
            behavior_archetype="endgame_pursuit_and_hold",
            parent_skill_id="sk_focus_fire",
            partner_skill_id="none",
            target_cells=list(CELLS),
            active_phase="endgame_low_count",
            max_rule_steps_per_ep=24,
            target_group="remaining_allies",
            target_role="pursuit",
            target_goal_mode="weakest_enemy",
            partner_group="none",
            partner_role="anchor",
            partner_goal_mode="weakest_enemy",
            trigger=dict(
                min_live_spread=0.0,
                max_live_spread=38.0,
                pressured_mode="none",
                hp_thresh=0.65,
                threat_dist=0.65,
                require_isolated_ally=False,
                require_sync_volley_ready=False,
                require_enemy_splash_or_clump=False,
                require_low_hp_enemy=False,
                min_alive_allies=1,
                max_alive_allies=3,
            ),
            insert_priority=1,
        ),
    ]
    return json.loads(json.dumps(presets[(round_idx - 1) % len(presets)]))


def statistical_selector_v15(
    candidates: Sequence[Tuple[str, Dict[str, Any], Dict[str, Any], Dict[str, Any]]],
) -> Tuple[str, Dict[str, Any]]:
    """Non-LLM empirical win-rate selector over `(label, program, explore_eval, confirm_eval)` tuples."""
    best = max(
        candidates,
        key=lambda item: (int(item[3]["wins"]) * 2 + int(item[2]["wins"]), int(item[3]["wins"])),
    )
    return best[0], best[1]
