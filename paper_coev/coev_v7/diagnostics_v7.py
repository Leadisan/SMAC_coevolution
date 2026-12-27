"""BiCoSkill V7 Active-Plan 3-Way Diagnostics, Strict Capability Cards, Multi-Successor Plan Schema, & QD Explorer.

Explicitly fixes V6.2 Defect #1 and Defect #3:
  1. `diagnose_active_plan_3way` ALWAYS extracts trajectory anatomy STRICTLY from `active_eval`
     (NEVER `sorted(keys)[0]`!) and partitions ALL losses of `active_eval` into:
       - Type A (`misrouted_library_solvable`): active plan lost, another library plan won.
       - Type B (`triggered_execution_or_handover`): active plan lost AND a skill triggered in it.
       - Type C (`true_common_fail`): NO plan in the library solved it.
  2. `context_plan_v7_schema` empowers `gemini-4-neon-high` during mandatory post-skill replanning
     to jointly choose `successor_id` (which version-retained combat backbone to bind) AND pre-call
     context rules (`skill_id`, `support_mode`, `reset_successor_gru`, `when`).
  3. `autonomous_qd_next_contract` gives `Exploration-Only` and `Decoupled` a strong, deterministic,
     zero-LLM multi-skill explorer covering all 4 functional classes (`opening_pre`, `role_specialist`,
     `cross_role_parallel`, `phased_handover`).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from paper_coev.coev_v52b.stats import compare
from paper_coev.coev_v62.context_dsl import (
    OPENING_PREDICATE_KEYS,
    default_when_predicate,
    matches_opening_predicate,
    statistical_context_selector,
    summarize_precall_feature_splits,
)
from paper_coev.coev_v7.contracts_v7 import (
    CELLS,
    SKILL_CLASSES,
    SUPPORT_MODES,
    canonical_contract_cross_role_parallel,
    canonical_contract_opening_pre,
    canonical_contract_phased_handover,
    canonical_contract_role_specialist,
    opening_cell_from_label,
)


def _mean_r(vals: Sequence[float], nd: int = 3) -> float:
    return round(float(np.mean(vals)), nd) if vals else 0.0


def diagnose_active_plan_3way(
    active_name: str,
    active_eval: Dict[str, Any],
    library_evals: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Audit ALL losses of `active_eval` into Type A (misrouted), Type B (triggered fail), & Type C (common fail).

    INVARIANT: Every trajectory metric is read EXCLUSIVELY from `active_eval["episodes"]`!
    """
    all_evals = dict(library_evals)
    all_evals[active_name] = active_eval
    keys = sorted(all_evals.keys())
    eps_act = active_eval["episodes"]
    n = len(eps_act)
    for k in keys:
        if len(all_evals[k]["episodes"]) != n:
            raise ValueError(f"Mismatched episode count between active `{active_name}` and `{k}`")

    type_a_idx: List[int] = []
    type_b_idx: List[int] = []
    type_c_idx: List[int] = []
    all_win_count = 0

    type_a_solvers: Counter = Counter()
    type_a_by_cell: Counter = Counter()
    type_b_skill_breakdown: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: dict(fail_triggers=0, local_success_in_fail=0, allies_lost_sum=0, exit_reasons=Counter())
    )
    type_c_eps: List[Dict[str, Any]] = []

    by_cell_summary: Dict[str, Dict[str, int]] = {
        c: dict(n=0, active_wins=0, active_losses=0, type_A_misrouted=0, type_B_triggered_fail=0, type_C_true_common_fail=0)
        for c in CELLS
    }

    for i in range(n):
        ep = eps_act[i]
        cell = opening_cell_from_label(ep["opening_regime"])
        by_cell_summary[cell]["n"] += 1
        act_won = bool(active_eval["outcomes"][i])
        other_winners = [k for k in keys if k != active_name and bool(all_evals[k]["outcomes"][i])]

        if act_won:
            by_cell_summary[cell]["active_wins"] += 1
            if len(other_winners) == len(keys) - 1:
                all_win_count += 1
            continue

        by_cell_summary[cell]["active_losses"] += 1
        tel = ep.get("planner_telemetry", {})
        sevents = tel.get("skill_events", [])

        # Type B check (can overlap with Type A or Type C — tracked explicitly!)
        if len(sevents) > 0:
            type_b_idx.append(i)
            by_cell_summary[cell]["type_B_triggered_fail"] += 1
            for h in sevents:
                sb = type_b_skill_breakdown[h["slot_id"]]
                sb["fail_triggers"] += 1
                sb["local_success_in_fail"] += int(bool(h.get("local_success", False)))
                sb["allies_lost_sum"] += int(h.get("allies_lost_in_window", 0))
                sb["exit_reasons"][str(h.get("exit_reason", "unknown"))] += 1

        # Partition losses into Type A (library-solvable) vs Type C (true common failure)
        if other_winners:
            type_a_idx.append(i)
            by_cell_summary[cell]["type_A_misrouted"] += 1
            for ow in other_winners:
                type_a_solvers[ow] += 1
            type_a_by_cell[cell] += 1
        else:
            type_c_idx.append(i)
            by_cell_summary[cell]["type_C_true_common_fail"] += 1
            type_c_eps.append(ep)

    # Active-plan trajectory anatomy strictly on `type_C_true_common_fail` AND on all `active_eval` losses!
    def _anatomy(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return dict(count=0)
        return dict(
            count=len(sub),
            close_losses_ret12p=sum(1 for e in sub if float(e.get("ep_return", 0.0)) >= 12.0),
            mean_init_spread=_mean_r([e["opening_regime"]["max_ally_spread"] for e in sub]),
            mean_engage_spread=_mean_r([e["bd"]["engage_spread"] for e in sub]),
            mean_focus_conc=_mean_r([e["bd"]["focus_conc"] for e in sub]),
            mean_first_death_step=_mean_r([e["diag"]["first_death_step"] for e in sub]),
            mean_multi_drop=_mean_r([e["diag"]["multi_drop_steps"] for e in sub]),
            mean_ep_len=_mean_r([e["ep_len"] for e in sub], 1),
            mean_rare_count=_mean_r([e["opening_regime"].get("rare_count", 0) for e in sub]),
            mean_melee_count=_mean_r([e["opening_regime"].get("melee_count", 0) for e in sub]),
        )

    type_c_anatomy_by_cell = {
        c: _anatomy([e for e in type_c_eps if opening_cell_from_label(e["opening_regime"]) == c]) for c in CELLS
    }
    all_active_losses_by_cell = {
        c: _anatomy([e for e in eps_act if (not e["won"]) and opening_cell_from_label(e["opening_regime"]) == c]) for c in CELLS
    }
    type_b_clean = {
        sid: dict(
            fail_triggers=v["fail_triggers"],
            local_success_in_fail=v["local_success_in_fail"],
            mean_allies_lost_in_fail=round(v["allies_lost_sum"] / max(1, v["fail_triggers"]), 3),
            exit_reasons=dict(v["exit_reasons"]),
        )
        for sid, v in type_b_skill_breakdown.items()
    }

    union_wins = n - len(type_c_idx)
    return dict(
        active_plan_name=active_name,
        n=n,
        active_wins=int(active_eval["wins"]),
        active_win_rate=round(float(active_eval["wins"]) / max(1, n), 4),
        library_union_wins=int(union_wins),
        library_union_win_rate=round(float(union_wins) / max(1, n), 4),
        all_library_win_count=int(all_win_count),
        failure_counts=dict(
            total_active_losses=int(n - active_eval["wins"]),
            type_A_misrouted_library_solvable=len(type_a_idx),
            type_B_triggered_execution_or_handover=len(type_b_idx),
            type_C_true_common_fail=len(type_c_idx),
        ),
        type_A_library_solvers=dict(type_a_solvers),
        type_A_by_cell=dict(type_a_by_cell),
        type_B_skill_failure_breakdown=type_b_clean,
        by_cell_summary=by_cell_summary,
        type_C_common_fail_anatomy_by_cell=type_c_anatomy_by_cell,
        active_all_losses_anatomy_by_cell=all_active_losses_by_cell,
        library_plan_wins={k: int(all_evals[k]["wins"]) for k in keys},
    )


def build_strict_capability_card(
    incumbent_eval: Dict[str, Any],
    candidate_eval: Dict[str, Any],
    skill_id: str,
    skill_class: str,
    target_scope: str,
    *,
    target_cells: Sequence[str] = CELLS,
) -> Dict[str, Any]:
    """Build a truthful grounded capability card using V7's strict verifier & pre-call feature splits."""
    cmp_all = compare(candidate_eval["outcomes"], incumbent_eval["outcomes"])
    events = [
        h
        for ep in candidate_eval["episodes"]
        for h in ep.get("planner_telemetry", {}).get("skill_events", [])
        if h["slot_id"] == skill_id
    ]
    n_trig = len(events)
    exits = Counter(h["exit_reason"] for h in events)
    strict_ok = sum(int(bool(h.get("local_success", False))) for h in events)
    any_death_eps = sum(1 for h in events if int(h.get("allies_lost_in_window", 0)) > 0)
    splits = summarize_precall_feature_splits(incumbent_eval, candidate_eval, list(target_cells))

    # Outcome conditional on strict local success vs strict local failure
    succ_saved = succ_lost = fail_saved = fail_lost = 0
    for ei, ec in zip(incumbent_eval["episodes"], candidate_eval["episodes"]):
        evs = [h for h in ec.get("planner_telemetry", {}).get("skill_events", []) if h["slot_id"] == skill_id]
        if not evs:
            continue
        ok = bool(evs[0].get("local_success", False))
        iw, cw = int(ei["won"]), int(ec["won"])
        if ok:
            succ_saved += int(iw == 0 and cw == 1)
            succ_lost += int(iw == 1 and cw == 0)
        else:
            fail_saved += int(iw == 0 and cw == 1)
            fail_lost += int(iw == 1 and cw == 0)

    return dict(
        skill_id=skill_id,
        skill_class=skill_class,
        target_scope=target_scope,
        incumbent_wins=int(incumbent_eval["wins"]),
        candidate_wins=int(candidate_eval["wins"]),
        n=int(incumbent_eval["n"]),
        paired_vs_incumbent=dict(
            net=cmp_all["net"],
            saved=cmp_all["saved"],
            lost=cmp_all["lost"],
            pp=round(cmp_all["pp"], 2),
            p=round(cmp_all["p"], 5),
        ),
        triggered_episodes=n_trig,
        strict_local_success_rate=round(strict_ok / max(1, n_trig), 4),
        episodes_with_ally_death_in_window=int(any_death_eps),
        mean_allies_lost_in_window=_mean_r([h.get("allies_lost_in_window", 0) for h in events]),
        mean_team_hp_drop=_mean_r([h.get("team_hp_drop", 0.0) for h in events]),
        mean_final_min_spacing=_mean_r([h.get("final_min_spacing", 0.0) for h in events]),
        mean_enemy_kills_in_window=_mean_r([h.get("enemy_kills_in_window", 0) for h in events]),
        mean_support_person_steps=_mean_r([h.get("support_person_steps", 0) for h in events], 2),
        mean_duration=_mean_r([h.get("duration", 0) for h in events], 2),
        exit_reasons=dict(exits),
        team_outcome_given_strict_local_success=dict(saved=succ_saved, lost=succ_lost, net=succ_saved - succ_lost),
        team_outcome_given_strict_local_failure=dict(saved=fail_saved, lost=fail_lost, net=fail_saved - fail_lost),
        precall_feature_splits=splits,
    )


def context_plan_v7_schema(
    available_skill_ids: Sequence[str],
    available_successor_ids: Sequence[str],
) -> Dict[str, Any]:
    """Strict JSON Schema for BiCoSkill V7 Multi-Successor + Context-Rule Team Plans."""
    sk_enum = sorted(set(str(s) for s in available_skill_ids))
    su_enum = sorted(set(str(s) for s in available_successor_ids))
    rule_item = {
        "type": "object",
        "properties": {
            "rule_id": {"type": "string", "minLength": 1, "maxLength": 48},
            "skill_id": {"type": "string", "enum": sk_enum},
            "support_mode": {"type": "string", "enum": list(SUPPORT_MODES)},
            "reset_successor_gru": {"type": "boolean"},
            "when": {
                "type": "object",
                "properties": {
                    "cells": {"type": "array", "minItems": 1, "uniqueItems": True, "items": {"type": "string", "enum": list(CELLS)}},
                    "min_spread": {"type": "number", "minimum": 0.0, "maximum": 35.0},
                    "max_spread": {"type": "number", "minimum": 0.0, "maximum": 40.0},
                    "min_isolated_dist": {"type": "number", "minimum": 0.0, "maximum": 30.0},
                    "max_isolated_dist": {"type": "number", "minimum": 0.0, "maximum": 40.0},
                    "min_midline_margin": {"type": "number", "minimum": 0.0, "maximum": 16.0},
                    "min_melee_count": {"type": "integer", "minimum": 0, "maximum": 5},
                    "max_melee_count": {"type": "integer", "minimum": 0, "maximum": 5},
                    "min_rare_count": {"type": "integer", "minimum": 0, "maximum": 5},
                    "max_rare_count": {"type": "integer", "minimum": 0, "maximum": 5},
                    "require_no_enemy_t0": {"type": "boolean"},
                    "max_melee_to_primary_dist": {"type": "number", "minimum": 1.0, "maximum": 40.0},
                },
                "required": list(OPENING_PREDICATE_KEYS),
                "additionalProperties": False,
            },
        },
        "required": ["rule_id", "skill_id", "support_mode", "reset_successor_gru", "when"],
        "additionalProperties": False,
    }
    single_plan = {
        "type": "object",
        "properties": {
            "plan_name": {"type": "string", "minLength": 2, "maxLength": 64},
            "successor_id": {"type": "string", "enum": su_enum},
            "rationale": {"type": "string", "minLength": 12},
            "rules": {"type": "array", "minItems": 0, "maxItems": 8, "items": rule_item},
        },
        "required": ["plan_name", "successor_id", "rationale", "rules"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "diagnosis_summary": {"type": "string", "minLength": 15},
            "candidate_plans": {"type": "array", "minItems": 1, "maxItems": 3, "items": single_plan},
        },
        "required": ["diagnosis_summary", "candidate_plans"],
        "additionalProperties": False,
    }


def autonomous_qd_next_contract(
    round_idx: int,
    archive_eval: Dict[str, Any],
) -> Dict[str, Any]:
    """Deterministic zero-LLM QD/niche skill explorer for `Exploration-Only` & `Decoupled` (rounds 1..4).

    Cycles cleanly across ALL 4 heterogeneous functional skill classes (1 per round) and automatically
    assigns the target scope to the highest-loss compatible cell in the autonomous archive — ensuring
    `Exploration-Only` and `Decoupled` are genuinely strong, diverse multi-skill baselines!
    """
    cell_losses: Dict[str, int] = {c: 0 for c in CELLS}
    for e in archive_eval["episodes"]:
        if not e["won"]:
            cell_losses[opening_cell_from_label(e["opening_regime"])] += 1

    if round_idx == 1:
        # Niche 1: opening_pre on whichever spread cell has more losses
        sc = "spread_balanced" if cell_losses["spread_balanced"] >= cell_losses["spread_melee"] else "spread_melee"
        c = canonical_contract_opening_pre(target_scope=sc)
        c["skill_name"] = f"auto_r1_opening_pre_{sc}"
        c["focused_workers"] = 12
        c["trigger"]["rally_radius"] = 4.5
        c["trigger"]["max_window_steps"] = 16
        c["handover"]["reset_successor_gru"] = False
        return c

    if round_idx == 2:
        # Niche 2: cross_role_parallel on balanced (pressured ranged + nearest melee screen)
        c = canonical_contract_cross_role_parallel(target_scope="balanced", support_mode="nearest_melee")
        c["skill_name"] = "auto_r2_xrole_peel_screen"
        c["focused_workers"] = 12
        c["handover"]["reset_successor_gru"] = False
        return c

    if round_idx == 3:
        # Niche 3: role_specialist on highest-loss balanced cell (ranged anti-splash)
        sc = "compact_balanced" if cell_losses["compact_balanced"] >= cell_losses["spread_balanced"] else "spread_balanced"
        c = canonical_contract_role_specialist(target_scope=sc)
        c["skill_name"] = f"auto_r3_role_ranged_{sc}"
        c["focused_workers"] = 12
        c["handover"]["reset_successor_gru"] = False
        return c

    # Niche 4: phased_handover on highest-loss cell (first_contact_window if compact, else endgame_low_count)
    worst = max(CELLS, key=lambda g: (cell_losses[g], g))
    pkind = "first_contact_window" if worst.startswith("compact") else "endgame_low_count"
    c = canonical_contract_phased_handover(target_scope=worst, phase_kind=pkind)
    c["skill_name"] = f"auto_r4_phased_{worst}"
    c["focused_workers"] = 12
    c["handover"]["reset_successor_gru"] = False
    return c
