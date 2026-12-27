"""BiCoSkill V6.2 Pre-Call Observable Feature Extractors, Context Rule DSL, and Statistical Selector.

Design guarantees (zero future leakage):
  1. Opening context features are computed EXCLUSIVELY from `(obs_0, avail_0)` at episode step `t = 0`.
  2. Mid-battle trigger context features are computed EXCLUSIVELY from `obs_t` at the trigger step `t`
     BEFORE any skill action is taken.
  3. Future quantities (`exit_reason`, `ep_return`, `battle_won`, `first_death_step`, future contact step)
     are NEVER passed into `matches_context_rule`; they exist only in offline diagnostics and training labels.
  4. Both the LLM planner (`gemini-4-neon-medium`) and the matched-information non-LLM statistical selector
     output plans in the EXACT same JSON-schema-validated `ContextPlan` DSL executed by
     `ContextSkillCoordinatorV62`.
"""
from __future__ import annotations

import itertools
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from paper_coev.coev_options.options import extract_ally_xy_vit
from paper_coev.coev_v5_loop.p2_multirole import _extract_unit_types
from paper_coev.coev_v61.contracts_v61 import (
    CELLS,
    SUPPORT_MODES,
    any_enemy_visible,
    opening_cell_from_label,
    opening_info_from_obs,
)

# Pre-call observable feature bounds used by both LLM JSON Schema and StatisticalContextSelector
OPENING_PREDICATE_KEYS = (
    "cells",
    "min_spread",
    "max_spread",
    "min_isolated_dist",
    "max_isolated_dist",
    "min_midline_margin",
    "min_melee_count",
    "max_melee_count",
    "min_rare_count",
    "max_rare_count",
    "require_no_enemy_t0",
    "max_melee_to_primary_dist",
)


def extract_opening_precall_features(
    obs0: np.ndarray,
    avail0: np.ndarray,
    race: str = "protoss",
) -> Dict[str, Any]:
    """Extract strictly pre-call observable features from `(obs_0, avail_0)` at step `t = 0`."""
    base = opening_info_from_obs(obs0, avail0, race=race)
    xy, vit, alive = extract_ally_xy_vit(obs0, race)
    alive_b = np.asarray(alive, dtype=bool)
    utypes = _extract_unit_types(obs0, race)  # 0=stalker, 1=zealot, 2=colossus
    n = int(obs0.shape[0])

    live_idx = [i for i in range(n) if alive_b[i]]
    live_xy = xy[alive_b] if len(live_idx) > 0 else xy

    # Centroid & nearest-neighbor isolation metrics (purely from step-0 ally coordinates!)
    if len(live_xy) >= 2:
        centroid = live_xy.mean(axis=0)
        max_centroid_dist = float(np.linalg.norm(live_xy - centroid, axis=1).max())
        dmat = np.linalg.norm(live_xy[:, None, :] - live_xy[None, :, :], axis=-1)
        np.fill_diagonal(dmat, 1e9)
        nn_dists = dmat.min(axis=1)
        min_ally_spacing_t0 = float(nn_dists.min())
        max_isolated_dist_t0 = float(nn_dists.max())
    else:
        max_centroid_dist = 0.0
        min_ally_spacing_t0 = 0.0
        max_isolated_dist_t0 = 0.0

    # Distance from ranged units to nearest melee unit at step 0
    melee_idx = [i for i in live_idx if int(utypes[i]) == 1]
    ranged_idx = [i for i in live_idx if int(utypes[i]) != 1]
    if melee_idx and ranged_idx:
        rm_dists = [min(float(np.linalg.norm(xy[r] - xy[m])) for m in melee_idx) for r in ranged_idx]
        ranged_max_melee_dist_t0 = float(max(rm_dists))
        ranged_mean_melee_dist_t0 = float(np.mean(rm_dists))
    else:
        ranged_max_melee_dist_t0 = 32.0
        ranged_mean_melee_dist_t0 = 32.0

    rare_count = int(sum(1 for i in live_idx if int(utypes[i]) == 2))
    enemy_vis_t0 = bool(any_enemy_visible(obs0, race))
    # Strictly ally-only observable margin from map midline (x=16): proxy for pre-contact rally space
    midline_margin_t0 = float(max(0.0, 16.0 - float(live_xy[:, 0].max()))) if len(live_xy) > 0 else 0.0

    return dict(
        cell=str(base["cell"]),
        spawn_layout=str(base["spawn_layout"]),
        max_ally_spread=round(float(base["max_ally_spread"]), 3),
        max_centroid_dist_t0=round(max_centroid_dist, 3),
        min_ally_spacing_t0=round(min_ally_spacing_t0, 3),
        max_isolated_dist_t0=round(max_isolated_dist_t0, 3),
        midline_margin_t0=round(midline_margin_t0, 3),
        melee_count=int(len(melee_idx)),
        ranged_count=int(len(ranged_idx)),
        rare_count=int(rare_count),
        enemy_visible_t0=enemy_vis_t0,
        ranged_max_melee_dist_t0=round(ranged_max_melee_dist_t0, 3),
        ranged_mean_melee_dist_t0=round(ranged_mean_melee_dist_t0, 3),
    )


def extract_midbattle_precall_features(
    obs: np.ndarray,
    primary_id: Optional[int],
    step_idx: int,
    race: str = "protoss",
) -> Dict[str, Any]:
    """Extract strictly pre-call observable features at trigger step `t` BEFORE skill execution."""
    xy, vit, alive = extract_ally_xy_vit(obs, race)
    alive_b = np.asarray(alive, dtype=bool)
    utypes = _extract_unit_types(obs, race)
    n = int(obs.shape[0])
    live_idx = [i for i in range(n) if alive_b[i]]
    live_xy = xy[alive_b] if live_idx else xy

    if len(live_xy) >= 2:
        dmat = np.linalg.norm(live_xy[:, None, :] - live_xy[None, :, :], axis=-1)
        team_spread = float(dmat.max())
    else:
        team_spread = 0.0

    if primary_id is not None and 0 <= primary_id < n and alive_b[primary_id]:
        p_xy = xy[primary_id]
        p_vit = float(vit[primary_id])
        melee_others = [i for i in live_idx if i != primary_id and int(utypes[i]) == 1]
        if melee_others:
            nearest_melee_dist = float(min(np.linalg.norm(xy[m] - p_xy) for m in melee_others))
        else:
            nearest_melee_dist = 32.0
    else:
        p_vit = float(vit[alive_b].mean()) if live_idx else 0.0
        nearest_melee_dist = 0.0

    return dict(
        trigger_step=int(step_idx),
        n_alive_allies=int(len(live_idx)),
        team_spread_at_trigger=round(team_spread, 3),
        primary_vit=round(p_vit, 3),
        nearest_melee_dist_to_primary=round(nearest_melee_dist, 3),
    )


def default_when_predicate(cells: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    return dict(
        cells=list(cells) if cells is not None else list(CELLS),
        min_spread=0.0,
        max_spread=40.0,
        min_isolated_dist=0.0,
        max_isolated_dist=40.0,
        min_midline_margin=0.0,
        min_melee_count=0,
        max_melee_count=5,
        min_rare_count=0,
        max_rare_count=5,
        require_no_enemy_t0=False,
        max_melee_to_primary_dist=40.0,
    )


def matches_opening_predicate(when: Dict[str, Any], feat0: Dict[str, Any]) -> bool:
    """Evaluate strictly step-0 pre-call predicates."""
    if feat0["cell"] not in set(when.get("cells", CELLS)):
        return False
    sp = float(feat0["max_ally_spread"])
    if sp < float(when.get("min_spread", 0.0)) or sp > float(when.get("max_spread", 40.0)):
        return False
    iso = float(feat0.get("max_isolated_dist_t0", 0.0))
    if iso < float(when.get("min_isolated_dist", 0.0)) or iso > float(when.get("max_isolated_dist", 40.0)):
        return False
    mm = float(feat0.get("midline_margin_t0", 0.0))
    if mm < float(when.get("min_midline_margin", 0.0)):
        return False
    mc = int(feat0["melee_count"])
    if mc < int(when.get("min_melee_count", 0)) or mc > int(when.get("max_melee_count", 5)):
        return False
    rc = int(feat0["rare_count"])
    if rc < int(when.get("min_rare_count", 0)) or rc > int(when.get("max_rare_count", 5)):
        return False
    if bool(when.get("require_no_enemy_t0", False)) and bool(feat0.get("enemy_visible_t0", False)):
        return False
    return True


def matches_midbattle_predicate(when: Dict[str, Any], feat_t: Dict[str, Any]) -> bool:
    """Evaluate strictly trigger-step pre-call predicates."""
    max_md = float(when.get("max_melee_to_primary_dist", 40.0))
    if float(feat_t.get("nearest_melee_dist_to_primary", 0.0)) > max_md:
        return False
    return True


def context_plan_schema(available_skill_ids: Sequence[str]) -> Dict[str, Any]:
    """Strict JSON Schema for LLM-generated Context-Conditioned Team Plans (Mechanism 3)."""
    sk_enum = sorted(set(str(s) for s in available_skill_ids))
    return {
        "type": "object",
        "properties": {
            "plan_name": {"type": "string", "minLength": 2, "maxLength": 64},
            "rationale": {"type": "string", "minLength": 10},
            "rules": {
                "type": "array",
                "minItems": 0,
                "maxItems": 8,
                "items": {
                    "type": "object",
                    "properties": {
                        "rule_id": {"type": "string", "minLength": 1, "maxLength": 48},
                        "skill_id": {"type": "string", "enum": sk_enum},
                        "support_mode": {"type": "string", "enum": list(SUPPORT_MODES)},
                        "reset_successor_gru": {"type": "boolean"},
                        "when": {
                            "type": "object",
                            "properties": {
                                "cells": {
                                    "type": "array",
                                    "minItems": 1,
                                    "uniqueItems": True,
                                    "items": {"type": "string", "enum": list(CELLS)},
                                },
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
                },
            },
        },
        "required": ["plan_name", "rationale", "rules"],
        "additionalProperties": False,
    }


def compute_four_category_overlap(
    candidate_evals: Dict[str, Dict[str, Any]],
    newest_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute the Mechanism-1 Four-Category Episode Partition across all evaluated plans on a panel.

    Categories:
      - `all_solve`: EVERY plan in `candidate_evals` wins.
      - `partial_solve`: At least one plan wins and at least one loses (excluding `new_only_solve`).
      - `new_only_solve`: ONLY `newest_key` wins while ALL other plans lose!
      - `common_fail`: NO plan in `candidate_evals` wins (`0` across the entire library!).
    """
    keys = sorted(candidate_evals.keys())
    if not keys:
        raise ValueError("candidate_evals cannot be empty")
    ref = candidate_evals[keys[0]]
    n = len(ref["episodes"])
    for k in keys[1:]:
        if len(candidate_evals[k]["episodes"]) != n:
            raise ValueError(f"Mismatched episode counts between {keys[0]} and {k}")

    categories: Dict[str, List[int]] = {
        "all_solve": [],
        "partial_solve": [],
        "new_only_solve": [],
        "common_fail": [],
    }
    by_cell: Dict[str, Dict[str, int]] = {
        c: {"n": 0, "all_solve": 0, "partial_solve": 0, "new_only_solve": 0, "common_fail": 0} for c in CELLS
    }
    common_fail_eps: List[Dict[str, Any]] = []
    new_only_eps: List[Dict[str, Any]] = []

    for i in range(n):
        wins_map = {k: int(candidate_evals[k]["outcomes"][i]) for k in keys}
        tot = sum(wins_map.values())
        ep_ref = ref["episodes"][i]
        cell = opening_cell_from_label(ep_ref["opening_regime"])
        by_cell[cell]["n"] += 1

        if tot == len(keys):
            cat = "all_solve"
        elif tot == 0:
            cat = "common_fail"
            common_fail_eps.append(ep_ref)
        elif newest_key is not None and wins_map.get(newest_key, 0) == 1 and tot == 1:
            cat = "new_only_solve"
            new_only_eps.append(candidate_evals[newest_key]["episodes"][i])
        else:
            cat = "partial_solve"
        categories[cat].append(i)
        by_cell[cell][cat] += 1

    # Summarize anatomy of `common_fail` episodes (strictly aggregate stats, ready for LLM gap analysis!)
    def _mean(vals: Sequence[float]) -> float:
        return round(float(np.mean(vals)), 3) if vals else 0.0

    cf_by_cell: Dict[str, Any] = {}
    for c in CELLS:
        sub = [e for e in common_fail_eps if opening_cell_from_label(e["opening_regime"]) == c]
        if not sub:
            cf_by_cell[c] = dict(count=0)
            continue
        cf_by_cell[c] = dict(
            count=len(sub),
            close_losses_ret12p=sum(1 for e in sub if float(e.get("ep_return", 0.0)) >= 12.0),
            mean_init_spread=_mean([e["opening_regime"]["max_ally_spread"] for e in sub]),
            mean_engage_spread=_mean([e["bd"]["engage_spread"] for e in sub]),
            mean_first_death_step=_mean([e["diag"]["first_death_step"] for e in sub]),
            mean_multi_drop=_mean([e["diag"]["multi_drop_steps"] for e in sub]),
            mean_rare_count=_mean([e["opening_regime"].get("rare_count", 0) for e in sub]),
            mean_melee_count=_mean([e["opening_regime"].get("melee_count", 0) for e in sub]),
        )

    # Per-plan wins by cell + union upper bound
    plan_wins_by_cell: Dict[str, Dict[str, int]] = {k: {c: 0 for c in CELLS} for k in keys}
    for k in keys:
        for e in candidate_evals[k]["episodes"]:
            if e["won"]:
                plan_wins_by_cell[k][opening_cell_from_label(e["opening_regime"])] += 1

    union_wins = n - len(categories["common_fail"])
    return dict(
        n=n,
        plans=keys,
        newest_key=newest_key,
        counts={k: len(v) for k, v in categories.items()},
        union_wins=int(union_wins),
        union_win_rate=round(union_wins / max(1, n), 4),
        plan_total_wins={k: int(candidate_evals[k]["wins"]) for k in keys},
        plan_wins_by_cell=plan_wins_by_cell,
        by_cell_categories=by_cell,
        common_fail_anatomy_by_cell=cf_by_cell,
        common_fail_indices=categories["common_fail"],
        new_only_indices=categories["new_only_solve"],
    )


def summarize_precall_feature_splits(
    incumbent_eval: Dict[str, Any],
    candidate_eval: Dict[str, Any],
    target_cells: Sequence[str],
) -> Dict[str, Any]:
    """Summarize strictly pre-call observable feature buckets for `candidate` vs `incumbent` on dev panel.

    Used identically by BOTH the LLM Context Planner and the non-LLM StatisticalContextSelector!
    """
    rows = []
    for ei, ec in zip(incumbent_eval["episodes"], candidate_eval["episodes"]):
        tel = ei.get("planner_telemetry", {})
        f0 = tel.get("opening_precall_features")
        if f0 is None:
            reg = ei["opening_regime"]
            f0 = dict(
                cell=opening_cell_from_label(reg),
                max_ally_spread=float(reg["max_ally_spread"]),
                max_isolated_dist_t0=0.0,
                melee_count=int(reg["melee_count"]),
                rare_count=int(reg.get("rare_count", 0)),
                enemy_visible_t0=False,
            )
        if f0["cell"] not in set(target_cells):
            continue
        rows.append(dict(f0=f0, inc=int(ei["won"]), cand=int(ec["won"])))

    def _bucket_stats(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        saved = sum(1 for r in sub if r["inc"] == 0 and r["cand"] == 1)
        lost = sum(1 for r in sub if r["inc"] == 1 and r["cand"] == 0)
        return dict(
            n=len(sub),
            inc_wins=sum(r["inc"] for r in sub),
            cand_wins=sum(r["cand"] for r in sub),
            saved=saved,
            lost=lost,
            net=saved - lost,
        )

    out: Dict[str, Any] = dict(overall=_bucket_stats(rows))
    out["by_cell"] = {c: _bucket_stats([r for r in rows if r["f0"]["cell"] == c]) for c in target_cells}
    out["by_spread"] = {
        f"[{lo},{hi})": _bucket_stats([r for r in rows if lo <= float(r["f0"]["max_ally_spread"]) < hi])
        for lo, hi in ((0, 14), (14, 18), (18, 22), (22, 26), (26, 40))
    }
    out["by_isolated_dist"] = {
        f"[{lo},{hi})": _bucket_stats([r for r in rows if lo <= float(r["f0"].get("max_isolated_dist_t0", 0.0)) < hi])
        for lo, hi in ((0, 4), (4, 8), (8, 14), (14, 40))
    }
    out["by_midline_margin"] = {
        f"[{lo},{hi})": _bucket_stats([r for r in rows if lo <= float(r["f0"].get("midline_margin_t0", 0.0)) < hi])
        for lo, hi in ((0, 2), (2, 4), (4, 8), (8, 16))
    }
    out["by_rare_count"] = {
        str(rc): _bucket_stats([r for r in rows if int(r["f0"]["rare_count"]) == rc]) for rc in (0, 1, 2)
    }
    out["by_melee_count"] = {
        str(mc): _bucket_stats([r for r in rows if int(r["f0"]["melee_count"]) == mc]) for mc in (0, 1, 2, 3)
    }
    out["by_enemy_visible_t0"] = {
        "false": _bucket_stats([r for r in rows if not bool(r["f0"].get("enemy_visible_t0", False))]),
        "true": _bucket_stats([r for r in rows if bool(r["f0"].get("enemy_visible_t0", False))]),
    }
    return out


def statistical_context_selector(
    incumbent_eval: Dict[str, Any],
    candidate_evals: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]],
    *,
    min_bucket_n: int = 8,
    shrinkage_prior: float = 4.0,
    min_shrunk_net: float = 0.04,
) -> Dict[str, Any]:
    """Matched-information non-LLM statistical context rule selector (GPT §4.1 / P1 baseline).

    For each cell in `CELLS`, evaluates:
      1. Keeping incumbent (`[]` / no change),
      2. Selecting any evaluated candidate plan globally on that cell,
      3. Applying a simple shrunk pre-call spread/rare/enemy_t0 gating predicate for a candidate on that cell.
    Picks the single rule per cell maximizing empirical-Bayes shrunk net gain `(saved - lost) / (n + prior)`,
    requiring `n >= min_bucket_n` and `shrunk_net >= min_shrunk_net` to deviate from incumbent!
    """
    # candidate_evals[name] = (eval_dict, plan_rule_template_dict)
    chosen_rules: List[Dict[str, Any]] = []
    rationale_parts: List[str] = []

    for cell in CELLS:
        best_score = 0.0
        best_rule: Optional[Dict[str, Any]] = None
        best_desc = f"{cell}: keep_incumbent"

        for cname, (ev, rule_tmpl) in sorted(candidate_evals.items()):
            # Collect pre-call features in this cell
            cell_rows = []
            for ei, ec in zip(incumbent_eval["episodes"], ev["episodes"]):
                f0 = ei.get("planner_telemetry", {}).get("opening_precall_features")
                if f0 is None:
                    reg = ei["opening_regime"]
                    f0 = dict(
                        cell=opening_cell_from_label(reg),
                        max_ally_spread=float(reg["max_ally_spread"]),
                        max_isolated_dist_t0=0.0,
                        melee_count=int(reg["melee_count"]),
                        rare_count=int(reg.get("rare_count", 0)),
                        enemy_visible_t0=False,
                    )
                if f0["cell"] == cell:
                    cell_rows.append((f0, int(ei["won"]), int(ec["won"])))

            if len(cell_rows) < min_bucket_n:
                continue

            # Candidate pre-call predicate grid (same observable features exposed to LLM)
            pred_grid = [
                ("all_in_cell", default_when_predicate([cell])),
                ("spread_18_40", {**default_when_predicate([cell]), "min_spread": 18.0}),
                ("spread_18_26", {**default_when_predicate([cell]), "min_spread": 18.0, "max_spread": 26.0}),
                ("no_enemy_t0", {**default_when_predicate([cell]), "require_no_enemy_t0": True}),
                ("no_rare", {**default_when_predicate([cell]), "max_rare_count": 0}),
                ("iso_6p", {**default_when_predicate([cell]), "min_isolated_dist": 6.0}),
                ("margin_2p", {**default_when_predicate([cell]), "min_midline_margin": 2.0}),
                ("margin_4p", {**default_when_predicate([cell]), "min_midline_margin": 4.0}),
                ("spread18_margin2", {**default_when_predicate([cell]), "min_spread": 18.0, "min_midline_margin": 2.0}),
            ]
            for pname, pred in pred_grid:
                matched = [r for r in cell_rows if matches_opening_predicate(pred, r[0])]
                if len(matched) < min_bucket_n:
                    continue
                saved = sum(1 for _, i_w, c_w in matched if i_w == 0 and c_w == 1)
                lost = sum(1 for _, i_w, c_w in matched if i_w == 1 and c_w == 0)
                net = saved - lost
                shrunk = net / (len(matched) + shrinkage_prior)
                # Expected total win contribution weighted by fraction of cell covered
                expected_gain = (len(matched) / max(1, len(cell_rows))) * shrunk
                if shrunk >= min_shrunk_net and expected_gain > best_score:
                    best_score = expected_gain
                    r_copy = dict(rule_tmpl)
                    r_copy["rule_id"] = f"stat_{cell}_{cname}_{pname}"[:48]
                    r_copy["when"] = dict(pred)
                    best_rule = r_copy
                    best_desc = f"{cell}: {cname}({pname}, net={net:+d}/{len(matched)}, shrunk={shrunk:+.3f})"

        if best_rule is not None:
            chosen_rules.append(best_rule)
        rationale_parts.append(best_desc)

    return dict(
        plan_name="statistical_context_selector",
        rationale=" ; ".join(rationale_parts),
        rules=chosen_rules,
    )
