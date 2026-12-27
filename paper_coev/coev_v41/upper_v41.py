"""Unified Capability-Driven Upper Planner for BiCoSkill V4.1.

The EXACT SAME `plan_from_capability_card_v41(card)` algorithm processes:
  1. True current capability card (`C_mature`)
  2. Stale / early capability card (`C_early`)
  3. Shuffled / corrupted capability card (`C_shuffled`)

Decides BOTH:
  - Phase-1 opening skill dispatch (`regroup`: enabled, allowed_layouts, max_dist envelope)
  - Phase-2 regime-conditional combat specialist routing (`combat_general` vs `combat_specialist`)
strictly from empirical capability signals in `card`. Zero planner-code confound!
"""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Dict, List


ALL_COMBAT_BUCKETS = [
    "melee_heavy__no_rare",
    "melee_heavy__with_rare",
    "balanced__no_rare",
    "balanced__with_rare",
    "ranged_only__no_rare",
    "ranged_only__with_rare",
]


def make_shuffled_capability_card_v41(true_card: Dict[str, Any]) -> Dict[str, Any]:
    """Equal-structure, equal-length corrupted capability card permuting regime-skill groundings."""
    c = copy.deepcopy(true_card)
    c["card_mode"] = "shuffled_corrupted"

    rg = c.get("regroup", {})
    if "dev_marginal_spread_delta" in rg and "dev_marginal_compact_delta" in rg:
        rg["dev_marginal_spread_delta"], rg["dev_marginal_compact_delta"] = (
            rg["dev_marginal_compact_delta"],
            rg["dev_marginal_spread_delta"],
        )
    if "dist_12_plus_success" in rg:
        rg["dist_12_plus_success"] = 0.25

    sp = c.get("combat_specialist", {})
    bd = sp.get("bucket_deltas", {})
    if bd:
        # Invert all bucket deltas so upper routes specialist to the WRONG regimes!
        sp["bucket_deltas"] = {k: round(-float(v), 4) for k, v in bd.items()}

    raw = json.dumps(c, sort_keys=True)
    c["card_sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    c["char_len"] = len(raw)
    return c


def plan_from_capability_card_v41(
    card: Dict[str, Any],
    plan_id: str,
    reset_gru_on_handover: bool = False,
    early_contact_handover: bool = True,
) -> Dict[str, Any]:
    """Unified deterministic upper planner translating empirical capability card -> multi-skill plan."""
    rationale: List[str] = []

    # 1. Phase-1 Regroup dispatch
    rg = card.get("regroup", {})
    rg_sr = float(rg.get("tier1_success_rate", 0.0))
    rg_sp_delta = float(rg.get("dev_marginal_spread_delta", 0.0))
    rg_cp_delta = float(rg.get("dev_marginal_compact_delta", 0.0))
    rg_d12_sr = float(rg.get("dist_12_plus_success", 0.0))

    rg_layouts: List[str] = []
    if rg_sr >= 0.65:
        if rg_sp_delta > 0.01:
            rg_layouts.append("spread")
        if rg_cp_delta > 0.01:
            rg_layouts.append("compact")
    rg_enabled = len(rg_layouts) > 0
    rg_max_dist = 99.0 if rg_d12_sr >= 0.65 else 12.0
    rationale.append(
        f"regroup: enabled={rg_enabled}, layouts={rg_layouts}, max_dist={rg_max_dist} "
        f"(sr={rg_sr:.3f}, spread_d={rg_sp_delta:+.3f}, compact_d={rg_cp_delta:+.3f}, d12={rg_d12_sr:.3f})"
    )

    # 2. Phase-2 Regime-Conditional Combat Specialist Routing
    sp = card.get("combat_specialist", {})
    sp_available = bool(sp.get("available", False))
    b_deltas = sp.get("bucket_deltas", {})
    b_counts = sp.get("bucket_counts", {})
    combat_routing: Dict[str, str] = {"default": "combat_general"}
    routed_to_spec: List[str] = []
    for bk in ALL_COMBAT_BUCKETS:
        delta = float(b_deltas.get(bk, 0.0))
        cnt = int(b_counts.get(bk, 0))
        # Require positive dev gain >= +1.5pp (or >= +2.0pp for tiny buckets) to route to specialist
        thresh = 0.015 if cnt >= 10 else 0.03
        if sp_available and delta >= thresh:
            combat_routing[bk] = "combat_specialist"
            routed_to_spec.append(f"{bk}({delta:+.3f})")
        else:
            combat_routing[bk] = "combat_general"
    rationale.append(f"combat_routing: specialist_buckets={routed_to_spec}")

    return dict(
        plan_id=plan_id,
        card_mode=card.get("card_mode", "true_empirical"),
        card_sha256=card.get("card_sha256", ""),
        reset_gru_on_handover=bool(reset_gru_on_handover),
        regroup=dict(
            enabled=rg_enabled,
            allowed_layouts=rg_layouts,
            min_dist=7.0,
            max_dist=rg_max_dist,
            horizon=24,
            radius=3.5,
            min_health=0.85,
            early_contact_handover=bool(early_contact_handover),
        ),
        combat_routing=combat_routing,
        rationale=rationale,
    )
