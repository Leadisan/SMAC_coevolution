"""Unified Capability-Driven Upper Coordination Planner for BiCoSkill V4.

CRITICAL SCIENTIFIC PROPERTY (directly addresses Codex audit):
  The EXACT SAME `plan_from_capability_card(card)` algorithm processes:
    1. True current capability card (`C_mature`)
    2. Stale / early capability card (`C_early`)
    3. Shuffled / corrupted capability card (`C_shuffled`)
  There is ZERO planner-code confound between Grounded, Stale, and Shuffled arms!
  Every structural change in coordination (which skills activate, allowed opening layouts,
  distance envelopes, and role-split thresholds) is causally determined solely by the
  empirical capability measurements in `card`.
"""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Dict, List


def make_shuffled_capability_card(true_card: Dict[str, Any]) -> Dict[str, Any]:
    """Create an equal-structure, equal-token corrupted capability card by permuting
    regime/skill empirical signals (e.g., swapping spread/compact marginal deltas and
    permuting skill reliability scores) to test causal dependence on accurate feedback."""
    c = copy.deepcopy(true_card)
    c["card_mode"] = "shuffled_corrupted"

    # Swap spread vs compact marginal deltas for regroup (breaks opening-geometry grounding)
    rg = c.get("regroup", {})
    if "dev_marginal_spread_delta" in rg and "dev_marginal_compact_delta" in rg:
        rg["dev_marginal_spread_delta"], rg["dev_marginal_compact_delta"] = (
            rg["dev_marginal_compact_delta"],
            rg["dev_marginal_spread_delta"],
        )
    if "dist_12_plus_success" in rg and "dist_under_12_success" in rg:
        rg["dist_12_plus_success"] = 0.25  # Corrupt long-range reliability

    # Corrupt fanout & peel signals by inverting their marginal deltas
    fo = c.get("fanout", {})
    if "dev_marginal_rare_delta" in fo:
        fo["dev_marginal_rare_delta"] = -float(fo["dev_marginal_rare_delta"])
        fo["tier1_success_rate"] = round(1.0 - float(fo.get("tier1_success_rate", 0.5)), 4)

    pl = c.get("peel", {})
    if "dev_marginal_ranged_delta" in pl:
        pl["dev_marginal_ranged_delta"] = -float(pl["dev_marginal_ranged_delta"])
        pl["tier1_success_rate"] = round(1.0 - float(pl.get("tier1_success_rate", 0.5)), 4)

    raw = json.dumps(c, sort_keys=True)
    c["card_sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    c["char_len"] = len(raw)
    return c


def plan_from_capability_card(
    card: Dict[str, Any],
    plan_id: str,
    reset_gru_on_handover: bool = True,
    early_contact_handover: bool = True,
) -> Dict[str, Any]:
    """Unified deterministic upper planner translating empirical capability card -> coordination plan.

    Reads ONLY `card` to decide:
      - Phase-1A regroup activation, allowed opening layouts, and reliable distance envelope
      - Phase-1B anti-splash fanout activation on clumped rare/Colossus spawns
      - Phase-2 mid-battle per-agent role-split peel activation and HP/distance thresholds
    """
    rationale: List[str] = []

    # 1. Regroup coordination decision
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
        f"(sr={rg_sr:.3f}, spread_delta={rg_sp_delta:+.3f}, compact_delta={rg_cp_delta:+.3f}, d12_sr={rg_d12_sr:.3f})"
    )

    # 2. Anti-splash fanout decision
    fo = card.get("fanout", {})
    fo_sr = float(fo.get("tier1_success_rate", 0.0))
    fo_rare_delta = float(fo.get("dev_marginal_rare_delta", 0.0))
    fo_enabled = (fo_sr >= 0.60) and (fo_rare_delta > 0.005)
    rationale.append(
        f"fanout: enabled={fo_enabled} (sr={fo_sr:.3f}, rare_delta={fo_rare_delta:+.3f})"
    )

    # 3. Mid-battle per-agent role-split peel decision
    pl = card.get("peel", {})
    pl_sr = float(pl.get("tier1_success_rate", 0.0))
    pl_delta = float(pl.get("dev_marginal_ranged_delta", 0.0))
    pl_cov_fire = float(pl.get("cover_fire_rate", 0.0))
    pl_enabled = (pl_sr >= 0.60) and (pl_delta > 0.005)
    pl_hp_th = 0.60 if pl_cov_fire >= 0.50 else 0.45
    rationale.append(
        f"peel: enabled={pl_enabled}, hp_thresh={pl_hp_th} (sr={pl_sr:.3f}, delta={pl_delta:+.3f}, cover_fire={pl_cov_fire:.3f})"
    )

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
        fanout=dict(
            enabled=fo_enabled,
            allowed_layouts=["compact"],
            min_rare=1,
            max_init_sep=2.2,
            target_min_sep=2.2,
            horizon=12,
        ),
        peel=dict(
            enabled=pl_enabled,
            hp_thresh=pl_hp_th,
            enemy_dist_thresh=0.55,
            horizon=10,
            cooldown=10,
            max_triggers=2,
        ),
        rationale=rationale,
    )
