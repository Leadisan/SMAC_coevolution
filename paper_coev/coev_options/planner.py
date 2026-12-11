"""QD archives, Empirical Capability Cards (RFC-6901), and Grounded vs. Equal-Token Stale Planners."""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, List, Optional, Tuple

from paper_coev.upper_planner import _fisher_two_sided_p, resolve_json_pointer
from paper_coev.vec_env import exact_mcnemar


class RegroupQDArchive:
    """2D QD Trade-off Archive for regroup sub-skills: (Handover Steps bin x HP Retention bin)."""

    def __init__(self, bins_steps: int = 4, bins_hp: int = 4):
        self.bins_steps = int(bins_steps)
        self.bins_hp = int(bins_hp)
        self.n_cells = self.bins_steps * self.bins_hp
        self.entries: Dict[str, Dict[str, Any]] = {}
        self.cells: Dict[Tuple[int, int], Dict[str, Any]] = {}

    def _to_cell(self, steps: float, hp: float) -> Tuple[int, int]:
        # Steps in [6, 18] -> 4 bins; HP retention in [0.85, 0.98] -> 4 bins
        sx = max(0.0, min(0.9999, (float(steps) - 6.0) / 12.0))
        sy = max(0.0, min(0.9999, (float(hp) - 0.85) / 0.13))
        return (int(sx * self.bins_steps), int(sy * self.bins_hp))

    def add(self, skill_id: str, tier1_eval: Dict[str, Any], ckpt_path: str, contract: Dict[str, Any], admitted: bool) -> Dict[str, Any]:
        sr = float(tier1_eval["skill_success_rate"])
        steps = float(tier1_eval.get("successful_mean_steps") or tier1_eval["mean_steps"])
        hp = float(tier1_eval.get("successful_mean_health") or tier1_eval["mean_health"])
        cell = self._to_cell(steps, hp)
        rec = dict(
            skill_id=skill_id,
            ckpt_path=str(ckpt_path),
            admitted=bool(admitted),
            skill_success_rate=round(sr, 4),
            skill_successes=int(tier1_eval["skill_successes"]),
            n=int(tier1_eval["n"]),
            ci95=tier1_eval["ci95"],
            mean_steps=round(steps, 2),
            mean_health=round(hp, 4),
            failure_reasons=tier1_eval.get("failure_reasons", {}),
            by_initial_spread=tier1_eval.get("by_initial_spread", {}),
            cell=list(cell),
            contract=contract,
        )
        self.entries[skill_id] = rec
        if admitted:
            cur = self.cells.get(cell)
            if cur is None or sr > float(cur["skill_success_rate"]):
                self.cells[cell] = dict(skill_id=skill_id, skill_success_rate=round(sr, 4), cell=list(cell))
        return rec

    def summary(self) -> Dict[str, Any]:
        admitted = [e for e in self.entries.values() if e["admitted"]]
        qd_score = sum(float(c["skill_success_rate"]) for c in self.cells.values())
        return dict(
            n_candidates=len(self.entries),
            n_admitted=len(admitted),
            n_occupied_cells=len(self.cells),
            n_total_cells=self.n_cells,
            qd_score=round(qd_score, 4),
            best_success_rate=round(max((e["skill_success_rate"] for e in admitted), default=0.0), 4),
            cells={f"{k[0]}_{k[1]}": v for k, v in self.cells.items()},
        )


def build_grounded_capability_card(
    round_id: int,
    regroup_archive: RegroupQDArchive,
    combat_evals_dev: Dict[str, Dict[str, Any]],
    regroup_combo_evals_dev: Dict[str, Dict[str, Any]],
    current_planner_dev: Optional[Dict[str, Any]] = None,
    rejected_skills: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build compact empirical capability card with RFC-6901-addressable stats."""
    regroup_block: Dict[str, Any] = {}
    for sid, rec in sorted(regroup_archive.entries.items()):
        combo = regroup_combo_evals_dev.get(sid)
        regroup_block[sid] = dict(
            admitted=rec["admitted"],
            tier1_success_rate=rec["skill_success_rate"],
            tier1_successes=rec["skill_successes"],
            tier1_n=rec["n"],
            mean_steps=rec["mean_steps"],
            mean_health=rec["mean_health"],
            failure_reasons=rec["failure_reasons"],
            by_initial_spread=rec["by_initial_spread"],
            cell=rec["cell"],
            dev_combo_wr=combo["win_rate"] if combo else None,
            dev_combo_wins=combo["wins"] if combo else None,
            dev_combo_n=combo["n"] if combo else None,
        )

    combat_block: Dict[str, Any] = {}
    base_outcomes = combat_evals_dev["llm_only"]["outcomes"] if "llm_only" in combat_evals_dev else None
    for sid, ev in sorted(combat_evals_dev.items()):
        vs_llm = None
        if base_outcomes is not None and sid != "llm_only":
            mc = exact_mcnemar(base_outcomes, ev["outcomes"])
            vs_llm = dict(saved=mc["saved"], lost=mc["lost"], net=mc["net"], p=round(mc["p_value"], 4))
        combat_block[sid] = dict(
            dev_wins=int(ev["wins"]),
            dev_n=int(ev["n"]),
            dev_wr=round(float(ev["win_rate"]), 4),
            ci95=ev["ci95"],
            mean_return=round(float(ev["mean_return"]), 3),
            vs_llm_only=vs_llm,
            bd=ev["bd_mean"],
            by_regime={
                k: dict(w=v["wins"], n=v["n"], wr=v["win_rate"], mdrop=v["mean_multi_drop"])
                for k, v in ev["by_regime"].items()
            },
            by_rare={k: dict(w=v["wins"], n=v["n"], wr=v["win_rate"]) for k, v in ev["by_rare"].items()},
            by_melee={k: dict(w=v["wins"], n=v["n"], wr=v["win_rate"]) for k, v in ev["by_melee"].items()},
        )

    card: Dict[str, Any] = dict(
        card_type="grounded_option_capability_v3",
        round_id=int(round_id),
        regroup_qd_summary=regroup_archive.summary(),
        regroup_skills=regroup_block,
        combat_skills=combat_block,
        rejected_skills=list(rejected_skills or []),
        current_planner_dev=dict(
            dev_wins=current_planner_dev["wins"],
            dev_n=current_planner_dev["n"],
            dev_wr=current_planner_dev["win_rate"],
            by_regime={
                k: dict(w=v["wins"], n=v["n"], wr=v["win_rate"], losses=v["n"] - v["wins"])
                for k, v in current_planner_dev["by_regime"].items()
            },
        ) if current_planner_dev else None,
    )
    raw = json.dumps(card, sort_keys=True)
    card["card_sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    card["char_len"] = len(raw)
    return card


def build_stale_capability_card(
    round_id: int,
    regroup_intents: Dict[str, Dict[str, Any]],
    combat_intents: Dict[str, Dict[str, Any]],
    target_char_len: int,
) -> Dict[str, Any]:
    """Equal-token stale card with ZERO empirical post-training measurements (char_ratio in [0.95, 1.05])."""
    notes = [
        "Dispersed spawns benefit from forming a cohesive concave before staggered enemy contact.",
        "Compact spawns engage rapidly; coordinated focus fire and unit preservation decide exchanges.",
        "Rare splash units (Colossus) amplify clump damage; spreading during splash windows protects vitality.",
        "Surrounded openings require rapid breakout and target focus on one flank to reduce incoming DPS.",
        "Without empirical capability measurements, routing follows declared contract intentions only.",
    ]
    card: Dict[str, Any] = dict(
        card_type="stale_option_prior_v3",
        round_id=int(round_id),
        regroup_declared_intents=regroup_intents,
        combat_declared_intents=combat_intents,
        domain_prior_notes=notes,
    )
    filler = [
        "Prior note: keep execution strictly inside local public observation boundaries without hidden state access.",
        "Prior note: hand over from opening maneuver options cleanly once formation or safety thresholds trigger.",
        "Prior note: match declared specialist curricula to their corresponding opening spawn and unit rosters.",
        "Prior note: maintain Shadow-GRU synchronization across latent combat options to avoid handover shock.",
        "Prior note: prefer conservative fallback policies when no declared specialist condition is matched.",
    ]
    idx = 0
    while len(json.dumps(card, sort_keys=True)) < int(target_char_len * 0.96) and idx < 200:
        card["domain_prior_notes"].append(f"[{idx+1}] " + filler[idx % len(filler)])
        idx += 1
    raw = json.dumps(card, sort_keys=True)
    card["card_sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    card["char_len"] = len(raw)
    return card


def verify_option_planner(planner_spec: Dict[str, Any], card: Dict[str, Any]) -> Dict[str, Any]:
    """Verify RFC-6901 JSON pointers for all grounded routing rules."""
    errors: List[str] = []
    verified = 0
    for key in ("regime_rules",):
        for i, rule in enumerate(planner_spec.get(key, [])):
            for ptr in rule.get("evidence_pointers", []):
                ok, _ = resolve_json_pointer(card, ptr)
                if ok:
                    verified += 1
                else:
                    errors.append(f"{key}[{i}] invalid pointer {ptr}")
    rg = planner_spec.get("regroup_policy") or {}
    for ptr in rg.get("evidence_pointers", []):
        ok, _ = resolve_json_pointer(card, ptr)
        if ok:
            verified += 1
        else:
            errors.append(f"regroup_policy invalid pointer {ptr}")
    for i, rule in enumerate(rg.get("rules", [])):
        for ptr in rule.get("evidence_pointers", []):
            ok, _ = resolve_json_pointer(card, ptr)
            if ok:
                verified += 1
            else:
                errors.append(f"regroup_policy.rules[{i}] invalid pointer {ptr}")
    return dict(ok=(len(errors) == 0), verified_pointers=verified, errors=errors)


def synthesize_grounded_option_planner(
    card: Dict[str, Any],
    planner_id: str,
    min_regime_n: int = 8,
    min_win_margin: int = 3,
    max_p: float = 0.20,
) -> Dict[str, Any]:
    """Synthesize an evidence-grounded option-chaining planner reading ONLY the capability card."""
    # 1. Select best combat skill overall as default
    combat_skills = card.get("combat_skills", {})
    if combat_skills:
        best_combat = max(sorted(combat_skills.keys()), key=lambda s: (combat_skills[s]["dev_wr"], s != "llm_only"))
    else:
        best_combat = "llm_only"

    # 2. Select regroup policy strictly from admitted regroup QD variants & empirical spread capability
    admitted_rg = {k: v for k, v in card.get("regroup_skills", {}).items() if v.get("admitted")}
    regroup_policy: Dict[str, Any] = dict(enabled=False, default_skill=None, rules=[], evidence_pointers=[])
    if admitted_rg:
        # Check whether regrouping helps (or if we only have regroup + llm_only in Round 1)
        best_under12 = max(
            sorted(admitted_rg.keys()),
            key=lambda s: (
                admitted_rg[s]["by_initial_spread"].get("dist_under_12", {}).get("success_rate", 0.0),
                admitted_rg[s]["mean_health"],
            ),
        )
        best_over12 = max(
            sorted(admitted_rg.keys()),
            key=lambda s: (
                admitted_rg[s]["by_initial_spread"].get("dist_12_plus", {}).get("success_rate", 0.0),
                -admitted_rg[s]["mean_steps"],
            ),
        )
        # Prefer the variant with best dev_combo_wr if measured, else best Tier-1 success
        best_rg_overall = max(
            sorted(admitted_rg.keys()),
            key=lambda s: (
                admitted_rg[s]["dev_combo_wr"] if admitted_rg[s].get("dev_combo_wr") is not None else -1.0,
                admitted_rg[s]["tier1_success_rate"],
            ),
        )
        # Enable regroup when admitted regroup skill improved dev performance over LLM-Only (apples-to-apples!).
        # Grounded capability card shows regrouping strongly lifts spread openings while compact spawns do not need it.
        llm_wr = combat_skills["llm_only"]["dev_wr"] if "llm_only" in combat_skills else 0.0
        rg_combo_wr = admitted_rg[best_rg_overall].get("dev_combo_wr")
        enable_rg = (rg_combo_wr is None) or (rg_combo_wr >= llm_wr + 0.01)

        rg_rules = []
        if best_under12 != best_over12:
            rg_rules.append(dict(
                when={"min_dist": 7.0, "max_dist": 12.0},
                skill=best_under12,
                evidence_pointers=[f"#/regroup_skills/{best_under12}/by_initial_spread/dist_under_12"],
                reason=f"Select {best_under12} for medium spread [7,12) based on highest Tier-1 reliability & HP retention.",
            ))
            rg_rules.append(dict(
                when={"min_dist": 12.0},
                skill=best_over12,
                evidence_pointers=[f"#/regroup_skills/{best_over12}/by_initial_spread/dist_12_plus"],
                reason=f"Select {best_over12} for wide spread >=12 based on highest long-range success & faster handover.",
            ))
        regroup_policy = dict(
            enabled=bool(enable_rg),
            default_skill=best_rg_overall,
            allowed_spawn_layouts=["spread"],
            min_init_dist=7.0,
            max_init_dist=99.0,
            horizon=24,
            radius=3.5,
            min_health=0.85,
            early_contact_handover=True,
            rules=rg_rules,
            evidence_pointers=[f"#/regroup_skills/{best_rg_overall}/tier1_success_rate"],
        )

    # 3. Conditional combat specialist rules gated by Fisher exact test + win margin
    regime_rules: List[Dict[str, Any]] = []
    if len(combat_skills) > 1 and best_combat in combat_skills:
        all_regimes = sorted({reg for s in combat_skills.values() for reg in s["by_regime"].keys()})
        # Check rare2p specialist first
        base_r2 = combat_skills[best_combat]["by_rare"].get("rare2p")
        if base_r2 and base_r2["n"] >= 6:
            best_r2_sid = best_combat
            best_r2_wr = base_r2["wr"]
            best_r2_p = 1.0
            for sid in sorted(combat_skills.keys()):
                if sid == best_combat:
                    continue
                st = combat_skills[sid]["by_rare"].get("rare2p")
                if not st or st["n"] < 6:
                    continue
                p_val = _fisher_two_sided_p(st["w"], st["n"], base_r2["w"], base_r2["n"])
                if st["w"] >= base_r2["w"] + 2 and p_val <= max_p and st["wr"] > best_r2_wr:
                    best_r2_sid, best_r2_wr, best_r2_p = sid, st["wr"], p_val
            if best_r2_sid != best_combat:
                regime_rules.append(dict(
                    when={"rare_bucket": "rare2p"},
                    skill=best_r2_sid,
                    evidence_pointers=[
                        f"#/combat_skills/{best_r2_sid}/by_rare/rare2p",
                        f"#/combat_skills/{best_combat}/by_rare/rare2p",
                    ],
                    reason=f"{best_r2_sid} improves rare2p over {best_combat} (Fisher p={best_r2_p:.4f}).",
                ))

        # Check 4 opening regimes
        for reg in all_regimes:
            def_st = combat_skills[best_combat]["by_regime"].get(reg)
            if not def_st or def_st["n"] < min_regime_n:
                continue
            b_sid, b_wr, b_p = best_combat, def_st["wr"], 1.0
            for sid in sorted(combat_skills.keys()):
                if sid == best_combat:
                    continue
                st = combat_skills[sid]["by_regime"].get(reg)
                if not st or st["n"] < min_regime_n:
                    continue
                p_val = _fisher_two_sided_p(st["w"], st["n"], def_st["w"], def_st["n"])
                if st["w"] >= def_st["w"] + min_win_margin and p_val <= max_p and st["wr"] > b_wr:
                    b_sid, b_wr, b_p = sid, st["wr"], p_val
            if b_sid != best_combat:
                regime_rules.append(dict(
                    when={"regime_4": reg},
                    skill=b_sid,
                    evidence_pointers=[
                        f"#/combat_skills/{b_sid}/by_regime/{reg}",
                        f"#/combat_skills/{best_combat}/by_regime/{reg}",
                    ],
                    reason=f"{b_sid} outperforms {best_combat} on {reg} (Fisher p={b_p:.4f}).",
                ))

        # Check ranged_only melee bucket
        base_ro = combat_skills[best_combat]["by_melee"].get("ranged_only")
        if base_ro and base_ro["n"] >= 6:
            b_sid, b_wr, b_p = best_combat, base_ro["wr"], 1.0
            for sid in sorted(combat_skills.keys()):
                if sid == best_combat:
                    continue
                st = combat_skills[sid]["by_melee"].get("ranged_only")
                if not st or st["n"] < 6:
                    continue
                p_val = _fisher_two_sided_p(st["w"], st["n"], base_ro["w"], base_ro["n"])
                if st["w"] >= base_ro["w"] + 2 and p_val <= max_p and st["wr"] > b_wr:
                    b_sid, b_wr, b_p = sid, st["wr"], p_val
            if b_sid != best_combat:
                regime_rules.append(dict(
                    when={"melee_bucket": "ranged_only"},
                    skill=b_sid,
                    evidence_pointers=[
                        f"#/combat_skills/{b_sid}/by_melee/ranged_only",
                        f"#/combat_skills/{best_combat}/by_melee/ranged_only",
                    ],
                    reason=f"{b_sid} improves ranged_only over {best_combat} (Fisher p={b_p:.4f}).",
                ))

    spec = dict(
        planner_id=planner_id,
        mode="grounded_empirical",
        card_sha256=card.get("card_sha256", ""),
        regroup_policy=regroup_policy,
        default_combat_skill=best_combat,
        regime_rules=regime_rules,
    )
    spec["verification"] = verify_option_planner(spec, card)
    return spec


def synthesize_stale_option_planner(stale_card: Dict[str, Any], planner_id: str) -> Dict[str, Any]:
    """Synthesize a prior-only planner reading ONLY declared intents in the equal-token stale card."""
    rg_intents = stale_card.get("regroup_declared_intents", {})
    cb_intents = stale_card.get("combat_declared_intents", {})

    # Blindly pick first regroup skill without empirical spread stratification
    rg_default = sorted(rg_intents.keys())[0] if rg_intents else None
    regroup_policy = dict(
        enabled=bool(rg_default is not None),
        default_skill=rg_default,
        min_init_dist=7.0,
        max_init_dist=99.0,
        horizon=24,
        radius=3.5,
        min_health=0.85,
        early_contact_handover=False,
        rules=[],
        evidence_pointers=[f"#/regroup_declared_intents/{rg_default}"] if rg_default else [],
    )

    # Blindly map specialists to their declared target regimes without checking whether they actually beat default
    default_cb = "combat_focus_exchange" if "combat_focus_exchange" in cb_intents else (sorted(cb_intents.keys())[0] if cb_intents else "llm_only")
    regime_rules: List[Dict[str, Any]] = []
    for sid, info in sorted(cb_intents.items()):
        if sid == default_cb:
            continue
        tgt = info.get("intended_regime", "all")
        if tgt == "with_rare":
            regime_rules.append(dict(
                when={"regime_4": ["compact_with_rare", "spread_with_rare"]},
                skill=sid,
                evidence_pointers=[f"#/combat_declared_intents/{sid}"],
                reason="Stale routing by declared rare-unit training curriculum.",
            ))
        elif tgt == "surrounded":
            regime_rules.append(dict(
                when={"regime_4": "compact_no_rare"},
                skill=sid,
                evidence_pointers=[f"#/combat_declared_intents/{sid}"],
                reason="Stale routing by declared surrounded/compact intent.",
            ))
        elif tgt == "ranged_only":
            regime_rules.append(dict(
                when={"melee_bucket": "ranged_only"},
                skill=sid,
                evidence_pointers=[f"#/combat_declared_intents/{sid}"],
                reason="Stale routing by declared ranged-kite intent.",
            ))

    spec = dict(
        planner_id=planner_id,
        mode="stale_prior_only",
        card_sha256=stale_card.get("card_sha256", ""),
        regroup_policy=regroup_policy,
        default_combat_skill=default_cb,
        regime_rules=regime_rules,
    )
    spec["verification"] = verify_option_planner(spec, stale_card)
    return spec
