"""Audited Upper-Level Planner Synthesis, Evidence-Pointer Verification, and Exploration Contracts."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .ppo_trainer import RewardContractSandbox


def _fisher_two_sided_p(w1: int, n1: int, w2: int, n2: int) -> float:
    """Exact two-sided Fisher's exact test p-value for two binomial proportions w1/n1 vs w2/n2."""
    if n1 <= 0 or n2 <= 0:
        return 1.0
    a, b = int(w1), int(n1 - w1)
    c, d = int(w2), int(n2 - w2)
    if min(a, b, c, d) < 0:
        return 1.0
    r1 = a + b
    r2 = c + d
    c1 = a + c
    n = r1 + r2
    denom = math.comb(n, c1)
    if denom == 0:
        return 1.0

    def _prob(x: int) -> float:
        return (math.comb(r1, x) * math.comb(r2, c1 - x)) / denom

    p_obs = _prob(a)
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    p_sum = 0.0
    for x in range(lo, hi + 1):
        px = _prob(x)
        if px <= p_obs + 1e-12:
            p_sum += px
    return float(min(1.0, p_sum))


def resolve_json_pointer(doc: Dict[str, Any], pointer: str) -> Tuple[bool, Any]:
    """Resolve an RFC-6901 style JSON pointer (#/a/b/c) against a frozen capability card."""
    from urllib.parse import unquote
    import re
    if not isinstance(pointer, str):
        return False, None
    if pointer.startswith("#"):
        pointer = unquote(pointer[1:])
    if pointer == "":
        return True, doc
    if not pointer.startswith("/"):
        return False, None
    cur = doc
    for part in pointer[1:].split("/"):
        if re.search(r"~(?![01])", part):
            return False, None
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and re.fullmatch(r"0|[1-9][0-9]*", part):
            if int(part) >= len(cur):
                return False, None
            cur = cur[int(part)]
        else:
            return False, None
    return True, cur


def verify_planner_response(
    planner_spec: Dict[str, Any],
    card: Dict[str, Any],
    valid_skill_ids: List[str],
    require_empirical_evidence: bool = True,
) -> Dict[str, Any]:
    """Strictly verify declarative planner schema, skill references, and JSON-pointer citations."""
    errors: List[str] = []
    if not isinstance(planner_spec, dict):
        return dict(ok=False, errors=["planner_spec must be a dict"])
    default_skill = planner_spec.get("default_skill")
    if default_skill not in valid_skill_ids:
        errors.append(f"default_skill {default_skill!r} not in {valid_skill_ids}")

    n_rules = 0
    verified_pointers = 0
    for rule_list_key in ("regime_rules", "phase_rules"):
        rules = planner_spec.get(rule_list_key, [])
        if not isinstance(rules, list):
            errors.append(f"{rule_list_key} must be a list")
            continue
        for idx, r in enumerate(rules):
            n_rules += 1
            sid = r.get("skill")
            if sid not in valid_skill_ids:
                errors.append(f"{rule_list_key}[{idx}] unknown skill {sid!r}")
            if not isinstance(r.get("when"), dict) or not r["when"]:
                errors.append(f"{rule_list_key}[{idx}] missing non-empty 'when' predicate")
            ptrs = r.get("evidence_pointers", [])
            if require_empirical_evidence:
                if not ptrs:
                    errors.append(f"{rule_list_key}[{idx}] missing evidence_pointers")
                for p in ptrs:
                    ok, _ = resolve_json_pointer(card, p)
                    if not ok:
                        errors.append(f"{rule_list_key}[{idx}] invalid JSON pointer {p!r}")
                    else:
                        verified_pointers += 1

    return dict(
        ok=(len(errors) == 0),
        errors=errors,
        n_rules=n_rules,
        verified_pointers=verified_pointers,
    )


def build_p0_default_planner(base_skill_id: str = "S0_base") -> Dict[str, Any]:
    """Round-0 baseline planner P0: routes everything to the base skill."""
    return dict(
        planner_id="P0_base",
        coevolution_mechanism="system_context_and_schedule_update_frozen_llm",
        mode="baseline",
        default_skill=base_skill_id,
        switch_cooldown=8,
        regime_rules=[],
        phase_rules=[],
        rationale="Initial unspecialized planner executing base skill S0 across all regimes.",
    )


def synthesize_grounded_planner(
    grounded_card: Dict[str, Any],
    planner_id: str = "P1_grounded",
    min_regime_n: int = 8,
    min_win_margin: int = 4,
    max_p: float = 0.15,
) -> Dict[str, Any]:
    """Evidence-grounded planner synthesis reading ONLY the Compact Grounded Capability Card.

    Selects the empirically strongest skill per opening regime_4 (with tie-breaking toward
    overall stronger / lower wasted-move skill) and cites exact RFC-6901 JSON pointers!
    Also checks whether any rare_bucket (e.g., rare2p) or melee_bucket has a strong specialist.
    """
    skills = grounded_card["skills"]
    base_id = grounded_card.get("base_skill_id", sorted(skills.keys())[0])
    # Pick overall best dev skill as default fallback
    best_default = max(
        sorted(skills.keys()),
        key=lambda sid: (skills[sid]["dev_wr"], -skills[sid]["round_added"]),
    )

    regime_rules: List[Dict[str, Any]] = []
    # Collect all observed regime_4 keys
    all_regimes = sorted({reg for s in skills.values() for reg in s["by_regime"].keys()})

    # Check if any specialist strongly dominates rare2p (>=2 rare units — key for OOD-Roster!)
    rare2p_best = None
    rare2p_base = skills[best_default]["by_rare"].get("rare2p")
    for sid in sorted(skills.keys()):
        r2 = skills[sid]["by_rare"].get("rare2p")
        if r2 and r2["n"] >= 6:
            if rare2p_best is None or r2["wr"] > rare2p_best[1]["wr"]:
                rare2p_best = (sid, r2)
    if rare2p_best is not None and rare2p_best[0] != best_default and rare2p_base is not None:
        base_w = rare2p_base["w"]
        base_n = rare2p_base["n"]
        p_r2 = _fisher_two_sided_p(rare2p_best[1]["w"], rare2p_best[1]["n"], base_w, base_n)
        if rare2p_best[1]["w"] >= base_w + max(3, min_win_margin // 2) and p_r2 <= max_p:
            sid = rare2p_best[0]
            regime_rules.append(dict(
                when={"rare_bucket": "rare2p"},
                skill=sid,
                evidence_pointers=[
                    f"#/skills/{sid}/by_rare/rare2p",
                    f"#/skills/{best_default}/by_rare/rare2p",
                ],
                reason=(
                    f"{sid} achieved {rare2p_best[1]['w']}/{rare2p_best[1]['n']} on rare2p vs "
                    f"{best_default} {base_w}/{base_n} (Fisher p={p_r2:.4f})."
                ),
            ))

    # Route each of the 4 core opening regimes by verified empirical dev margin AND significance gate
    for reg in all_regimes:
        def_stats = skills[best_default]["by_regime"].get(reg)
        if not def_stats or def_stats["n"] < min_regime_n:
            continue
        best_sid = best_default
        best_w = def_stats["w"]
        best_wr = def_stats["wr"]
        best_p = 1.0
        for sid in sorted(skills.keys()):
            st = skills[sid]["by_regime"].get(reg)
            if not st or st["n"] < min_regime_n:
                continue
            p_reg = _fisher_two_sided_p(st["w"], st["n"], def_stats["w"], def_stats["n"])
            if st["w"] >= def_stats["w"] + min_win_margin and p_reg <= max_p and st["wr"] > best_wr:
                best_sid = sid
                best_w = st["w"]
                best_wr = st["wr"]
                best_p = p_reg
        if best_sid != best_default:
            regime_rules.append(dict(
                when={"regime_4": reg},
                skill=best_sid,
                evidence_pointers=[
                    f"#/skills/{best_sid}/by_regime/{reg}",
                    f"#/skills/{best_default}/by_regime/{reg}",
                ],
                reason=(
                    f"Empirically {best_sid} wins {best_w}/{def_stats['n']} ({best_wr*100:.1f}%) "
                    f"vs default {best_default} {def_stats['w']}/{def_stats['n']} ({def_stats['wr']*100:.1f}%) "
                    f"on {reg} (Fisher p={best_p:.4f})."
                ),
            ))

    # Optional mid-battle attrition handover if a distinct compact-strong skill outperforms
    # on compact fights while spread fights use a regrouping opener
    phase_rules: List[Dict[str, Any]] = []
    compact_no_rare_best = best_default
    for r in regime_rules:
        if r["when"].get("regime_4") == "compact_no_rare":
            compact_no_rare_best = r["skill"]
    spread_no_rare_best = best_default
    for r in regime_rules:
        if r["when"].get("regime_4") == "spread_no_rare":
            spread_no_rare_best = r["skill"]
    if (
        compact_no_rare_best != spread_no_rare_best
        and "compact_no_rare" in skills[compact_no_rare_best]["by_regime"]
        and skills[compact_no_rare_best]["by_regime"]["compact_no_rare"]["wr"]
        > skills[spread_no_rare_best]["by_regime"]["compact_no_rare"]["wr"] + 0.05
    ):
        phase_rules.append(dict(
            when={"phase": "attrition", "spawn_layout": "spread", "max_ally_spread": 5.5, "min_step": 14},
            skill=compact_no_rare_best,
            evidence_pointers=[
                f"#/skills/{compact_no_rare_best}/by_regime/compact_no_rare",
                f"#/skills/{spread_no_rare_best}/by_regime/compact_no_rare",
            ],
            reason=(
                f"Once spread squads regroup (ally_spread<=5.5) into late attrition, hand over to "
                f"close-quarters specialist {compact_no_rare_best}."
            ),
        ))

    spec = dict(
        planner_id=planner_id,
        coevolution_mechanism="system_context_and_schedule_update_frozen_llm",
        mode="grounded_empirical",
        card_sha256=grounded_card.get("card_sha256", ""),
        default_skill=best_default,
        switch_cooldown=8,
        regime_rules=regime_rules,
        phase_rules=phase_rules,
        rationale=(
            f"Grounded planner synthesized strictly from Compact Capability Card (round {grounded_card['round_id']}); "
            f"default={best_default}, {len(regime_rules)} regime rules, {len(phase_rules)} phase handover rules."
        ),
    )
    ver = verify_planner_response(spec, grounded_card, sorted(skills.keys()), require_empirical_evidence=True)
    spec["verification"] = ver
    return spec


def synthesize_stale_planner(
    stale_card: Dict[str, Any],
    planner_id: str = "P1_stale",
) -> Dict[str, Any]:
    """Ablation planner built strictly from the Stale Capability Card (ZERO K1 empirical data!).

    Routes purely by each skill's declared pre-training intent/target_regime, illustrating
    what happens when the upper layer plans WITHOUT empirical lower-to-upper capability feedback.
    """
    intents = stale_card["skill_declared_intents"]
    base_id = stale_card.get("base_skill_id", sorted(intents.keys())[0])
    regime_rules: List[Dict[str, Any]] = []

    for sid in sorted(intents.keys()):
        if sid == base_id:
            continue
        intent = intents[sid]
        target = intent.get("intended_regime", "all")
        if target in ("compact_no_rare", "compact_with_rare", "spread_no_rare", "spread_with_rare"):
            regime_rules.append(dict(
                when={"regime_4": target},
                skill=sid,
                evidence_pointers=[f"#/skill_declared_intents/{sid}/intended_regime"],
                reason=f"Stale intent routing: {sid} was trained for {target} (unverified empirically).",
            ))
        elif target == "spread":
            regime_rules.append(dict(
                when={"spawn_layout": "spread"},
                skill=sid,
                evidence_pointers=[f"#/skill_declared_intents/{sid}/intended_regime"],
                reason=f"Stale intent routing: {sid} was trained for spread spawns (unverified).",
            ))
        elif target == "compact":
            regime_rules.append(dict(
                when={"spawn_layout": "compact"},
                skill=sid,
                evidence_pointers=[f"#/skill_declared_intents/{sid}/intended_regime"],
                reason=f"Stale intent routing: {sid} was trained for compact/surrounded spawns (unverified).",
            ))
        elif target == "with_rare":
            regime_rules.append(dict(
                when={"rare_flag": "with_rare"},
                skill=sid,
                evidence_pointers=[f"#/skill_declared_intents/{sid}/intended_regime"],
                reason=f"Stale intent routing: {sid} was trained for rare-unit compositions (unverified).",
            ))

    spec = dict(
        planner_id=planner_id,
        coevolution_mechanism="system_context_and_schedule_update_frozen_llm",
        mode="stale_intent_only",
        card_sha256=stale_card.get("card_sha256", ""),
        default_skill=base_id,
        switch_cooldown=8,
        regime_rules=regime_rules,
        phase_rules=[],
        rationale=(
            f"Stale ablation planner built WITHOUT K1 empirical win-rate table (round {stale_card['round_id']}); "
            f"assigns skills blindly by declared pre-training intent."
        ),
    )
    ver = verify_planner_response(spec, stale_card, sorted(intents.keys()), require_empirical_evidence=True)
    spec["verification"] = ver
    return spec


# ---------------------------------------------------------------------------
# Downward Exploration Contract Synthesizer (Upper -> Lower)
# ---------------------------------------------------------------------------

# Property-level (NON-PRESCRIPTIVE!) bounded AST exploration contracts keyed by weakness profile.
# Notice: these NEVER hardcode action templates ("must move north", "must retreat"); they express
# high-level combat properties (cohesion, uninterrupted focus, avoiding multi-unit splash drops,
# rapid encirclement breakout) and anneal linearly to 0.0 in the last 25% of training!
_CONTRACT_CATALOG = {
    "spread_cohesion": dict(
        contract_id="C_spread_cohesion",
        intended_role="spread_regroup_and_focus",
        target_regime="spread",
        curriculum="pure_reflect",
        reward_expr=(
            "(0.04 * focus_concentration * in_contact) "
            "- (0.04 * wasted_move_when_shootable) "
            "+ (0.03 * (1.0 - clip(ally_spread / 12.0, 0.0, 1.0)) * (1.0 - in_contact))"
        ),
        hypothesis=(
            "On dispersed reflect spawns, encouraging pre-contact squad cohesion and concentrated "
            "focus fire without interrupting ready attacks discovers a stronger spread-engagement skill."
        ),
        falsification_criterion="Must improve spread regime dev win rate or occupy a distinct BD cell with WR >= S0 - 0.05.",
        is_free_exploration=False,
    ),
    "surrounded_breakout": dict(
        contract_id="C_surrounded_breakout",
        intended_role="surrounded_focus_survival",
        target_regime="compact",
        curriculum="pure_surrounded",
        reward_expr=(
            "(0.05 * focus_concentration * in_contact) "
            "- (0.05 * multi_ally_drop) "
            "+ (0.02 * team_hp_frac * in_contact)"
        ),
        hypothesis=(
            "On compact center-surrounded spawns, prioritizing fast single-target focus elimination "
            "while penalizing simultaneous multi-ally damage spikes discovers an encirclement-breaking skill."
        ),
        falsification_criterion="Must improve compact regime dev win rate or win >= 3 paired episodes lost by S0.",
        is_free_exploration=False,
    ),
    "rare_splash_control": dict(
        contract_id="C_rare_splash_control",
        intended_role="rare_unit_preservation_and_anti_splash",
        target_regime="with_rare",
        curriculum="pure_with_rare",
        reward_expr=(
            "(0.04 * (rare_alive > 0) * team_hp_frac * in_contact) "
            "- (0.05 * multi_ally_drop) "
            "+ (0.03 * focus_concentration * in_contact)"
        ),
        hypothesis=(
            "In rare-unit fights (Colossus/Medivac/Baneling), avoiding simultaneous multi-ally splash "
            "drops while keeping high-value rare units alive discovers a rare-composition specialist."
        ),
        falsification_criterion="Must improve with_rare / rare2p dev win rate or provide paired complementarity.",
        is_free_exploration=False,
    ),
    "melee_brawl_tempo": dict(
        contract_id="C_melee_brawl_tempo",
        intended_role="high_tempo_focus_dps",
        target_regime="compact_no_rare",
        curriculum="melee_heavy_curriculum",
        reward_expr=(
            "(0.05 * attack_frac * in_contact) "
            "+ (0.03 * focus_concentration * in_contact) "
            "- (0.04 * wasted_move_when_shootable)"
        ),
        hypothesis=(
            "In skirmishes without rare units, maximizing uninterrupted attack uptime and concentrated "
            "target focus discovers an aggressive DPS-maximizing melee/skirmish skill."
        ),
        falsification_criterion="Must improve no_rare or melee-heavy dev win rate vs S0.",
        is_free_exploration=False,
    ),
    "free_unconstrained": dict(
        contract_id="C_free_exploration",
        intended_role="unconstrained_discovery",
        target_regime="all",
        curriculum="in_dist",
        reward_expr=None,
        hypothesis=(
            "Reserved unconstrained RL exploration slot (zero auxiliary shaping) so lower-level "
            "interaction can discover unexpected winning behaviors outside LLM hypotheses."
        ),
        falsification_criterion="Retained if it improves overall/regime dev win rate or adds QD archive coverage.",
        is_free_exploration=True,
    ),
}


def synthesize_exploration_contracts(
    grounded_card: Dict[str, Any],
    round_next: int,
    n_slots: int = 2,
    used_contract_ids: Optional[List[str]] = None,
    reserve_free_slot: bool = True,
) -> Dict[str, Any]:
    """Diagnose residual failure regimes of current (P_t, K_t) and emit Round t+1 Exploration Contracts.

    GUARANTEES:
      - Reads ONLY the Compact Grounded Capability Card (residual losses per regime).
      - Validates every reward expression through RewardContractSandbox before returning.
      - Never repeats an already-executed contract_id unless all targeted options are exhausted.
      - Always reserves 1 unconstrained free-exploration slot when n_slots >= 2 and reserve_free_slot=True.
    """
    used = set(used_contract_ids or [])
    cur_eval = grounded_card.get("current_planner_dev")
    if cur_eval is None:
        base_id = grounded_card["base_skill_id"]
        reg_map = {
            k: dict(w=v["w"], n=v["n"], wr=v["wr"], losses=v["n"] - v["w"])
            for k, v in grounded_card["skills"][base_id]["by_regime"].items()
        }
    else:
        reg_map = cur_eval["by_regime"]

    # Compute residual failure mass across tactical axes
    spread_losses = sum(v["losses"] for k, v in reg_map.items() if k.startswith("spread_"))
    compact_losses = sum(v["losses"] for k, v in reg_map.items() if k.startswith("compact_"))
    rare_losses = sum(v["losses"] for k, v in reg_map.items() if k.endswith("with_rare"))
    no_rare_losses = sum(v["losses"] for k, v in reg_map.items() if k.endswith("no_rare"))

    spread_n = max(1, sum(v["n"] for k, v in reg_map.items() if k.startswith("spread_")))
    compact_n = max(1, sum(v["n"] for k, v in reg_map.items() if k.startswith("compact_")))
    rare_n = max(1, sum(v["n"] for k, v in reg_map.items() if k.endswith("with_rare")))
    no_rare_n = max(1, sum(v["n"] for k, v in reg_map.items() if k.endswith("no_rare")))

    # Priority score combines failure rate and total residual failure count
    axis_scores = [
        ("spread_cohesion", spread_losses / spread_n + 0.015 * spread_losses, f"spread losses={spread_losses}/{spread_n}"),
        ("surrounded_breakout", compact_losses / compact_n + 0.015 * compact_losses, f"compact losses={compact_losses}/{compact_n}"),
        ("rare_splash_control", rare_losses / rare_n + 0.015 * rare_losses, f"with_rare losses={rare_losses}/{rare_n}"),
        ("melee_brawl_tempo", no_rare_losses / no_rare_n + 0.010 * no_rare_losses, f"no_rare losses={no_rare_losses}/{no_rare_n}"),
    ]
    axis_scores.sort(key=lambda t: t[1], reverse=True)

    # Pick best parent skill in current archive
    skills = grounded_card["skills"]
    best_parent = max(sorted(skills.keys()), key=lambda sid: skills[sid]["dev_wr"])

    targeted_slots = n_slots - 1 if (n_slots >= 2 and reserve_free_slot) else n_slots
    chosen: List[Dict[str, Any]] = []

    for key, score, diag_str in axis_scores:
        if len(chosen) >= targeted_slots:
            break
        tmpl = dict(_CONTRACT_CATALOG[key])
        if tmpl["contract_id"] in used:
            continue
        # Validate AST expression immediately
        if tmpl["reward_expr"]:
            RewardContractSandbox(tmpl["reward_expr"])
        tmpl["round_target"] = int(round_next)
        tmpl["parent_skill_id"] = best_parent
        tmpl["diagnosis_score"] = round(float(score), 4)
        tmpl["diagnosis_evidence"] = diag_str
        chosen.append(tmpl)

    # Fallback if all targeted contracts were already used
    if len(chosen) < targeted_slots:
        for key, score, diag_str in axis_scores:
            if len(chosen) >= targeted_slots:
                break
            tmpl = dict(_CONTRACT_CATALOG[key])
            tmpl["contract_id"] = f"{tmpl['contract_id']}_r{round_next}"
            tmpl["round_target"] = int(round_next)
            tmpl["parent_skill_id"] = best_parent
            tmpl["diagnosis_score"] = round(float(score), 4)
            tmpl["diagnosis_evidence"] = diag_str
            chosen.append(tmpl)

    if n_slots >= 2 and reserve_free_slot:
        free_c = dict(_CONTRACT_CATALOG["free_unconstrained"])
        free_c["contract_id"] = f"C_free_r{round_next}"
        free_c["round_target"] = int(round_next)
        free_c["parent_skill_id"] = best_parent
        free_c["diagnosis_score"] = 0.0
        free_c["diagnosis_evidence"] = "Mandatory unconstrained discovery slot."
        chosen.append(free_c)

    return dict(
        round_next=int(round_next),
        card_sha256=grounded_card.get("card_sha256", ""),
        residual_summary=dict(
            spread=f"{spread_losses}/{spread_n}",
            compact=f"{compact_losses}/{compact_n}",
            with_rare=f"{rare_losses}/{rare_n}",
            no_rare=f"{no_rare_losses}/{no_rare_n}",
        ),
        contracts=chosen,
    )


_FORBIDDEN_STALE_KEYS = (
    "dev_wins",
    "dev_wr",
    "by_regime",
    "vs_base",
    "qd_summary",
    "current_planner_dev",
    "ci95",
)

_NEUTRAL_GLOSSARY_NOTES = [
    "Domain glossary: reflect spawns separate allied units along the left map half while enemy forces mirror across the centerline.",
    "Domain glossary: surrounded spawns place allied units near map center with enemy subgroups approaching along one to four diagonals.",
    "Domain glossary: public step telemetry includes allied alive count, normalized team vitality, pairwise allied spread, and visible enemy count.",
    "Domain glossary: hierarchical skill routing operates at episode opening and optional phase transitions subject to a switch cooldown.",
    "Domain glossary: shadow recurrent synchronization keeps inactive skill hidden states aligned with executed team actions to avoid stale handovers.",
    "Domain glossary: execution strictly forbids reading global state vectors or hidden enemy positions outside visible local observations.",
    "Domain glossary: rare units alter attrition tempo through splash damage or healing and require attention to unit spacing and target priority.",
    "Domain glossary: balanced compositions combine durable front-line melee units with ranged damage dealers requiring uninterrupted attack uptime.",
    "Domain glossary: every declarative routing rule must cite an exact RFC-6901 JSON pointer into the provided capability card document.",
    "Domain glossary: when pre-training intents conflict or lack empirical validation, conservative fallback to the default generalist skill is permitted.",
]


def _sanitize_stale_card(
    stale_card: Dict[str, Any],
    grounded_card: Dict[str, Any],
    valid_skill_ids: List[str],
) -> Dict[str, Any]:
    """Build a strictly whitelisted, zero-leakage stale card retaining only pre-training intents."""
    src_intents = stale_card.get("skill_declared_intents", {}) if isinstance(stale_card, dict) else {}
    clean_intents = {}
    for sid in valid_skill_ids:
        raw_i = src_intents.get(sid, {}) if isinstance(src_intents, dict) else {}
        clean_intents[sid] = dict(
            round_added=int(raw_i.get("round_added", 0)),
            intended_role=str(raw_i.get("intended_role", "unverified_trainable_skill")),
            intended_regime=str(raw_i.get("intended_regime", "all")),
            training_curriculum=str(raw_i.get("training_curriculum", "in_dist")),
            tactical_notes=str(
                raw_i.get("tactical_notes", "Pre-training contract description only; no post-training empirical outcomes.")
            ),
        )
    notes = list(stale_card.get("domain_prior_notes", [])) if isinstance(stale_card, dict) else []
    if not notes:
        notes = list(_NEUTRAL_GLOSSARY_NOTES[:5])
    return dict(
        card_type="stale_prior_only_v2",
        round_id=int(grounded_card.get("round_id", 0)),
        base_skill_id=str(grounded_card.get("base_skill_id", valid_skill_ids[0])),
        skill_declared_intents=clean_intents,
        domain_prior_notes=notes,
    )


def export_llm_prompt_bundle(
    out_dir: Path,
    tag: str,
    grounded_card: Dict[str, Any],
    stale_card: Dict[str, Any],
    valid_skill_ids: List[str],
) -> Dict[str, Any]:
    """Export matched equal-token/equal-char grounded & stale prompt bundles with strict anti-leakage."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    system_prompt = (
        "You are the upper-level tactical planner for a cooperative multi-agent StarCraft II (SMACv2) "
        "hierarchical skill library. Output ONLY valid JSON following the exact schema: "
        "{default_skill, switch_cooldown, regime_rules: [{when, skill, evidence_pointers, reason}], "
        "phase_rules: [{when, skill, evidence_pointers, reason}], next_exploration_hypothesis}. "
        "Every claim MUST cite an exact RFC-6901 JSON pointer into the provided capability card. "
        "Do NOT invent win rates or hidden enemy information."
    )
    clean_stale = _sanitize_stale_card(stale_card, grounded_card, valid_skill_ids)

    bundles = {
        "grounded": dict(
            bundle_tag=f"{tag}_grounded",
            variant="grounded",
            valid_skill_ids=list(valid_skill_ids),
            system_prompt=system_prompt,
            capability_card=grounded_card,
            reference_glossary=[],
        ),
        "stale": dict(
            bundle_tag=f"{tag}_stale",
            variant="stale",
            valid_skill_ids=list(valid_skill_ids),
            system_prompt=system_prompt,
            capability_card=clean_stale,
            reference_glossary=[],
        ),
    }

    def _encode(obj: Dict[str, Any]) -> str:
        return json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False)

    def _compact_len(obj: Dict[str, Any]) -> int:
        return len(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False))

    # Pad the shorter bundle with structured neutral domain-reference objects (real tokens, NOT spaces!)
    # matching both pretty-printed char length AND compact non-whitespace length within [0.95, 1.05].
    g_len = _compact_len(bundles["grounded"])
    s_len = _compact_len(bundles["stale"])
    shorter = "stale" if s_len <= g_len else "grounded"
    target_compact = max(g_len, s_len)
    note_idx = 0
    while _compact_len(bundles[shorter]) < int(target_compact * 0.985) and note_idx < 400:
        cur_c = _compact_len(bundles[shorter])
        rem = target_compact - cur_c
        base_note = _NEUTRAL_GLOSSARY_NOTES[note_idx % len(_NEUTRAL_GLOSSARY_NOTES)]
        entry = {
            "ref_id": f"R{note_idx + 1:02d}",
            "scope": "smacv2_public_prior",
            "note": base_note,
        }
        entry_len = len(json.dumps(entry, sort_keys=True, separators=(",", ":"))) + 1
        if rem < entry_len and rem > 45:
            words = base_note.split()
            trimmed = []
            for w in words:
                cand = " ".join(trimmed + [w])
                test_e = {"ref_id": f"R{note_idx + 1:02d}", "scope": "smacv2_public_prior", "note": cand + "."}
                if len(json.dumps(test_e, sort_keys=True, separators=(",", ":"))) + 1 <= rem:
                    trimmed.append(w)
                else:
                    break
            if trimmed:
                bundles[shorter]["reference_glossary"].append(
                    {"ref_id": f"R{note_idx + 1:02d}", "scope": "smacv2_public_prior", "note": " ".join(trimmed) + "."}
                )
            break
        if rem < 45:
            break
        bundles[shorter]["reference_glossary"].append(entry)
        note_idx += 1

    # Serialize compact canonical JSON (zero formatting-space skew between nested & flat dicts)
    texts = {k: json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False) for k, v in bundles.items()}

    # Strict anti-leakage verification on the serialized stale bundle
    stale_card_json = json.dumps(bundles["stale"]["capability_card"], sort_keys=True)
    for bad_key in _FORBIDDEN_STALE_KEYS:
        if f'"{bad_key}"' in stale_card_json:
            raise ValueError(f"Empirical leakage detected in stale bundle: {bad_key}")

    char_ratio = len(texts["grounded"]) / max(1, len(texts["stale"]))
    compact_ratio = _compact_len(bundles["grounded"]) / max(1, _compact_len(bundles["stale"]))
    if not (0.95 <= compact_ratio <= 1.05 and 0.95 <= char_ratio <= 1.05):
        raise ValueError(
            f"Whole-bundle parity failed: compact_ratio={compact_ratio:.4f}, char_ratio={char_ratio:.4f}"
        )
    paths: Dict[str, Any] = {}
    for variant, text in texts.items():
        p = out_dir / f"prompt_bundle_{tag}_{variant}.json"
        p.write_text(text, encoding="utf-8")
        paths[variant] = str(p)
    paths["grounded_chars"] = len(texts["grounded"])
    paths["stale_chars"] = len(texts["stale"])
    paths["char_ratio"] = round(char_ratio, 4)
    paths["compact_ratio"] = round(compact_ratio, 4)
    return paths
