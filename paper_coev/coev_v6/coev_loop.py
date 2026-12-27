"""BiCoSkill V6 Full Co-Evolution Orchestrator: 4 Functional Skill Classes + Scoped Adoption + P4 Controls.

Implements strict 3-panel isolation (`dev_explore_120` _|_ `dev_calib_150` _|_ sealed `blind_300` + OOD + 6v6),
real frozen `gemini-4-neon-medium` functional skill contract synthesis & scoped plan reorganization,
equal-budget flat general continuation control (`gen_eq_budget`), pre-scheduled static contracts control
(`static_functional`), and unconstrained global deployment ablation (`unconstrained_functional`).

Zero modifications to frozen `baselines/` or `paper_coev/` files.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from jsonschema import Draft202012Validator

from paper_coev.coev_v41.networks_v41 import load_v41_model, train_v41_ppo
from paper_coev.coev_v5 import llm_driver
from paper_coev.coev_v5.ledger_env import LedgerEnv
from paper_coev.coev_v5.protocol_v5 import Exclusions, FROZEN, sha
from paper_coev.coev_v52.run_v52_coev_main import V52AlignedCombatEnv
from paper_coev.coev_v52b.stats import compare, holm
from paper_coev.coev_v53.study_v53 import build_fresh_panel, plan_none, wilson_ci
from paper_coev.coev_v6.contracts import (
    CELLS,
    SKILL_CLASSES,
    SUPPORT_MODES,
    canonical_contract_cross_role_parallel,
    canonical_contract_opening_pre,
    canonical_contract_phased_handover,
    canonical_contract_role_specialist,
    functional_contract_schema,
    opening_cell_from_label,
    opening_matches_scope,
    validate_contract_semantics,
)
from paper_coev.coev_v6.executor import FunctionalSkillCoordinator, SkillSlot
from paper_coev.coev_v6.trainer import FunctionalSkillTrainEnv, train_functional_skill_ppo
from paper_coev.config import ROOT
from paper_coev.protocol import assert_paired, digest, save_json, validate_panel
from paper_coev.vec_env import SubprocSMACVecEnv

RUNS = ROOT / "paper_coev/runs"
# Strong verified general backbone (~80.7% on V5.3R blind_300, 859,592 steps)
BACKBONE_CKPT = RUNS / "bicoskill_v53_1m_s1530/fixed/combat_r6/model_final.pt"
INIT_D0_JSON = RUNS / "bicoskill_v52_main_s1400/init_P0_D0.json"
DIR = RUNS / "bicoskill_v6_functional_s1600"
MODEL = "gemini-4-neon-medium"
CPU = torch.device("cpu")

N_ROUNDS = 3
ROUND_NATIVE_BUDGET = 150_000  # Balanced ~150K total native env steps per round (~450K across 3 rounds!)
PRIMARY_SKILL_STEPS = 65_536   # Upper active-skill-step cap (stopped cleanly by max_total_native_steps)
XROLE_PRIMARY_NATIVE = 100_000
XROLE_SUPPORT_NATIVE = 50_000
XROLE_PRIMARY_STEPS = 49_152
XROLE_SUPPORT_STEPS = 24_576

PROTOCOL = dict(
    name="BiCoSkill_V6_Functional_MultiAgent_Skills",
    backbone="Frozen V5.3 Fixed-R6 strong general backbone (859,592 steps).",
    skill_classes=list(SKILL_CLASSES),
    rounds=N_ROUNDS,
    skill_steps_per_round=PRIMARY_SKILL_STEPS,
    panels=dict(
        dev_explore="120 fresh disjoint openings strictly for failure diagnosis & downward contract synthesis.",
        dev_calib="150 independent fresh openings strictly for paired handover value H, cross-role synergy J(k,b), and scoped adoption.",
        blind_300="300 fresh sealed openings evaluated ONCE after test_lock.json freezes ALL plans.",
        blind_6v6_150="150 fresh zero-shot 6v6 openings.",
        ood_spawn_150="150 fresh OOD spawn openings.",
        ood_roster_150="150 fresh OOD roster openings.",
    ),
    controls=[
        "backbone_base (0 extra steps)",
        "gen_eq_budget (EXACT same total native env steps including pre_trigger + skill + post_handover spent on flat natural PPO continuation)",
        "static_functional (pre-scheduled 3-skill contracts chosen BEFORE seeing Round 1 outcomes, identical scoped calibration)",
        "unconstrained_functional (same learned V6 adaptive skill library deployed globally without contract-scoped restriction)",
        "bicoskill_v6_full (adaptive LLM functional contracts + continuation-aligned role-masked PPO + independent dev_calib contract-scoped stack)",
    ],
    model=MODEL,
)


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def read(p: Path) -> Any:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load_v41(path: Path, device: torch.device = CPU) -> torch.nn.Module:
    return load_v41_model(path, device)[0].eval()


def check_v6_inputs() -> Dict[str, str]:
    for f, h in FROZEN.items():
        require(sha(f) == h, f"frozen input drifted: {f}")
    paths = [
        BACKBONE_CKPT,
        INIT_D0_JSON,
        Path(__file__),
        Path(__file__).with_name("contracts.py"),
        Path(__file__).with_name("executor.py"),
        Path(__file__).with_name("trainer.py"),
    ]
    for p in paths:
        require(p.exists(), f"missing V6 input: {p}")
    return {str(p): sha(p) for p in paths}


def prepare_v6(run_dir: Path = DIR, execute: bool = True) -> Dict[str, Any]:
    require(not run_dir.exists(), f"refuse to overwrite existing V6 dir: {run_dir}")
    ex = Exclusions.historical()
    panels = {
        "dev_explore_120": build_fresh_panel(ex, "v6_dev_explore_120", 16000000, 120, regime="in_dist", n_units=5),
        "dev_calib_150": build_fresh_panel(ex, "v6_dev_calib_150", 16020000, 150, regime="in_dist", n_units=5),
        "blind_300": build_fresh_panel(ex, "v6_blind_test_300", 16050000, 300, regime="in_dist", n_units=5),
        "blind_6v6_150": build_fresh_panel(ex, "v6_blind_6v6_150", 16060000, 150, regime="in_dist", n_units=6),
        "ood_spawn_150": build_fresh_panel(ex, "v6_ood_spawn_150", 16070000, 150, regime="ood_spawn", n_units=5),
        "ood_roster_150": build_fresh_panel(ex, "v6_ood_roster_150", 16080000, 150, regime="ood_roster", n_units=5),
    }
    in_hashes = check_v6_inputs()
    load_v41(BACKBONE_CKPT, CPU)
    frozen = dict(
        protocol=PROTOCOL,
        backbone_ckpt=str(BACKBONE_CKPT),
        backbone_sha=sha(BACKBONE_CKPT),
        history_excluded_count=len(ex.files),
        history=ex.files,
        inputs=in_hashes,
        panels={k: p["sha256"] for k, p in panels.items()},
    )
    print("V6 preflight OK:", {k: (p["n_episodes"], p["sha256"][:12]) for k, p in panels.items()}, flush=True)
    if execute:
        run_dir.mkdir(parents=True, exist_ok=False)
        save_json(run_dir / "protocol.json", frozen)
        for k, p in panels.items():
            save_json(run_dir / "panels" / f"{k}.json", p)
    return frozen


def verify_v6(run_dir: Path = DIR) -> Dict[str, Any]:
    rec = read(run_dir / "protocol.json")
    require(rec["inputs"] == check_v6_inputs(), "V6 input drift")
    require(digest(rec["protocol"]) == digest(PROTOCOL), "V6 protocol drift")
    for k, h in rec["panels"].items():
        p = validate_panel(read(run_dir / "panels" / f"{k}.json"))
        require(p["sha256"] == h, f"V6 panel drift: {k}")
    return rec


def summarize_failure_diagnostics(eval_data: Dict[str, Any]) -> Dict[str, Any]:
    """Build rich per-cell loss & behavioral diagnostics card from `dev_explore_120`."""
    eps = eval_data["episodes"]
    by_cell: Dict[str, Any] = {}
    for g in (*CELLS, "with_rare", "no_rare", "all"):
        if g == "all":
            sub = eps
        elif g == "with_rare":
            sub = [e for e in eps if e["opening_regime"].get("rare_count", 0) > 0]
        elif g == "no_rare":
            sub = [e for e in eps if e["opening_regime"].get("rare_count", 0) == 0]
        else:
            sub = [e for e in eps if opening_cell_from_label(e["opening_regime"]) == g]
        n = len(sub)
        wins = sum(int(e["won"]) for e in sub)
        losses = [e for e in sub if not e["won"]]
        close_losses = sum(1 for e in losses if float(e.get("ep_return", 0.0)) >= 12.0)
        by_cell[g] = dict(
            n=n,
            wins=wins,
            losses=len(losses),
            win_rate=round(wins / max(1, n), 4),
            close_losses_ret12p=close_losses,
            loss_mean_init_spread=round(statistics.mean(e["opening_regime"]["max_ally_spread"] for e in losses), 2) if losses else 0.0,
            loss_mean_engage_spread=round(statistics.mean(e["bd"]["engage_spread"] for e in losses), 3) if losses else 0.0,
            loss_mean_first_death=round(statistics.mean(e["diag"]["first_death_step"] for e in losses), 1) if losses else 0.0,
            loss_mean_multi_drop=round(statistics.mean(e["diag"]["multi_drop_steps"] for e in losses), 2) if losses else 0.0,
            loss_mean_focus_conc=round(statistics.mean(e["bd"]["focus_conc"] for e in losses), 3) if losses else 0.0,
        )
    skill_usage: Dict[str, int] = defaultdict(int)
    for e in eps:
        for sid in e.get("planner_telemetry", {}).get("skills_triggered", []):
            skill_usage[sid] += 1
    return dict(overall_wins=eval_data["wins"], overall_n=eval_data["n"], by_group=by_cell, active_skill_triggers=dict(skill_usage))


def summarize_calibration_card(
    incumbent_eval: Dict[str, Any],
    candidate_evals: Dict[str, Dict[str, Any]],
    contract: Dict[str, Any],
) -> Tuple[Dict[str, Any], bool]:
    """Compute exact paired handover value H in target_scope vs outside_scope on `dev_calib_150`.

    Returns (card_dict, outside_scope_positive_edge_flag).
    """
    scope = str(contract["target_scope"])
    ref_eps = incumbent_eval["episodes"]
    in_mask = np.array(
        [
            opening_matches_scope(
                dict(
                    cell=opening_cell_from_label(e["opening_regime"]),
                    spawn_layout=e["opening_regime"]["spawn_layout"],
                    melee_count=e["opening_regime"]["melee_count"],
                    has_rare=e["opening_regime"].get("rare_count", 0) > 0,
                ),
                scope,
            )
            for e in ref_eps
        ],
        dtype=bool,
    )
    out_mask = ~in_mask
    inc_out = np.asarray(incumbent_eval["outcomes"], dtype=int)

    candidates_summary: Dict[str, Any] = {}
    can_expand_global = False
    for cname, ev in candidate_evals.items():
        assert_paired(incumbent_eval, ev)
        cand_out = np.asarray(ev["outcomes"], dtype=int)
        all_cmp = compare(cand_out, inc_out)
        in_cmp = compare(cand_out[in_mask], inc_out[in_mask]) if in_mask.any() else dict(n=0, net=0, pp=0.0, saved=0, lost=0, p=1.0)
        out_cmp = compare(cand_out[out_mask], inc_out[out_mask]) if out_mask.any() else dict(n=0, net=0, pp=0.0, saved=0, lost=0, p=1.0)

        # Telemetry metrics (trigger coverage, local verifier rate, supporter cost)
        trig_eps = [e for e in ev["episodes"] if contract["skill_name"] in [h["slot_id"] for h in e.get("planner_telemetry", {}).get("skill_events", [])]]
        local_ok = 0
        sup_steps = 0
        for e in trig_eps:
            for h in e["planner_telemetry"]["skill_events"]:
                if h["slot_id"] == contract["skill_name"]:
                    local_ok += int(h["local_success"])
                    sup_steps += int(h["support_person_steps"])
        if cname == "global_all" and out_cmp["net"] > 0:
            can_expand_global = True
        candidates_summary[cname] = dict(
            wins=int(ev["wins"]),
            n=int(ev["n"]),
            all_vs_incumbent=dict(net=all_cmp["net"], pp=round(all_cmp["pp"], 2), saved=all_cmp["saved"], lost=all_cmp["lost"], p=round(all_cmp["p"], 5)),
            in_target_scope=dict(n=int(in_mask.sum()), net=in_cmp["net"], pp=round(in_cmp["pp"], 2), saved=in_cmp["saved"], lost=in_cmp["lost"], p=round(in_cmp["p"], 5)),
            outside_target_scope=dict(n=int(out_mask.sum()), net=out_cmp["net"], pp=round(out_cmp["pp"], 2), saved=out_cmp["saved"], lost=out_cmp["lost"], p=round(out_cmp["p"], 5)),
            triggered_episodes=len(trig_eps),
            local_verifier_success_rate=round(local_ok / max(1, len(trig_eps)), 4),
            mean_support_person_steps=round(sup_steps / max(1, len(trig_eps)), 2),
        )
    card = dict(
        skill_name=contract["skill_name"],
        skill_class=contract["skill_class"],
        target_scope=scope,
        incumbent_wins=int(incumbent_eval["wins"]),
        incumbent_n=int(incumbent_eval["n"]),
        candidates=candidates_summary,
    )
    return card, can_expand_global


def adoption_schema(skill_class: str, allow_expand_global: bool) -> Dict[str, Any]:
    decs = ["disable", "adopt_scoped"]
    if allow_expand_global:
        decs.append("expand_global")
    sup_enum = list(SUPPORT_MODES) if skill_class == "cross_role_parallel" else ["none"]
    return {
        "type": "object",
        "properties": {
            "decision": {"type": "string", "enum": decs},
            "chosen_support_mode": {"type": "string", "enum": sup_enum},
            "rationale": {"type": "string", "minLength": 8},
        },
        "required": ["decision", "chosen_support_mode", "rationale"],
        "additionalProperties": False,
    }


def ask_v6_llm(name: str, prompt: str, schema: Dict[str, Any], run_dir: Path = DIR) -> Dict[str, Any]:
    folder = run_dir / "calls" / name
    acc = folder / "accepted.json"
    inp_hash = digest([prompt, schema, MODEL])
    if acc.exists():
        rec = read(acc)
        require(rec["input"] == inp_hash, f"prompt/schema drift on resume: {name}")
        Draft202012Validator(schema).validate(rec["answer"])
        return rec["answer"]
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"attempt_{len(list(folder.glob('attempt_*'))):02d}"
    ans = llm_driver.request(prompt, schema, out, provider="agy", model=MODEL, timeout=360)
    Draft202012Validator(schema).validate(ans)
    save_json(acc, dict(input=inp_hash, model=MODEL, answer=ans, attempt=out.name))
    return ans


def llm_propose_functional_contract(
    r: int,
    explore_diag: Dict[str, Any],
    prior_history: List[Dict[str, Any]],
    run_dir: Path = DIR,
) -> Dict[str, Any]:
    used_classes = {h["contract"]["skill_class"] for h in prior_history if h.get("adopted")}
    remaining_classes = [c for c in SKILL_CLASSES if c not in used_classes] or list(SKILL_CLASSES)
    schema = functional_contract_schema(allowed_classes=remaining_classes)
    prompt = (
        "You are the upper-level strategic planner in BiCoSkill V6 (SMACv2 Protoss 5v5). "
        "Your team already has a strong ~80% general combat backbone. Your job is to diagnose the "
        "exact residual failure mechanisms on `dev_explore_120` and specify ONE executable, genuinely "
        "functional multi-agent skill contract from `allowed_classes`:\n"
        "  - `opening_pre`: pre-contact formation/rally (trigger='opening_spread', primary_role='all_allies', support_mode='none'). "
        "Ideal when losses have high `loss_mean_init_spread` and high `loss_mean_engage_spread` (fragmented engagement).\n"
        "  - `role_specialist`: role-masked mid-combat skill (trigger in {'pressured_ranged','ranged_on_contact'}, primary_role in {'pressured_ranged','all_ranged','all_melee'}, support_mode='none'). "
        "Ideal when losses have early `loss_mean_first_death` and high `loss_mean_multi_drop` (splash/focus on ranged units).\n"
        "  - `cross_role_parallel`: asymmetric two-role coupled coordination (trigger='pressured_ranged', primary_role='pressured_ranged', support_mode in {'none','nearest_melee','nearest_ally','all_melee'}). "
        "Role A (pressured Stalker/Colossus) evades while Role B (configurable support) screens pursuers and Role C holds backbone DPS.\n"
        "  - `phased_handover`: mid-battle phase transition (trigger in {'first_contact_window','endgame_low_count'}, primary_role='all_allies', support_mode='none'). "
        "`endgame_low_count` (alive_max=2 or 3) directly targets close late-game losses (`close_losses_ret12p`).\n"
        "IMPORTANT RULES:\n"
        "  1. Every parameter is strictly executed by PPO and the runtime FSM. Keep `focused_workers` in {4,8,12} (replay floor).\n"
        "  2. Match `target_scope` strictly to the failure regime where this functional skill helps—after training, "
        "independent `dev_calib_150` will enforce Contract-Scoped Adoption so non-target regimes are protected.\n"
        "  3. Ensure semantic compatibility between `skill_class`, `trigger.kind`, `roles.primary_role`, and `roles.support_mode`.\n"
        "  4. Use a unique `skill_name` (e.g. `r1_endgame_clutch`). Output JSON only. No tools, files, commands, or web.\n"
        + json.dumps(
            dict(
                round=r,
                total_rounds=N_ROUNDS,
                allowed_classes=remaining_classes,
                explore_diagnostics=explore_diag,
                prior_rounds=[
                    dict(round=h["round"], skill_name=h["contract"]["skill_name"], skill_class=h["contract"]["skill_class"], target_scope=h["contract"]["target_scope"], decision=h["adoption"]["decision"])
                    for h in prior_history
                ],
            ),
            sort_keys=True,
        )
    )
    ans = ask_v6_llm(f"v6_contract_r{r}", prompt, schema, run_dir=run_dir)
    validate_contract_semantics(ans)
    return ans


def llm_decide_scoped_adoption(
    r: int,
    calib_card: Dict[str, Any],
    allow_expand_global: bool,
    run_dir: Path = DIR,
    prefix: str = "adaptive",
) -> Dict[str, Any]:
    schema = adoption_schema(calib_card["skill_class"], allow_expand_global)
    prompt = (
        "You are the upper-level team coordinator in BiCoSkill V6 deciding whether to adopt a newly trained "
        "functional skill into the team's active skill stack, using ONLY the independent `dev_calib_150` paired results. "
        "Strict Contract-Scoped Adoption principle:\n"
        "  - Choose `disable` if the skill does NOT improve (or harms) whole-game team wins inside `target_scope`, "
        "even if `local_verifier_success_rate` is high! Never keep a skill whose net team value is <= 0.\n"
        "  - Choose `adopt_scoped` if the skill improves team wins inside `target_scope` (other regimes remain protected by the incumbent plan).\n"
        "  - Choose `expand_global` (only available when outside-scope net gain > 0) ONLY if it clearly helps BOTH inside and outside `target_scope`.\n"
        "  - For `cross_role_parallel`, pick `chosen_support_mode` with the highest paired team net gain (and lower `mean_support_person_steps` on ties).\n"
        "Output JSON only. No tools, files, commands, or web.\n"
        + json.dumps(dict(round=r, calib_card=calib_card), sort_keys=True)
    )
    return ask_v6_llm(f"v6_adopt_{prefix}_r{r}", prompt, schema, run_dir=run_dir)


def build_slots_from_plan(plan_entries: Sequence[Dict[str, Any]], device: torch.device = CPU) -> List[SkillSlot]:
    slots: List[SkillSlot] = []
    for idx, entry in enumerate(plan_entries):
        if entry["decision"] == "disable":
            continue
        scopes = ["all"] if entry["decision"] == "expand_global" else [entry["contract"]["target_scope"]]
        pm = load_v41(Path(entry["primary_ckpt"]), device)
        sm = load_v41(Path(entry["support_ckpt"]), device) if entry.get("support_ckpt") else None
        slots.append(
            SkillSlot(
                slot_id=entry["contract"]["skill_name"],
                contract=entry["contract"],
                primary_model=pm,
                enabled_scopes=scopes,
                support_model=sm,
                override_support_mode=entry.get("chosen_support_mode"),
                priority=idx,
            )
        )
    return slots


def evaluate_plan_5v5(
    vec: LedgerEnv,
    panel: Dict[str, Any],
    backbone_path: Path,
    plan_entries: Sequence[Dict[str, Any]],
    column: str,
) -> Dict[str, Any]:
    bb = load_v41(backbone_path, CPU)
    slots = build_slots_from_plan(plan_entries, CPU)
    runner = FunctionalSkillCoordinator(bb, slots, vec.n_envs, CPU, race="protoss")
    data = vec.evaluate_panel(panel, runner, column=column)
    assert_paired(data, data)
    require(data["panel_sha256"] == panel["sha256"] and len(data["episodes"]) == panel["n_episodes"], "panel mismatch")
    data["backbone_sha256"] = sha(backbone_path)
    return data


def train_one_functional_skill(
    arm: str,
    r: int,
    contract: Dict[str, Any],
    backbone_path: Path,
    device: torch.device,
    workers: int,
    run_dir: Path,
) -> Dict[str, Any]:
    """Train one functional skill (plus optional separate Role B support policy for cross_role_parallel)."""
    validate_contract_semantics(contract)
    out_dir = run_dir / arm / f"round{r}_{contract['skill_name']}"
    rec_p = out_dir / "receipt.json"
    if rec_p.exists():
        return read(rec_p)

    bb_gpu = load_v41(backbone_path, device)
    seed_base = 16000000 + r * 1000 + (0 if arm == "adaptive" else 500)
    is_xrole_sep = (
        contract["skill_class"] == "cross_role_parallel"
        and bool(contract["roles"]["train_support_separately"])
        and contract["roles"]["support_mode"] != "none"
    )
    p_steps = XROLE_PRIMARY_STEPS if is_xrole_sep else PRIMARY_SKILL_STEPS
    p_native = XROLE_PRIMARY_NATIVE if is_xrole_sep else ROUND_NATIVE_BUDGET

    # Train Primary Role policy
    vec_p = LedgerEnv(workers, run_dir / f"native_train_{arm}_r{r}_primary", seed_base + 11)
    try:
        env_p = FunctionalSkillTrainEnv(vec_p, bb_gpu, contract, train_role="primary", device=device, seed=seed_base + 17)
        sum_p = train_functional_skill_ppo(
            env_p,
            backbone_path,
            out_dir / "primary",
            f"{arm}_r{r}_{contract['skill_name']}_P",
            total_skill_steps=p_steps,
            max_total_native_steps=p_native,
            seed=seed_base + 31,
            device=device,
        )
        ledger_p = vec_p.counts()
    finally:
        vec_p.close()

    support_ckpt = None
    ledger_s: Dict[str, int] = {}
    sum_s = None
    if is_xrole_sep:
        prim_gpu = load_v41(Path(sum_p["ckpt"]), device)
        vec_s = LedgerEnv(workers, run_dir / f"native_train_{arm}_r{r}_support", seed_base + 51)
        try:
            env_s = FunctionalSkillTrainEnv(
                vec_s, bb_gpu, contract, train_role="support", partner_model=prim_gpu, device=device, seed=seed_base + 57
            )
            sum_s = train_functional_skill_ppo(
                env_s,
                backbone_path,
                out_dir / "support",
                f"{arm}_r{r}_{contract['skill_name']}_S",
                total_skill_steps=XROLE_SUPPORT_STEPS,
                max_total_native_steps=XROLE_SUPPORT_NATIVE,
                seed=seed_base + 71,
                device=device,
            )
            support_ckpt = sum_s["ckpt"]
            ledger_s = vec_s.counts()
        finally:
            vec_s.close()

    total_native = sum(ledger_p.values()) + sum(ledger_s.values())
    rec = dict(
        arm=arm,
        round=r,
        contract=contract,
        backbone_sha=sha(backbone_path),
        primary_ckpt=sum_p["ckpt"],
        primary_sha=sum_p["final_sha"],
        support_ckpt=support_ckpt,
        support_sha=sha(Path(support_ckpt)) if support_ckpt else None,
        ledger_primary=ledger_p,
        ledger_support=ledger_s,
        total_native_steps=int(total_native),
        audit_primary=sum_p["audit"],
        audit_support=sum_s["audit"] if sum_s else None,
    )
    save_json(rec_p, rec)
    return rec


def run_functional_arm(
    arm: str,
    device: torch.device,
    workers: int = 16,
    run_dir: Path = DIR,
) -> Dict[str, Any]:
    """Run 3 rounds of functional skill co-evolution (adaptive LLM or pre-scheduled static)."""
    verify_v6(run_dir)
    p_exp = read(run_dir / "panels/dev_explore_120.json")
    p_cal = read(run_dir / "panels/dev_calib_150.json")
    state_p = run_dir / f"state_{arm}.json"
    if state_p.exists() and len(read(state_p).get("rounds", [])) == N_ROUNDS:
        return read(state_p)

    # Pre-scheduled static contracts (fixed BEFORE seeing Round 1 outcomes!)
    static_schedule = [
        canonical_contract_phased_handover(target_scope="all", phase_kind="endgame_low_count"),
        canonical_contract_opening_pre(target_scope="spread_balanced"),
        canonical_contract_cross_role_parallel(target_scope="balanced", support_mode="nearest_melee"),
    ]
    for i, sc in enumerate(static_schedule, 1):
        sc["skill_name"] = f"static_r{i}_{sc['skill_class']}"

    # Evaluate frozen backbone once on dev_explore_120 & dev_calib_150 (shared across arms)
    exp_base_p = run_dir / "dev/explore_backbone_base.json"
    cal_base_p = run_dir / "dev/calib_backbone_base.json"
    if not (exp_base_p.exists() and cal_base_p.exists()):
        vec = LedgerEnv(workers, run_dir / "native_dev_backbone_base", 16010000)
        try:
            if not exp_base_p.exists():
                d = evaluate_plan_5v5(vec, p_exp, BACKBONE_CKPT, [], "dev_eval")
                save_json(exp_base_p, d)
                print(f"[V6 dev_explore_120] backbone_base: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
            if not cal_base_p.exists():
                d = evaluate_plan_5v5(vec, p_cal, BACKBONE_CKPT, [], "dev_eval")
                save_json(cal_base_p, d)
                print(f"[V6 dev_calib_150] backbone_base: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
            save_json(run_dir / "native_dev_backbone_base/steps.json", vec.counts())
        finally:
            vec.close()

    cur_plan: List[Dict[str, Any]] = []
    cur_exp_eval = read(exp_base_p)
    cur_cal_eval = read(cal_base_p)
    rounds_hist: List[Dict[str, Any]] = []

    for r in range(1, N_ROUNDS + 1):
        if arm == "adaptive":
            exp_diag = summarize_failure_diagnostics(cur_exp_eval)
            contract = llm_propose_functional_contract(r, exp_diag, rounds_hist, run_dir=run_dir)
        else:
            contract = static_schedule[r - 1]
        save_json(run_dir / f"decisions/{arm}_contract_r{r}.json", contract)

        # Train functional skill
        train_rec = train_one_functional_skill(arm, r, contract, BACKBONE_CKPT, device, workers, run_dir)
        print(
            f"[V6 {arm} R{r}] trained {contract['skill_name']} ({contract['skill_class']}, scope={contract['target_scope']}) "
            f"total_native_steps={train_rec['total_native_steps']:,}",
            flush=True,
        )

        # Independent Calibration on dev_calib_150
        cal_dir = run_dir / "dev" / f"{arm}_r{r}_calib"
        cal_dir.mkdir(parents=True, exist_ok=True)
        cand_specs: List[Tuple[str, Dict[str, Any]]] = []
        if contract["skill_class"] == "cross_role_parallel":
            for sm in SUPPORT_MODES:
                cand_specs.append(
                    (
                        f"scoped_support_{sm}",
                        dict(
                            contract=contract,
                            primary_ckpt=train_rec["primary_ckpt"],
                            support_ckpt=train_rec["support_ckpt"],
                            decision="adopt_scoped",
                            chosen_support_mode=sm,
                        ),
                    )
                )
        else:
            cand_specs.append(
                (
                    "scoped_target",
                    dict(
                        contract=contract,
                        primary_ckpt=train_rec["primary_ckpt"],
                        support_ckpt=train_rec["support_ckpt"],
                        decision="adopt_scoped",
                        chosen_support_mode="none",
                    ),
                )
            )
        if contract["target_scope"] != "all":
            cand_specs.append(
                (
                    "global_all",
                    dict(
                        contract=contract,
                        primary_ckpt=train_rec["primary_ckpt"],
                        support_ckpt=train_rec["support_ckpt"],
                        decision="expand_global",
                        chosen_support_mode=contract["roles"]["support_mode"],
                    ),
                )
            )

        cand_evals: Dict[str, Dict[str, Any]] = {}
        missing = [(cname, ent) for cname, ent in cand_specs if not (cal_dir / f"{cname}.json").exists()]
        if missing:
            vec_c = LedgerEnv(workers, run_dir / f"native_calib_{arm}_r{r}", 16020000 + r * 100 + (0 if arm == "adaptive" else 50))
            try:
                for cname, ent in missing:
                    d = evaluate_plan_5v5(vec_c, p_cal, BACKBONE_CKPT, [*cur_plan, ent], "dev_eval")
                    save_json(cal_dir / f"{cname}.json", d)
                    print(f"[V6 calib {arm} R{r}] {cname}: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
                save_json(run_dir / f"native_calib_{arm}_r{r}/steps.json", vec_c.counts())
            finally:
                vec_c.close()
        for cname, _ in cand_specs:
            cand_evals[cname] = read(cal_dir / f"{cname}.json")

        calib_card, allow_expand = summarize_calibration_card(cur_cal_eval, cand_evals, contract)
        save_json(run_dir / f"decisions/{arm}_calib_card_r{r}.json", calib_card)
        adoption = llm_decide_scoped_adoption(r, calib_card, allow_expand, run_dir=run_dir, prefix=arm)
        save_json(run_dir / f"decisions/{arm}_adopt_r{r}.json", adoption)
        print(
            f"[V6 ADOPT {arm} R{r}] {contract['skill_name']} -> decision={adoption['decision']} "
            f"support={adoption['chosen_support_mode']}",
            flush=True,
        )

        adopted_entry = dict(
            contract=contract,
            primary_ckpt=train_rec["primary_ckpt"],
            support_ckpt=train_rec["support_ckpt"],
            decision=adoption["decision"],
            chosen_support_mode=adoption["chosen_support_mode"],
        )
        adopted_flag = adoption["decision"] != "disable"
        if adopted_flag:
            cur_plan.append(adopted_entry)
            # Update cur_cal_eval cleanly from cached calibration result
            if adoption["decision"] == "expand_global" and "global_all" in cand_evals:
                cur_cal_eval = cand_evals["global_all"]
            elif contract["skill_class"] == "cross_role_parallel":
                cur_cal_eval = cand_evals[f"scoped_support_{adoption['chosen_support_mode']}"]
            else:
                cur_cal_eval = cand_evals["scoped_target"]

            # Re-evaluate updated team plan on dev_explore_120 to expose NEXT round's residual gaps!
            if r < N_ROUNDS and arm == "adaptive":
                exp_r_p = run_dir / f"dev/explore_{arm}_after_r{r}.json"
                if not exp_r_p.exists():
                    vec_e = LedgerEnv(workers, run_dir / f"native_exp_{arm}_r{r}", 16030000 + r * 100)
                    try:
                        cur_exp_eval = evaluate_plan_5v5(vec_e, p_exp, BACKBONE_CKPT, cur_plan, "dev_eval")
                        save_json(exp_r_p, cur_exp_eval)
                        save_json(run_dir / f"native_exp_{arm}_r{r}/steps.json", vec_e.counts())
                    finally:
                        vec_e.close()
                else:
                    cur_exp_eval = read(exp_r_p)

        rounds_hist.append(
            dict(
                round=r,
                contract=contract,
                train_rec=train_rec,
                adoption=adoption,
                adopted=adopted_flag,
                calib_wins=int(cur_cal_eval["wins"]),
            )
        )

    out_state = dict(
        arm=arm,
        rounds=rounds_hist,
        final_plan=cur_plan,
        total_native_train_steps=sum(h["train_rec"]["total_native_steps"] for h in rounds_hist),
    )
    save_json(state_p, out_state)
    return out_state


def run_equal_budget_general_control(
    total_native_steps: int,
    device: torch.device,
    workers: int = 16,
    run_dir: Path = DIR,
) -> Path:
    """Train flat general natural-curriculum PPO from exact same BACKBONE_CKPT for exact matched native steps."""
    out_dir = run_dir / "gen_eq_budget"
    rec_p = out_dir / "receipt.json"
    if rec_p.exists():
        return out_dir / "model_final.pt"
    # Round up to multiple of 2048 (rollout_len=128 * 16 envs) so general control gets >= exact V6 total steps
    steps_aligned = ((int(total_native_steps) + 2047) // 2048) * 2048
    print(f"[V6 GEN_EQ_BUDGET] Training flat general continuation for {steps_aligned:,} native steps (matched >= {total_native_steps:,})", flush=True)
    d0 = read(INIT_D0_JSON)["contract"]
    vec = LedgerEnv(workers, run_dir / "native_train_gen_eq_budget", 16040000)
    try:
        env = V52AlignedCombatEnv(vec, plan_none(), d0, None, device)
        train_v41_ppo(
            env,
            out_dir,
            "v6_gen_eq_budget",
            total_env_steps=steps_aligned,
            regime="in_dist",
            seed=16040031,
            device=device,
            init_ckpt=BACKBONE_CKPT,
            ref_ckpt=BACKBONE_CKPT,
            override_logit_scale=1.0,
            kl_coef_start=0.015,
            kl_end_frac=0.25,
            entropy_coef_start=0.0012,
            entropy_coef_end=0.0003,
            actor_lr=8.0e-5,
            actor_lr_end=2.0e-5,
            critic_lr=2.0e-4,
            critic_lr_end=6.0e-5,
            clip_eps=0.11,
            target_kl=0.018,
            rollout_len=128,
            chunk_len=16,
            ppo_epochs=5,
            num_mini_batch=2,
            warmup_critic_updates=3,
            log_interval_updates=16,
        )
        ledger = vec.counts()
        save_json(rec_p, dict(ledger=ledger, total_steps=sum(ledger.values()), final_sha=sha(out_dir / "model_final.pt")))
    finally:
        vec.close()
    return out_dir / "model_final.pt"


def freeze_and_blind_eval(workers: int = 16, run_dir: Path = DIR) -> Dict[str, Any]:
    """Freeze all plans into `test_lock.json`, run sealed blind_300 + 6v6 + OOD once, and write V6_REPORT.md."""
    verify_v6(run_dir)
    st_ad = read(run_dir / "state_adaptive.json")
    st_st = read(run_dir / "state_static.json")
    gen_ckpt = run_dir / "gen_eq_budget/model_final.pt"
    require(gen_ckpt.exists(), "missing gen_eq_budget checkpoint")

    # Build unconstrained ablation (same adaptive skills, forced global scope 'expand_global')
    unconstrained_plan = [dict(ent, decision="expand_global") for ent in st_ad["final_plan"]]

    lock_p = run_dir / "test_lock.json"
    lock_obj = dict(
        backbone_ckpt=str(BACKBONE_CKPT),
        backbone_sha=sha(BACKBONE_CKPT),
        gen_eq_ckpt=str(gen_ckpt),
        gen_eq_sha=sha(gen_ckpt),
        plans=dict(
            backbone_base=dict(backbone=str(BACKBONE_CKPT), entries=[]),
            gen_eq_budget=dict(backbone=str(gen_ckpt), entries=[]),
            static_functional=dict(backbone=str(BACKBONE_CKPT), entries=st_st["final_plan"]),
            unconstrained_functional=dict(backbone=str(BACKBONE_CKPT), entries=unconstrained_plan),
            bicoskill_v6_full=dict(backbone=str(BACKBONE_CKPT), entries=st_ad["final_plan"]),
        ),
        panels=read(run_dir / "protocol.json")["panels"],
    )
    if not lock_p.exists():
        save_json(lock_p, lock_obj)
    lock = read(lock_p)
    lock_sha = sha(lock_p)

    blind_dir = run_dir / "blind"
    blind_dir.mkdir(exist_ok=True)
    idx = len(list(run_dir.glob("native_blind_5v5_*")))
    vec = LedgerEnv(workers, run_dir / f"native_blind_5v5_{idx:02d}", 16090000 + idx * 100)
    try:
        for pkey in ("blind_300", "ood_spawn_150", "ood_roster_150"):
            panel = validate_panel(read(run_dir / "panels" / f"{pkey}.json"))
            pout = blind_dir / pkey
            pout.mkdir(exist_ok=True)
            for name, spec in lock["plans"].items():
                fp = pout / f"{name}.json"
                if fp.exists():
                    continue
                d = evaluate_plan_5v5(vec, panel, Path(spec["backbone"]), spec["entries"], "test_eval")
                d["lock_sha256"] = lock_sha
                save_json(fp, d)
                print(f"[V6 {pkey}] {name}: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
        save_json(run_dir / f"native_blind_5v5_{idx:02d}/steps.json", vec.counts())
    finally:
        vec.close()

    # Zero-shot 6v6
    p6 = validate_panel(read(run_dir / "panels/blind_6v6_150.json"))
    p6out = blind_dir / "blind_6v6_150"
    p6out.mkdir(exist_ok=True)
    w6 = min(12, workers)
    vec6 = SubprocSMACVecEnv(n_envs=w6, race="protoss", regime="in_dist", n_units=6, base_seed=16095000)
    try:
        for name, spec in lock["plans"].items():
            fp = p6out / f"{name}.json"
            if fp.exists():
                continue
            bb = load_v41(Path(spec["backbone"]), CPU)
            slots = build_slots_from_plan(spec["entries"], CPU)
            runner = FunctionalSkillCoordinator(bb, slots, w6, CPU, race="protoss")
            d = vec6.evaluate_panel(p6, runner, deterministic=True, strict_restart=True)
            assert_paired(d, d)
            d["lock_sha256"] = lock_sha
            save_json(fp, d)
            print(f"[V6 blind_6v6_150] {name}: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
    finally:
        vec6.close()

    return render_v6_report(run_dir)


def render_v6_report(run_dir: Path = DIR) -> Dict[str, Any]:
    lock = read(run_dir / "test_lock.json")
    st_ad = read(run_dir / "state_adaptive.json")
    st_st = read(run_dir / "state_static.json")
    gen_rec = read(run_dir / "gen_eq_budget/receipt.json")
    blind_dir = run_dir / "blind"

    names = ["backbone_base", "gen_eq_budget", "static_functional", "unconstrained_functional", "bicoskill_v6_full"]
    d300 = {k: read(blind_dir / "blind_300" / f"{k}.json") for k in names}
    for k in names:
        assert_paired(d300["backbone_base"], d300[k])

    pairs = [
        ("bicoskill_v6_full", "backbone_base"),
        ("bicoskill_v6_full", "gen_eq_budget"),
        ("bicoskill_v6_full", "static_functional"),
        ("bicoskill_v6_full", "unconstrained_functional"),
    ]
    tests = {f"{a}_vs_{b}": compare(d300[a]["outcomes"], d300[b]["outcomes"]) for a, b in pairs}
    h4 = holm({k: v["p"] for k, v in tests.items()})
    for k, q in h4.items():
        tests[k]["holm_4"] = q

    L = ["# BiCoSkill V6：四类异构功能技能上下层协同演化主实验报告\n"]
    L.append(f"- **运行目录**：`{run_dir}`；**模型**：`{MODEL}`；**起点主干**：`V5.3 Fixed-R6 (859,592 steps)`")
    L.append(f"- **严格等预算总原生步（含前缀+技能+交接续跑）**：`adaptive={st_ad['total_native_train_steps']:,}`，`static={st_st['total_native_train_steps']:,}`，`gen_eq_budget={gen_rec['total_steps']:,}`\n")
    L.append("## 1. 封存盲测主表（`v6_blind_test_300` + OOD + 零样本 `6v6`）")
    L.append("| 方法 | 启用技能数 | `blind_300` | `ood_spawn_150` | `ood_roster_150` | `blind_6v6_150` |")
    L.append("|---|---:|---|---|---|---|")
    for k in names:
        e3 = d300[k]
        lo, hi = wilson_ci(e3["wins"], e3["n"])
        n_sk = len(lock["plans"][k]["entries"])
        cells_str = []
        for pkey in ("ood_spawn_150", "ood_roster_150", "blind_6v6_150"):
            fp = blind_dir / pkey / f"{k}.json"
            if fp.exists():
                dd = read(fp)
                cells_str.append(f"{dd['wins']}/{dd['n']} (**{dd['win_rate']*100:.1f}%**)")
            else:
                cells_str.append("—")
        L.append(f"| `{k}` | {n_sk} | **{e3['wins']}/{e3['n']} ({e3['win_rate']*100:.1f}%)** [{lo*100:.1f}–{hi*100:.1f}%] | {cells_str[0]} | {cells_str[1]} | {cells_str[2]} |")
    L.append("\n## 2. 严格配对检验（`blind_300`，Holm-4 校正）")
    L.append("| 对比 | 净胜（救回/丢掉） | 差值 (pp) | 95% CI (pp) | 双侧 $p$ | Holm-4 $p$ |")
    L.append("|---|---:|---:|---|---:|---:|")
    for k, t in tests.items():
        L.append(f"| `{k}` | `{t['net']:+d}` (`+{t['saved']}/−{t['lost']}`) | **{t['pp']:+.2f}** | [{t['paired_ci95_pp'][0]:+.2f}, {t['paired_ci95_pp'][1]:+.2f}] | {t['p']:.5g} | {t['holm_4']:.5g} |")
    L.append("\n## 3. 自适应功能技能演化记录（`adaptive` R1→R3）")
    L.append("| Round | Skill Name | Class | Target Scope | Support Mode | Total Native Steps | Decision | `dev_calib_150` |")
    L.append("|---:|---|---|---|---|---:|---|---:|")
    for h in st_ad["rounds"]:
        c = h["contract"]
        L.append(
            f"| R{h['round']} | `{c['skill_name']}` | `{c['skill_class']}` | `{c['target_scope']}` | "
            f"`{h['adoption']['chosen_support_mode']}` | {h['train_rec']['total_native_steps']:,} | "
            f"**{h['adoption']['decision']}** | {h['calib_wins']}/150 ({h['calib_wins']/1.5:.1f}%) |"
        )
    (run_dir / "V6_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    summary = dict(tests=tests, blind_300={k: dict(wins=d300[k]["wins"], n=d300[k]["n"]) for k in names})
    save_json(run_dir / "v6_results.json", summary)
    print(f"[V6 REPORT] Written to {run_dir / 'V6_REPORT.md'}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["preflight", "prepare", "adaptive", "static", "gen_eq", "blind", "report", "all"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    torch.set_num_threads(1)
    dev = torch.device(args.device if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")

    if args.stage == "preflight":
        prepare_v6(DIR, execute=False)
    elif args.stage == "prepare":
        if not DIR.exists():
            prepare_v6(DIR, execute=True)
        else:
            verify_v6(DIR)
    elif args.stage == "adaptive":
        run_functional_arm("adaptive", dev, args.workers, DIR)
    elif args.stage == "static":
        run_functional_arm("static", dev, args.workers, DIR)
    elif args.stage == "gen_eq":
        st_ad = read(DIR / "state_adaptive.json")
        run_equal_budget_general_control(st_ad["total_native_train_steps"], dev, args.workers, DIR)
    elif args.stage == "blind":
        freeze_and_blind_eval(args.workers, DIR)
    elif args.stage == "report":
        render_v6_report(DIR)
    elif args.stage == "all":
        if not DIR.exists():
            prepare_v6(DIR, execute=True)
        else:
            verify_v6(DIR)
        st_ad = run_functional_arm("adaptive", dev, args.workers, DIR)
        st_st = run_functional_arm("static", dev, args.workers, DIR)
        run_equal_budget_general_control(
            max(st_ad["total_native_train_steps"], st_st["total_native_train_steps"]),
            dev,
            args.workers,
            DIR,
        )
        freeze_and_blind_eval(args.workers, DIR)


if __name__ == "__main__":
    main()
