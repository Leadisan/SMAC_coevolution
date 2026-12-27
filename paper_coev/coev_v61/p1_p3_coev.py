"""BiCoSkill V6.1 Stages P1 -> P2 -> P3: Single-Skill Net Value + Closed-Loop Branching Co-Evolution.

Directly implements GPT's `20261216_v6_audit` §5 roadmap (Stages ②, ③, ④, ⑤):
  - P1 (Single-Skill Net Value on `cross_role_parallel`):
      * Trains Role A (`pressured_ranged`) + Role B (`nearest_melee` support) using V6.1 fixes
        (warm GRU + last_act inheritance, alive-only role masks, fixed-denominator team HP drop).
      * Trains matched-native-step flat general continuation `gen_eq_budget_p1`.
      * Calibrates full Cross-Role Synergy Matrix J(k1, b) across b in {none, nearest_melee,
        nearest_ally, all_melee} + `base_none` + `gen_eq_budget_p1` on independent `dev_calib_150`.
      * Real `gemini-4-neon-medium` chooses honest scoped adoption & support mode P1 (compared
        against a matched-information deterministic selector).
  - P2 (Rich Upward-to-Downward Closed-Loop Feedback):
      * Always feeds BOTH deployed plan failure diagnostics AND complete prior candidate empirical
        outcomes (saved, lost, exit reasons, support cost, residual unsolved failures)—even if a
        candidate was rejected!
  - P3 (Branching Causal Proof of Bidirectional Co-Evolution, §5 Stage ⑤):
      * Sharing exact parent library K1 from P1, forks into two equal-budget branches:
          - `branch_old_tactic`: keeps old tactic P0 (no reorganization), proposes D2_old from P0
            feedback, trains k2_old, then receives equal final scoped calibration.
          - `branch_coev_tactic`: applies reorganized tactic P1 + full candidate memory, proposes
            D2_new from NEW residual feedback under P1, trains k2_new, then receives final scoped
            calibration.
      * Compares BOTH branches against `backbone_base` and exact matched-total-native-step
        `gen_eq_budget_p3` on a brand-new sealed `test_300` + `ood_roster_150` + `blind_6v6_150`!
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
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
from paper_coev.coev_v61.contracts_v61 import (
    CELLS,
    SKILL_CLASSES,
    SUPPORT_MODES,
    canonical_contract_cross_role_parallel,
    functional_contract_schema,
    opening_cell_from_label,
    opening_matches_scope,
    validate_contract_semantics,
)
from paper_coev.coev_v61.executor_v61 import FunctionalSkillCoordinatorV61, SkillSlotV61
from paper_coev.coev_v61.trainer_v61 import FunctionalSkillTrainEnvV61, train_functional_skill_ppo_v61
from paper_coev.config import ROOT
from paper_coev.protocol import assert_paired, digest, save_json, validate_panel
from paper_coev.vec_env import SubprocSMACVecEnv

RUNS = ROOT / "paper_coev/runs"
BACKBONE_CKPT = RUNS / "bicoskill_v53_1m_s1530/fixed/combat_r6/model_final.pt"
INIT_D0_JSON = RUNS / "bicoskill_v52_main_s1400/init_P0_D0.json"
DIR = RUNS / "bicoskill_v61_p1p3_s1620"
MODEL = "gemini-4-neon-medium"
CPU = torch.device("cpu")

# Clean, equalized round native budgets (total native steps matched across ALL skill classes!)
P1_TOTAL_NATIVE = 210_000
P3_TOTAL_NATIVE = 180_000


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def read(p: Path) -> Any:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load_v41(path: Path, device: torch.device = CPU) -> torch.nn.Module:
    return load_v41_model(path, device)[0].eval()


def ask_llm(name: str, prompt: str, schema: Dict[str, Any], run_dir: Path = DIR) -> Dict[str, Any]:
    folder = run_dir / "calls" / name
    acc = folder / "accepted.json"
    h = digest([prompt, schema, MODEL])
    if acc.exists():
        rec = read(acc)
        require(rec["input"] == h, f"changed prompt on resume: {name}")
        Draft202012Validator(schema).validate(rec["answer"])
        return rec["answer"]
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"attempt_{len(list(folder.glob('attempt_*'))):02d}"
    ans = llm_driver.request(prompt, schema, out, provider="agy", model=MODEL, timeout=360)
    Draft202012Validator(schema).validate(ans)
    save_json(acc, dict(input=h, model=MODEL, answer=ans, attempt=out.name))
    return ans


def prepare(run_dir: Path = DIR, execute: bool = True) -> Dict[str, Any]:
    for f, h in FROZEN.items():
        require(sha(f) == h, f"frozen file drifted: {f}")
    require(not run_dir.exists(), f"refuse to overwrite: {run_dir}")
    ex = Exclusions.historical()
    panels = {
        "dev_explore_120": build_fresh_panel(ex, "v61_dev_explore_120", 16200000, 120, regime="in_dist", n_units=5),
        "dev_calib_150": build_fresh_panel(ex, "v61_dev_calib_150", 16220000, 150, regime="in_dist", n_units=5),
        "blind_300": build_fresh_panel(ex, "v61_blind_test_300", 16250000, 300, regime="in_dist", n_units=5),
        "blind_6v6_150": build_fresh_panel(ex, "v61_blind_6v6_150", 16260000, 150, regime="in_dist", n_units=6),
        "ood_roster_150": build_fresh_panel(ex, "v61_ood_roster_150", 16280000, 150, regime="ood_roster", n_units=5),
    }
    load_v41(BACKBONE_CKPT, CPU)
    proto = dict(
        name="BiCoSkill_V6.1_P1_P2_P3_Causal_CoEvolution",
        backbone=str(BACKBONE_CKPT),
        backbone_sha=sha(BACKBONE_CKPT),
        model=MODEL,
        history_excluded_count=len(ex.files),
        panels={k: p["sha256"] for k, p in panels.items()},
    )
    print("V6.1 P1-P3 preflight OK:", {k: (p["n_episodes"], p["sha256"][:12]) for k, p in panels.items()}, flush=True)
    if execute:
        run_dir.mkdir(parents=True, exist_ok=False)
        save_json(run_dir / "protocol.json", proto)
        for k, p in panels.items():
            save_json(run_dir / "panels" / f"{k}.json", p)
    return proto


def build_slots(entries: Sequence[Dict[str, Any]], device: torch.device = CPU) -> List[SkillSlotV61]:
    slots: List[SkillSlotV61] = []
    for idx, ent in enumerate(entries):
        if ent["decision"] == "disable":
            continue
        scopes = ["all"] if ent["decision"] == "expand_global" else [ent["contract"]["target_scope"]]
        pm = load_v41(Path(ent["primary_ckpt"]), device)
        sm = load_v41(Path(ent["support_ckpt"]), device) if ent.get("support_ckpt") else None
        slots.append(
            SkillSlotV61(
                slot_id=ent["contract"]["skill_name"],
                contract=ent["contract"],
                primary_model=pm,
                enabled_scopes=scopes,
                support_model=sm,
                override_support_mode=ent.get("chosen_support_mode"),
                priority=idx,
            )
        )
    return slots


def eval_plan(
    vec: LedgerEnv,
    panel: Dict[str, Any],
    backbone_path: Path,
    entries: Sequence[Dict[str, Any]],
    column: str,
) -> Dict[str, Any]:
    bb = load_v41(backbone_path, CPU)
    slots = build_slots(entries, CPU)
    runner = FunctionalSkillCoordinatorV61(bb, slots, vec.n_envs, CPU, race="protoss", history_mode="inherit")
    d = vec.evaluate_panel(panel, runner, column=column)
    assert_paired(d, d)
    require(d["panel_sha256"] == panel["sha256"] and len(d["episodes"]) == panel["n_episodes"], "panel mismatch")
    return d


def summarize_explore_diagnostics(eval_data: Dict[str, Any]) -> Dict[str, Any]:
    eps = eval_data["episodes"]
    by_group: Dict[str, Any] = {}
    for g in (*CELLS, "with_rare", "no_rare", "all"):
        if g == "all":
            sub = eps
        elif g == "with_rare":
            sub = [e for e in eps if e["opening_regime"].get("rare_count", 0) > 0]
        elif g == "no_rare":
            sub = [e for e in eps if e["opening_regime"].get("rare_count", 0) == 0]
        else:
            sub = [e for e in eps if opening_cell_from_label(e["opening_regime"]) == g]
        losses = [e for e in sub if not e["won"]]
        by_group[g] = dict(
            n=len(sub),
            wins=len(sub) - len(losses),
            losses=len(losses),
            win_rate=round((len(sub) - len(losses)) / max(1, len(sub)), 4),
            close_losses_ret12p=sum(1 for e in losses if float(e.get("ep_return", 0.0)) >= 12.0),
            loss_mean_init_spread=round(statistics.mean(e["opening_regime"]["max_ally_spread"] for e in losses), 2) if losses else 0.0,
            loss_mean_engage_spread=round(statistics.mean(e["bd"]["engage_spread"] for e in losses), 3) if losses else 0.0,
            loss_mean_first_death=round(statistics.mean(e["diag"]["first_death_step"] for e in losses), 1) if losses else 0.0,
            loss_mean_multi_drop=round(statistics.mean(e["diag"]["multi_drop_steps"] for e in losses), 2) if losses else 0.0,
            loss_mean_focus_conc=round(statistics.mean(e["bd"]["focus_conc"] for e in losses), 3) if losses else 0.0,
        )
    return dict(overall_wins=eval_data["wins"], overall_n=eval_data["n"], by_group=by_group)


def summarize_calib_card(
    incumbent: Dict[str, Any],
    candidates: Dict[str, Dict[str, Any]],
    contract: Dict[str, Any],
    gen_ref: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], bool]:
    scope = str(contract["target_scope"])
    ref_eps = incumbent["episodes"]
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
    inc_y = np.asarray(incumbent["outcomes"], dtype=int)
    cands_out: Dict[str, Any] = {}
    allow_expand = False

    for cname, ev in candidates.items():
        assert_paired(incumbent, ev)
        cy = np.asarray(ev["outcomes"], dtype=int)
        all_c = compare(cy, inc_y)
        in_c = compare(cy[in_mask], inc_y[in_mask]) if in_mask.any() else dict(n=0, net=0, pp=0.0, saved=0, lost=0, p=1.0)
        out_c = compare(cy[out_mask], inc_y[out_mask]) if out_mask.any() else dict(n=0, net=0, pp=0.0, saved=0, lost=0, p=1.0)

        exits: Counter = Counter()
        local_ok = 0
        sup_steps = 0
        allies_lost = 0
        trig_n = 0
        for e in ev["episodes"]:
            for h in e.get("planner_telemetry", {}).get("skill_events", []):
                if h["slot_id"] == contract["skill_name"]:
                    trig_n += 1
                    exits[h["exit_reason"]] += 1
                    local_ok += int(h["local_success"])
                    sup_steps += int(h["support_person_steps"])
                    allies_lost += int(h.get("allies_lost_in_window", 0))
        if cname == "global_all" and out_c["net"] > 0:
            allow_expand = True

        # Per-cell breakdown of saved/lost vs incumbent
        by_cell_delta = {}
        for g in CELLS:
            gm = np.array([opening_cell_from_label(e["opening_regime"]) == g for e in ref_eps], dtype=bool)
            if gm.any():
                gc = compare(cy[gm], inc_y[gm])
                by_cell_delta[g] = dict(n=int(gm.sum()), net=gc["net"], saved=gc["saved"], lost=gc["lost"])

        cands_out[cname] = dict(
            wins=int(ev["wins"]),
            n=int(ev["n"]),
            all_vs_incumbent=dict(net=all_c["net"], pp=round(all_c["pp"], 2), saved=all_c["saved"], lost=all_c["lost"], p=round(all_c["p"], 5)),
            in_target_scope=dict(n=int(in_mask.sum()), net=in_c["net"], pp=round(in_c["pp"], 2), saved=in_c["saved"], lost=in_c["lost"], p=round(in_c["p"], 5)),
            outside_target_scope=dict(n=int(out_mask.sum()), net=out_c["net"], pp=round(out_c["pp"], 2), saved=out_c["saved"], lost=out_c["lost"], p=round(out_c["p"], 5)),
            by_cell_delta=by_cell_delta,
            triggered_episodes=trig_n,
            local_verifier_success_rate=round(local_ok / max(1, trig_n), 4),
            mean_support_person_steps=round(sup_steps / max(1, trig_n), 2),
            mean_allies_lost_in_window=round(allies_lost / max(1, trig_n), 3),
            exit_reasons=dict(exits),
        )

    card = dict(
        skill_name=contract["skill_name"],
        skill_class=contract["skill_class"],
        target_scope=scope,
        incumbent_wins=int(incumbent["wins"]),
        incumbent_n=int(incumbent["n"]),
        candidates=cands_out,
    )
    if gen_ref is not None:
        assert_paired(incumbent, gen_ref)
        gc_all = compare(gen_ref["outcomes"], incumbent["outcomes"])
        card["equal_budget_general_ref"] = dict(
            wins=int(gen_ref["wins"]),
            n=int(gen_ref["n"]),
            net_vs_incumbent=gc_all["net"],
            pp_vs_incumbent=round(gc_all["pp"], 2),
        )
    return card, allow_expand


def deterministic_scoped_selector(calib_card: Dict[str, Any], allow_expand: bool) -> Dict[str, Any]:
    """Matched-information non-LLM deterministic selector for adoption comparison (GPT §4.1)."""
    cands = calib_card["candidates"]
    best_name = None
    best_key = (0, 0.0, 0)  # (in_scope_net > 0 required!, -support_steps, all_net)
    for cname, cv in cands.items():
        if cname == "global_all" and not allow_expand:
            continue
        in_net = int(cv["in_target_scope"]["net"])
        all_net = int(cv["all_vs_incumbent"]["net"])
        if in_net <= 0 or all_net <= 0:
            continue
        k = (all_net, -float(cv["mean_support_person_steps"]), in_net)
        if k > best_key:
            best_key = k
            best_name = cname
    if best_name is None:
        return dict(decision="disable", chosen_support_mode="none", rationale="deterministic: no candidate had positive in-scope & overall net gain")
    if best_name == "global_all":
        return dict(decision="expand_global", chosen_support_mode="none", rationale="deterministic: global_all achieved highest positive net gain")
    sm = best_name.replace("scoped_support_", "") if best_name.startswith("scoped_support_") else "none"
    return dict(decision="adopt_scoped", chosen_support_mode=sm, rationale=f"deterministic: selected {best_name} with net={best_key[0]}")


def adoption_schema(skill_class: str, allow_expand: bool) -> Dict[str, Any]:
    decs = ["disable", "adopt_scoped"]
    if allow_expand:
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


def train_skill(
    tag: str,
    contract: Dict[str, Any],
    backbone_path: Path,
    total_native_budget: int,
    seed: int,
    device: torch.device,
    workers: int,
    run_dir: Path,
) -> Dict[str, Any]:
    validate_contract_semantics(contract)
    out_dir = run_dir / "skills" / tag
    rec_p = out_dir / "receipt.json"
    if rec_p.exists():
        return read(rec_p)

    bb_gpu = load_v41(backbone_path, device)
    is_xrole_sep = (
        contract["skill_class"] == "cross_role_parallel"
        and bool(contract["roles"]["train_support_separately"])
        and contract["roles"]["support_mode"] != "none"
    )
    if is_xrole_sep:
        primary_native = int(round(total_native_budget * 2.0 / 3.0))
        support_native = int(total_native_budget - primary_native)
    else:
        primary_native = int(total_native_budget)
        support_native = 0
    vec_p = LedgerEnv(workers, run_dir / f"native_train_{tag}_P", seed + 11)
    try:
        env_p = FunctionalSkillTrainEnvV61(vec_p, bb_gpu, contract, train_role="primary", device=device, seed=seed + 17)
        sum_p = train_functional_skill_ppo_v61(
            env_p,
            backbone_path,
            out_dir / "primary",
            f"{tag}_P",
            total_skill_steps=65_536,
            max_total_native_steps=primary_native,
            seed=seed + 31,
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
        vec_s = LedgerEnv(workers, run_dir / f"native_train_{tag}_S", seed + 51)
        try:
            env_s = FunctionalSkillTrainEnvV61(
                vec_s, bb_gpu, contract, train_role="support", partner_model=prim_gpu, device=device, seed=seed + 57
            )
            sum_s = train_functional_skill_ppo_v61(
                env_s,
                backbone_path,
                out_dir / "support",
                f"{tag}_S",
                total_skill_steps=32_768,
                max_total_native_steps=support_native,
                seed=seed + 71,
                device=device,
            )
            support_ckpt = sum_s["ckpt"]
            ledger_s = vec_s.counts()
        finally:
            vec_s.close()

    rec = dict(
        tag=tag,
        contract=contract,
        backbone_sha=sha(backbone_path),
        primary_ckpt=sum_p["ckpt"],
        primary_sha=sum_p["final_sha"],
        support_ckpt=support_ckpt,
        support_sha=sha(Path(support_ckpt)) if support_ckpt else None,
        ledger_primary=ledger_p,
        ledger_support=ledger_s,
        total_native_steps=int(sum(ledger_p.values()) + sum(ledger_s.values())),
        audit_primary=sum_p["audit"],
        audit_support=sum_s["audit"] if sum_s else None,
    )
    save_json(rec_p, rec)
    return rec


def train_general_continuation(tag: str, steps: int, seed: int, device: torch.device, workers: int, run_dir: Path) -> Dict[str, Any]:
    out_dir = run_dir / "general" / tag
    rec_p = out_dir / "receipt.json"
    if rec_p.exists():
        return read(rec_p)
    steps_al = ((int(steps) + 2047) // 2048) * 2048
    d0 = read(INIT_D0_JSON)["contract"]
    vec = LedgerEnv(workers, run_dir / f"native_gen_{tag}", seed + 13)
    try:
        env = V52AlignedCombatEnv(vec, plan_none(), d0, None, device)
        train_v41_ppo(
            env,
            out_dir,
            f"v61_{tag}",
            total_env_steps=steps_al,
            regime="in_dist",
            seed=seed + 31,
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
        rec = dict(tag=tag, ckpt=str(out_dir / "model_final.pt"), final_sha=sha(out_dir / "model_final.pt"), ledger=ledger, total_steps=sum(ledger.values()))
        save_json(rec_p, rec)
        return rec
    finally:
        vec.close()


def calibrate_candidate(
    tag: str,
    contract: Dict[str, Any],
    train_rec: Dict[str, Any],
    cur_plan: Sequence[Dict[str, Any]],
    incumbent_cal: Dict[str, Any],
    p_cal: Dict[str, Any],
    workers: int,
    run_dir: Path,
    seed: int,
    gen_cal: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]], bool]:
    cal_dir = run_dir / "dev" / f"calib_{tag}"
    cal_dir.mkdir(parents=True, exist_ok=True)
    specs: List[Tuple[str, Dict[str, Any]]] = []
    if contract["skill_class"] == "cross_role_parallel":
        for sm in SUPPORT_MODES:
            specs.append((f"scoped_support_{sm}", dict(contract=contract, primary_ckpt=train_rec["primary_ckpt"], support_ckpt=train_rec["support_ckpt"], decision="adopt_scoped", chosen_support_mode=sm)))
    else:
        specs.append(("scoped_target", dict(contract=contract, primary_ckpt=train_rec["primary_ckpt"], support_ckpt=train_rec["support_ckpt"], decision="adopt_scoped", chosen_support_mode="none")))
    if contract["target_scope"] != "all":
        specs.append(("global_all", dict(contract=contract, primary_ckpt=train_rec["primary_ckpt"], support_ckpt=train_rec["support_ckpt"], decision="expand_global", chosen_support_mode=contract["roles"]["support_mode"])))

    missing = [(cn, ent) for cn, ent in specs if not (cal_dir / f"{cn}.json").exists()]
    if missing:
        vec = LedgerEnv(workers, run_dir / f"native_calib_{tag}", seed)
        try:
            for cn, ent in missing:
                d = eval_plan(vec, p_cal, BACKBONE_CKPT, [*cur_plan, ent], "dev_eval")
                save_json(cal_dir / f"{cn}.json", d)
                print(f"[V6.1 calib {tag}] {cn}: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
            save_json(run_dir / f"native_calib_{tag}/steps.json", vec.counts())
        finally:
            vec.close()
    evals = {cn: read(cal_dir / f"{cn}.json") for cn, _ in specs}
    card, allow_exp = summarize_calib_card(incumbent_cal, evals, contract, gen_ref=gen_cal)
    save_json(run_dir / f"decisions/calib_card_{tag}.json", card)
    return card, evals, allow_exp


def llm_adopt(tag: str, card: Dict[str, Any], allow_exp: bool, run_dir: Path) -> Dict[str, Any]:
    sch = adoption_schema(card["skill_class"], allow_exp)
    prompt = (
        "You are the upper-level team coordinator in BiCoSkill V6.1 deciding whether to adopt a newly trained "
        "functional skill into the team's active skill stack, using ONLY the independent `dev_calib_150` paired results.\n"
        "Rules:\n"
        "  - Choose `disable` if NO candidate improves whole-game team wins inside `target_scope` (net <= 0), "
        "even if `local_verifier_success_rate` is high.\n"
        "  - Choose `adopt_scoped` if a candidate achieves positive paired team gain inside `target_scope`.\n"
        "  - Choose `expand_global` (only available when outside-scope net > 0) ONLY if it helps both inside and outside.\n"
        "  - For `cross_role_parallel`, pick `chosen_support_mode` with best paired team gain and lower support person-steps on ties.\n"
        "Output JSON only. No tools, files, commands, or web.\n"
        + json.dumps(card, sort_keys=True)
    )
    return ask_llm(f"adopt_{tag}", prompt, sch, run_dir=run_dir)


def llm_propose_r2_contract(
    tag: str,
    explore_diag: Dict[str, Any],
    prior_candidate_memory: List[Dict[str, Any]],
    current_plan_desc: List[Dict[str, Any]],
    run_dir: Path,
) -> Dict[str, Any]:
    sch = functional_contract_schema(allowed_classes=list(SKILL_CLASSES))
    prompt = (
        "You are the upper-level strategic planner in BiCoSkill V6.1 (SMACv2 Protoss 5v5) designing the NEXT "
        "executable functional skill contract D2.\n"
        "You are given BOTH:\n"
        "  1. `explore_diagnostics`: current team's remaining failure breakdown on `dev_explore_120`.\n"
        "  2. `prior_candidate_memory`: complete empirical results of Round-1 skill(s) on `dev_calib_150` "
        "(saved, lost, net, exit reasons, support person-steps, per-cell deltas)—even if rejected!\n"
        "Design ONE complementary executable functional skill contract from "
        "{opening_pre, role_specialist, cross_role_parallel, phased_handover} that targets the remaining "
        "unsolved failures rather than repeating a failed mechanism.\n"
        "Semantic compatibility requirements:\n"
        "  - opening_pre: trigger='opening_spread', primary_role='all_allies', support_mode='none'\n"
        "  - role_specialist: trigger in {'pressured_ranged','ranged_on_contact'}, primary_role in {'pressured_ranged','all_ranged','all_melee'}, support_mode='none'\n"
        "  - cross_role_parallel: trigger='pressured_ranged', primary_role='pressured_ranged', support_mode in {'none','nearest_melee','nearest_ally','all_melee'}\n"
        "  - phased_handover: trigger in {'first_contact_window','endgame_low_count'}, primary_role='all_allies', support_mode='none'\n"
        "Keep `focused_workers` in {4,8,12} and use a unique `skill_name`. Output JSON only. No tools, files, commands, or web.\n"
        + json.dumps(
            dict(
                branch=tag,
                current_active_plan=current_plan_desc,
                explore_diagnostics=explore_diag,
                prior_candidate_memory=prior_candidate_memory,
            ),
            sort_keys=True,
        )
    )
    ans = ask_llm(f"contract_{tag}", prompt, sch, run_dir=run_dir)
    validate_contract_semantics(ans)
    return ans


def run_all(device: torch.device, workers: int = 16, run_dir: Path = DIR) -> Dict[str, Any]:
    if not run_dir.exists():
        prepare(run_dir, execute=True)
    p_exp = read(run_dir / "panels/dev_explore_120.json")
    p_cal = read(run_dir / "panels/dev_calib_150.json")

    # 0. Shared backbone evaluation on dev_explore_120 & dev_calib_150
    exp_base_p = run_dir / "dev/explore_base.json"
    cal_base_p = run_dir / "dev/calib_base.json"
    if not (exp_base_p.exists() and cal_base_p.exists()):
        vec = LedgerEnv(workers, run_dir / "native_dev_base", 16210000)
        try:
            if not exp_base_p.exists():
                save_json(exp_base_p, eval_plan(vec, p_exp, BACKBONE_CKPT, [], "dev_eval"))
            if not cal_base_p.exists():
                save_json(cal_base_p, eval_plan(vec, p_cal, BACKBONE_CKPT, [], "dev_eval"))
            save_json(run_dir / "native_dev_base/steps.json", vec.counts())
        finally:
            vec.close()
    exp_base = read(exp_base_p)
    cal_base = read(cal_base_p)
    print(f"[V6.1 BASE] explore={exp_base['wins']}/120 ({exp_base['win_rate']*100:.1f}%), calib={cal_base['wins']}/150 ({cal_base['win_rate']*100:.1f}%)", flush=True)

    # =====================================================================
    # STAGE P1: Single Cross-Role Parallel Skill Net Value Proof
    # =====================================================================
    c1 = canonical_contract_cross_role_parallel(target_scope="balanced", support_mode="nearest_melee")
    c1["skill_name"] = "p1_xrole_peel_screen"
    save_json(run_dir / "decisions/p1_contract.json", c1)
    tr1 = train_skill("p1_xrole", c1, BACKBONE_CKPT, P1_TOTAL_NATIVE, 16211000, device, workers, run_dir)
    gen1 = train_general_continuation("gen_eq_p1", tr1["total_native_steps"], 16212000, device, workers, run_dir)

    cal_gen1_p = run_dir / "dev/calib_gen_eq_p1.json"
    if not cal_gen1_p.exists():
        vec = LedgerEnv(workers, run_dir / "native_calib_gen1", 16213000)
        try:
            save_json(cal_gen1_p, eval_plan(vec, p_cal, Path(gen1["ckpt"]), [], "dev_eval"))
            save_json(run_dir / "native_calib_gen1/steps.json", vec.counts())
        finally:
            vec.close()
    cal_gen1 = read(cal_gen1_p)

    card1, evals1, allow_exp1 = calibrate_candidate("p1_xrole", c1, tr1, [], cal_base, p_cal, workers, run_dir, 16214000, gen_cal=cal_gen1)
    adopt1_llm = llm_adopt("p1_xrole", card1, allow_exp1, run_dir)
    adopt1_det = deterministic_scoped_selector(card1, allow_exp1)
    save_json(run_dir / "decisions/p1_adopt_llm.json", adopt1_llm)
    save_json(run_dir / "decisions/p1_adopt_det.json", adopt1_det)
    print(f"[V6.1 P1] LLM={adopt1_llm['decision']}/{adopt1_llm['chosen_support_mode']} | DET={adopt1_det['decision']}/{adopt1_det['chosen_support_mode']} | gen_eq_p1={cal_gen1['wins']}/150", flush=True)

    plan_p1 = []
    cal_after_p1 = cal_base
    if adopt1_llm["decision"] != "disable":
        plan_p1 = [dict(contract=c1, primary_ckpt=tr1["primary_ckpt"], support_ckpt=tr1["support_ckpt"], decision=adopt1_llm["decision"], chosen_support_mode=adopt1_llm["chosen_support_mode"])]
        if adopt1_llm["decision"] == "expand_global" and "global_all" in evals1:
            cal_after_p1 = evals1["global_all"]
        else:
            cal_after_p1 = evals1[f"scoped_support_{adopt1_llm['chosen_support_mode']}"]

    # Evaluate updated P1 plan on dev_explore_120 (for Branch B coev feedback!)
    exp_p1_p = run_dir / "dev/explore_after_p1.json"
    if plan_p1:
        if not exp_p1_p.exists():
            vec = LedgerEnv(workers, run_dir / "native_exp_p1", 16215000)
            try:
                save_json(exp_p1_p, eval_plan(vec, p_exp, BACKBONE_CKPT, plan_p1, "dev_eval"))
                save_json(run_dir / "native_exp_p1/steps.json", vec.counts())
            finally:
                vec.close()
        exp_after_p1 = read(exp_p1_p)
    else:
        exp_after_p1 = exp_base

    # =====================================================================
    # STAGE P2 + P3: Causal Branching (Old Tactic P0 vs Reorganized P1 + Full Feedback Memory)
    # =====================================================================
    # Branch A (Old Tactic): receives ONLY initial P0 diagnostics & ZERO P1 candidate memory (stale/fixed tactic!)
    d2_old = llm_propose_r2_contract(
        "branch_old_tactic_r2",
        summarize_explore_diagnostics(exp_base),
        prior_candidate_memory=[],
        current_plan_desc=[],
        run_dir=run_dir,
    )
    # Branch B (CoEv Tactic): receives NEW diagnostics under P1 + FULL P1 empirical candidate memory!
    p1_mem = [dict(round=1, contract=c1, adoption=adopt1_llm, calib_card=card1)]
    p1_desc = [dict(skill_name=e["contract"]["skill_name"], skill_class=e["contract"]["skill_class"], decision=e["decision"], support_mode=e["chosen_support_mode"]) for e in plan_p1]
    d2_coev = llm_propose_r2_contract(
        "branch_coev_tactic_r2",
        summarize_explore_diagnostics(exp_after_p1),
        prior_candidate_memory=p1_mem,
        current_plan_desc=p1_desc,
        run_dir=run_dir,
    )
    save_json(run_dir / "decisions/p3_d2_old.json", d2_old)
    save_json(run_dir / "decisions/p3_d2_coev.json", d2_coev)

    contracts_differ = digest({k: v for k, v in d2_old.items() if k not in ("need", "expected_team_change", "skill_name")}) != digest({k: v for k, v in d2_coev.items() if k not in ("need", "expected_team_change", "skill_name")})
    print(f"[V6.1 P3] D2_old=({d2_old['skill_class']}, {d2_old['target_scope']}) vs D2_coev=({d2_coev['skill_class']}, {d2_coev['target_scope']}) | structurally_different={contracts_differ}", flush=True)

    # Train BOTH R2 branches with identical seed & strictly equalized total native budget from shared backbone!
    tr2_old = train_skill("p3_old_r2", d2_old, BACKBONE_CKPT, P3_TOTAL_NATIVE, 16220000, device, workers, run_dir)
    tr2_coev = train_skill("p3_coev_r2", d2_coev, BACKBONE_CKPT, P3_TOTAL_NATIVE, 16220000, device, workers, run_dir)

    # Train exact equal-budget flat general PPO for total (R1 + R2) native steps
    tot_coev_steps = tr1["total_native_steps"] + tr2_coev["total_native_steps"]
    tot_old_steps = tr1["total_native_steps"] + tr2_old["total_native_steps"]
    gen_p3 = train_general_continuation("gen_eq_p3", max(tot_coev_steps, tot_old_steps), 16225000, device, workers, run_dir)

    # Final equal scoped calibration on dev_calib_150 for BOTH branches (equal replan opportunity!)
    card2_old, _, allow2_old = calibrate_candidate("p3_old_r2", d2_old, tr2_old, plan_p1, cal_after_p1, p_cal, workers, run_dir, 16226000)
    adopt2_old = llm_adopt("p3_old_r2", card2_old, allow2_old, run_dir)
    save_json(run_dir / "decisions/p3_adopt_old.json", adopt2_old)

    card2_coev, _, allow2_coev = calibrate_candidate("p3_coev_r2", d2_coev, tr2_coev, plan_p1, cal_after_p1, p_cal, workers, run_dir, 16227000)
    adopt2_coev = llm_adopt("p3_coev_r2", card2_coev, allow2_coev, run_dir)
    save_json(run_dir / "decisions/p3_adopt_coev.json", adopt2_coev)

    plan_old_final = list(plan_p1)
    if adopt2_old["decision"] != "disable":
        plan_old_final.append(dict(contract=d2_old, primary_ckpt=tr2_old["primary_ckpt"], support_ckpt=tr2_old["support_ckpt"], decision=adopt2_old["decision"], chosen_support_mode=adopt2_old["chosen_support_mode"]))

    plan_coev_final = list(plan_p1)
    if adopt2_coev["decision"] != "disable":
        plan_coev_final.append(dict(contract=d2_coev, primary_ckpt=tr2_coev["primary_ckpt"], support_ckpt=tr2_coev["support_ckpt"], decision=adopt2_coev["decision"], chosen_support_mode=adopt2_coev["chosen_support_mode"]))

    # Diagnostic forced-enable P1 plan (strictly labeled diagnostic, NOT replacing primary adopted plan!)
    diag_p1_b0 = [dict(contract=c1, primary_ckpt=tr1["primary_ckpt"], support_ckpt=tr1["support_ckpt"], decision="adopt_scoped", chosen_support_mode="none")]
    diag_p1_b1 = [dict(contract=c1, primary_ckpt=tr1["primary_ckpt"], support_ckpt=tr1["support_ckpt"], decision="adopt_scoped", chosen_support_mode="nearest_melee")]

    # Freeze ALL plans prior to touching sealed blind panels!
    lock_p = run_dir / "test_lock.json"
    lock_obj = dict(
        backbone_sha=sha(BACKBONE_CKPT),
        tactic_changed_p1=bool(len(plan_p1) > 0),
        contracts_differ_r2=bool(contracts_differ),
        plans=dict(
            backbone_base=dict(backbone=str(BACKBONE_CKPT), entries=[]),
            gen_eq_p1=dict(backbone=gen1["ckpt"], entries=[]),
            gen_eq_p3=dict(backbone=gen_p3["ckpt"], entries=[]),
            p1_adopted=dict(backbone=str(BACKBONE_CKPT), entries=plan_p1),
            p3_old_tactic=dict(backbone=str(BACKBONE_CKPT), entries=plan_old_final),
            p3_coev_full=dict(backbone=str(BACKBONE_CKPT), entries=plan_coev_final),
            diag_p1_forced_b0=dict(backbone=str(BACKBONE_CKPT), entries=diag_p1_b0),
            diag_p1_forced_b1_melee=dict(backbone=str(BACKBONE_CKPT), entries=diag_p1_b1),
        ),
        panels=read(run_dir / "protocol.json")["panels"],
    )
    if not lock_p.exists():
        save_json(lock_p, lock_obj)
    lock = read(lock_p)
    lock_sha = sha(lock_p)

    # Deduplicate identical plans so identical configs run once!
    seen: Dict[str, str] = {}
    src_map: Dict[str, str] = {}
    for k in sorted(lock["plans"].keys()):
        sig = digest(lock["plans"][k])
        src_map[k] = seen.setdefault(sig, k)

    # Sealed blind evaluation
    blind_dir = run_dir / "blind"
    blind_dir.mkdir(exist_ok=True)
    unique_labels = sorted(set(src_map.values()))
    idx = len(list(run_dir.glob("native_blind_5v5_*")))
    vec = LedgerEnv(workers, run_dir / f"native_blind_5v5_{idx:02d}", 16290000 + idx * 100)
    try:
        for pkey in ("blind_300", "ood_roster_150"):
            panel = validate_panel(read(run_dir / "panels" / f"{pkey}.json"))
            pout = blind_dir / pkey
            pout.mkdir(exist_ok=True)
            for lbl in unique_labels:
                fp = pout / f"{lbl}.json"
                if fp.exists():
                    continue
                spec = lock["plans"][lbl]
                d = eval_plan(vec, panel, Path(spec["backbone"]), spec["entries"], "test_eval")
                d["lock_sha256"] = lock_sha
                save_json(fp, d)
                print(f"[V6.1 {pkey}] {lbl}: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
        save_json(run_dir / f"native_blind_5v5_{idx:02d}/steps.json", vec.counts())
    finally:
        vec.close()

    # Zero-shot 6v6
    p6 = validate_panel(read(run_dir / "panels/blind_6v6_150.json"))
    p6out = blind_dir / "blind_6v6_150"
    p6out.mkdir(exist_ok=True)
    w6 = min(12, workers)
    vec6 = SubprocSMACVecEnv(n_envs=w6, race="protoss", regime="in_dist", n_units=6, base_seed=16295000)
    try:
        for lbl in unique_labels:
            fp = p6out / f"{lbl}.json"
            if fp.exists():
                continue
            spec = lock["plans"][lbl]
            bb = load_v41(Path(spec["backbone"]), CPU)
            runner = FunctionalSkillCoordinatorV61(bb, build_slots(spec["entries"], CPU), w6, CPU, race="protoss", history_mode="inherit")
            d = vec6.evaluate_panel(p6, runner, deterministic=True, strict_restart=True)
            assert_paired(d, d)
            d["lock_sha256"] = lock_sha
            save_json(fp, d)
            print(f"[V6.1 blind_6v6_150] {lbl}: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
    finally:
        vec6.close()

    return render_report(run_dir, src_map, tr1, tr2_old, tr2_coev, gen1, gen_p3)


def render_report(run_dir: Path, src_map: Dict[str, str], tr1, tr2_old, tr2_coev, gen1, gen_p3) -> Dict[str, Any]:
    lock = read(run_dir / "test_lock.json")
    blind_dir = run_dir / "blind"
    d300 = {k: read(blind_dir / "blind_300" / f"{v}.json") for k, v in src_map.items()}
    for k in d300:
        assert_paired(d300["backbone_base"], d300[k])

    pairs = [
        ("p3_coev_full", "backbone_base"),
        ("p3_coev_full", "gen_eq_p3"),
        ("p3_coev_full", "p3_old_tactic"),
        ("p1_adopted", "backbone_base"),
        ("p1_adopted", "gen_eq_p1"),
        ("diag_p1_forced_b0", "backbone_base"),
        ("diag_p1_forced_b1_melee", "backbone_base"),
        ("diag_p1_forced_b1_melee", "diag_p1_forced_b0"),
    ]
    tests = {f"{a}_vs_{b}": compare(d300[a]["outcomes"], d300[b]["outcomes"]) for a, b in pairs}

    # Aggregate transparent non-training step accounting (explore + calibration + test)
    dev_eval_steps = 0
    for sf in sorted(run_dir.glob("native_*/steps.json")):
        if "blind" not in sf.parent.name:
            dev_eval_steps += sum(read(sf).values())

    L = ["# BiCoSkill V6.1 (P1 + P2 + P3)：修正后单技能价值与闭环分叉协同演化报告\n"]
    L.append(f"- **运行目录**：`{run_dir}`；**模型**：`{MODEL}`；**起点主干**：`V5.3 Fixed-R6`")
    L.append(f"- **因果链核查**：P1 战术改变 = `{lock['tactic_changed_p1']}`；R2 探索合同结构分化 (`D2_coev != D2_old`) = `{lock['contracts_differ_r2']}`")
    L.append(f"- **严格训练总原生步**：`P1_skill={tr1['total_native_steps']:,}` (`gen_eq_p1={gen1['total_steps']:,}`)，`P3_coev={tr1['total_native_steps']+tr2_coev['total_native_steps']:,}`，`P3_old={tr1['total_native_steps']+tr2_old['total_native_steps']:,}` (`gen_eq_p3={gen_p3['total_steps']:,}`)")
    L.append(f"- **独立开发与校准评估步（与训练步分开计账）**：`{dev_eval_steps:,}` 步\n")

    L.append("## 1. 封存盲测主表（`v61_blind_test_300` + `ood_roster_150` + 零样本 `6v6_150`）")
    L.append("| 方法 | 启用技能数 | `blind_300` (5v5) | `ood_roster_150` | `blind_6v6_150` | 相对裸主干动作变化局 |")
    L.append("|---|---:|---|---|---|---:|")
    base_eps = d300["backbone_base"]["episodes"]
    for k in ("backbone_base", "gen_eq_p1", "gen_eq_p3", "p1_adopted", "p3_old_tactic", "p3_coev_full", "diag_p1_forced_b0", "diag_p1_forced_b1_melee"):
        e3 = d300[k]
        lo, hi = wilson_ci(e3["wins"], e3["n"])
        n_sk = len(lock["plans"][k]["entries"])
        dr = read(blind_dir / "ood_roster_150" / f"{src_map[k]}.json")
        d6 = read(blind_dir / "blind_6v6_150" / f"{src_map[k]}.json")
        adiff = sum(a["planner_telemetry"]["actions_sha256"] != b["planner_telemetry"]["actions_sha256"] for a, b in zip(base_eps, e3["episodes"]))
        L.append(
            f"| `{k}` | {n_sk} | **{e3['wins']}/{e3['n']} ({e3['win_rate']*100:.1f}%)** [{lo*100:.1f}–{hi*100:.1f}%] | "
            f"{dr['wins']}/{dr['n']} (**{dr['win_rate']*100:.1f}%**) | {d6['wins']}/{d6['n']} (**{d6['win_rate']*100:.1f}%**) | {adiff}/300 |"
        )
    L.append("\n## 2. 严格配对检验（`blind_300`）")
    L.append("| 对比 | 净胜（救回/丢掉） | 差值 (pp) | 95% CI (pp) | 双侧 $p$ |")
    L.append("|---|---:|---:|---|---:|")
    for k, t in tests.items():
        L.append(f"| `{k}` | `{t['net']:+d}` (`+{t['saved']}/−{t['lost']}`) | **{t['pp']:+.2f}** | [{t['paired_ci95_pp'][0]:+.2f}, {t['paired_ci95_pp'][1]:+.2f}] | {t['p']:.5g} |")
    (run_dir / "V61_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    summary = dict(tests=tests, blind_300={k: dict(wins=d300[k]["wins"], n=d300[k]["n"]) for k in d300}, source=src_map)
    save_json(run_dir / "v61_results.json", summary)
    print(f"[V6.1 REPORT] Written to {run_dir / 'V61_REPORT.md'}", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["preflight", "all"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    torch.set_num_threads(1)
    dev = torch.device(args.device if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    if args.stage == "preflight":
        prepare(DIR, execute=False)
    else:
        run_all(dev, workers=args.workers, run_dir=DIR)
