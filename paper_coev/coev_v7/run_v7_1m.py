"""BiCoSkill V7 (1.0M Steps): Fair 4-Group Core Ablation + External MARL Suite with `gemini-4-neon-high`.

Core Research Question:
  Under IDENTICAL initial library `K0`, IDENTICAL RL budget (`1.0M` new native steps across 4 x 250K rounds),
  and IDENTICAL upper `gemini-4-neon-high` planning budget, does continuous bidirectional co-evolution
  (`BiCoSkill`) outperform:
    1. `Planning-Only`    (0 new RL steps, 4 iterative `4-Neon-High` planning rounds over frozen `K0`)
    2. `Exploration-Only` (1.0M autonomous 4-class QD skills + 4 successors, non-LLM statistical selector)
    3. `Decoupled`        (SHARES exact 1.0M autonomous library with #2 + 4 iterative `4-Neon-High` planning rounds)
    4. `BiCoSkill V7`     (1.0M demand-driven faithful skills + handover-aligned successors + mandatory per-round
                           post-skill `4-Neon-High` replanning!)
  Plus causal & external baselines:
    - `BiCoSkill-NoReplan` (BiCoSkill's learned library without post-skill LLM replanning -> isolates Delta_int!)
    - `BiCoSkill-SuccOnly` (BiCoSkill's co-adapted successor alone, skills OFF -> isolates skill-stack value!)
    - `GEN-EQ (1.07M)`     (monolithic V4.1 PPO from `cb_v1`, matching `70K K0 + 1.0M` total native steps!)
    - `GEN-Scoped (1.07M)` (live pre-registered same-scope monolithic PPO)

Fixes ALL V6.2 defects:
  - Link 1: `diagnose_active_plan_3way` ALWAYS reads `active_eval` (never `sorted(keys)[0]`), partitioning
            Type A (misrouted), Type B (triggered fail), and Type C (true common fail).
  - Link 2: `FunctionalSkillWindowV7` (non-zero anti-splash `geom_term`, focus-fire/kill reward, strict
            anti-fake-pass verifier) + `100%` step utilization (`130K` skill + `120K` handover-aligned successor).
  - Link 3: Mandatory post-skill `gemini-4-neon-high` replanning after EVERY round with independent confirmation!
"""
from __future__ import annotations

import argparse
import json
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
from paper_coev.coev_v62.context_dsl import (
    default_when_predicate,
    statistical_context_selector,
)
from paper_coev.coev_v62.run_v62_coev import ScopedGeneralRunner
from paper_coev.coev_v7.contracts_v7 import (
    CELLS,
    SKILL_CLASSES,
    canonical_contract_cross_role_parallel,
    canonical_contract_opening_pre,
    functional_contract_schema,
    opening_cell_from_label,
    validate_contract_semantics,
)
from paper_coev.coev_v7.coordinator_v7 import ContextSkillCoordinatorV7, RegisteredSkillV7
from paper_coev.coev_v7.diagnostics_v7 import (
    autonomous_qd_next_contract,
    build_strict_capability_card,
    context_plan_v7_schema,
    diagnose_active_plan_3way,
)
from paper_coev.coev_v7.trainer_v7 import (
    TeamAwareSkillTrainEnvV7,
    scan_counterfactual_bank_v7,
    train_functional_skill_ppo_v7,
    train_handover_aligned_successor_v7,
)
from paper_coev.config import ROOT
from paper_coev.protocol import assert_paired, digest, save_json, validate_panel
from paper_coev.vec_env import SubprocSMACVecEnv

RUNS = ROOT / "paper_coev/runs"
INIT_BACKBONE_CKPT = RUNS / "bicoskill_v52_main_s1400/shared/cb_v1/model_final.pt"
INIT_D0_JSON = RUNS / "bicoskill_v52_main_s1400/init_P0_D0.json"
DIR = RUNS / "bicoskill_v7_1m_s1800"
MODEL = "gemini-4-neon-high"
CPU = torch.device("cpu")

# Strict 1.0M-step budget structure: 4 rounds x (130K skill + 120K handover-aligned successor) = 1,000,000!
N_ROUNDS = 4
K0_SKILL_NATIVE = 35_000          # 2 x 35K = 70K shared K0 init (also granted to GEN-EQ -> 1,070K!)
ROUND_SKILL_NATIVE = 130_000      # includes counterfactual bank scan + Phase-1 local mastery + Phase-2 team Delta-V
ROUND_SUCC_NATIVE = 122_880       # 60 updates x 2048 steps (handover-aligned combat co-adaptation)
BANK_SIZE = 200


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def read(p: Path) -> Any:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load_v41(p: Path, device: torch.device = CPU) -> torch.nn.Module:
    return load_v41_model(p, device)[0].eval()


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
    ans = llm_driver.request(prompt, schema, out, provider="agy", model=MODEL, timeout=420)
    Draft202012Validator(schema).validate(ans)
    save_json(acc, dict(input=h, model=MODEL, answer=ans, attempt=out.name))
    return ans


def sanitize_rules(rules: Sequence[Dict[str, Any]], skill_specs: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in rules:
        rc = json.loads(json.dumps(r))
        sc = skill_specs[rc["skill_id"]]["contract"]["skill_class"]
        if sc != "cross_role_parallel":
            rc["support_mode"] = "none"
        w = rc["when"]
        for lo, hi in (("min_spread", "max_spread"), ("min_isolated_dist", "max_isolated_dist"), ("min_melee_count", "max_melee_count"), ("min_rare_count", "max_rare_count")):
            if w[lo] > w[hi]:
                w[lo], w[hi] = w[hi], w[lo]
        out.append(rc)
    return out


def default_rule_for_skill(sid: str, contract: Dict[str, Any]) -> Dict[str, Any]:
    sc = str(contract["target_scope"])
    cells = list(CELLS) if sc == "all" else (
        ["compact_balanced", "spread_balanced"] if sc == "balanced" else (
            ["compact_melee", "spread_melee"] if sc == "melee_heavy" else (
                ["spread_balanced", "spread_melee"] if sc == "spread" else (
                    ["compact_balanced", "compact_melee"] if sc == "compact" else [sc]
                )
            )
        )
    )
    w = default_when_predicate(cells)
    if sc == "with_rare":
        w["cells"] = list(CELLS)
        w["min_rare_count"] = 1
    elif sc == "no_rare":
        w["cells"] = list(CELLS)
        w["max_rare_count"] = 0
    sup = contract["roles"]["support_mode"] if contract["skill_class"] == "cross_role_parallel" else "none"
    return dict(
        rule_id=f"def_{sid}"[:48],
        skill_id=sid,
        support_mode=sup,
        reset_successor_gru=bool(contract["handover"]["reset_successor_gru"]),
        when=w,
    )


def load_registry(skill_specs: Dict[str, Dict[str, Any]], ids: Sequence[str], device: torch.device = CPU) -> Dict[str, RegisteredSkillV7]:
    reg: Dict[str, RegisteredSkillV7] = {}
    for sid in set(ids):
        sp = skill_specs[sid]
        pm = load_v41(Path(sp["primary_ckpt"]), device)
        sm = load_v41(Path(sp["support_ckpt"]), device) if sp.get("support_ckpt") else None
        reg[sid] = RegisteredSkillV7(sid, sp["contract"], pm, sm)
    return reg


def eval_v7_plan(
    vec: LedgerEnv,
    panel: Dict[str, Any],
    backbone_ckpt: Path,
    skill_specs: Dict[str, Dict[str, Any]],
    rules: Sequence[Dict[str, Any]],
    column: str = "dev_eval",
) -> Dict[str, Any]:
    bb = load_v41(backbone_ckpt, CPU)
    reg = load_registry(skill_specs, [r["skill_id"] for r in rules], CPU)
    coord = ContextSkillCoordinatorV7(bb, reg, rules, vec.n_envs, CPU, race="protoss", history_mode="inherit")
    d = vec.evaluate_panel(panel, coord, column=column)
    assert_paired(d, d)
    require(d["panel_sha256"] == panel["sha256"] and len(d["episodes"]) == panel["n_episodes"], "panel mismatch")
    return d


def prepare(run_dir: Path = DIR, execute: bool = True) -> Dict[str, Any]:
    for f, h in FROZEN.items():
        require(sha(f) == h, f"frozen file drifted: {f}")
    require(INIT_BACKBONE_CKPT.exists(), f"missing init backbone: {INIT_BACKBONE_CKPT}")
    require(not run_dir.exists(), f"refuse to overwrite: {run_dir}")
    ex = Exclusions.historical()
    panels = {
        "p0_identity_60": build_fresh_panel(ex, "v7_p0_identity_60", 18000000, 60, regime="in_dist", n_units=5),
        "dev_explore_150": build_fresh_panel(ex, "v7_dev_explore_150", 18010000, 150, regime="in_dist", n_units=5),
        "dev_confirm_150": build_fresh_panel(ex, "v7_dev_confirm_150", 18020000, 150, regime="in_dist", n_units=5),
        "final_confirm_150": build_fresh_panel(ex, "v7_final_confirm_150", 18030000, 150, regime="in_dist", n_units=5),
        "blind_300": build_fresh_panel(ex, "v7_blind_test_300", 18050000, 300, regime="in_dist", n_units=5),
        "ood_roster_150": build_fresh_panel(ex, "v7_ood_roster_150", 18060000, 150, regime="ood_roster", n_units=5),
        "ood_surrounded_150": build_fresh_panel(ex, "v7_ood_surrounded_150", 18070000, 150, regime="ood_spawn_surrounded", n_units=5),
        "blind_6v6_150": build_fresh_panel(ex, "v7_blind_6v6_150", 18080000, 150, regime="in_dist", n_units=6),
    }
    proto = dict(
        name="BiCoSkill_V7_1M_4Group_Fair_CoEvolution",
        init_backbone=str(INIT_BACKBONE_CKPT),
        init_backbone_sha=sha(INIT_BACKBONE_CKPT),
        model=MODEL,
        n_rounds=N_ROUNDS,
        round_skill_native=ROUND_SKILL_NATIVE,
        round_succ_native=ROUND_SUCC_NATIVE,
        history_excluded_count=len(ex.files),
        panels={k: p["sha256"] for k, p in panels.items()},
    )
    print("V7 1M preflight OK:", {k: (p["n_episodes"], p["sha256"][:12]) for k, p in panels.items()}, flush=True)
    if execute:
        run_dir.mkdir(parents=True, exist_ok=False)
        save_json(run_dir / "protocol.json", proto)
        for k, p in panels.items():
            save_json(run_dir / "panels" / f"{k}.json", p)
    return proto


def train_one_skill_v7(
    tag: str,
    contract: Dict[str, Any],
    init_ckpt: Path,
    succ_ckpt: Path,
    succ_skill_specs: Dict[str, Dict[str, Any]],
    succ_rules: Sequence[Dict[str, Any]],
    total_native_budget: int,
    seed: int,
    device: torch.device,
    workers: int,
    run_dir: Path,
    *,
    local_warmup_steps: int = 24_000,
    use_bank: bool = True,
) -> Dict[str, Any]:
    validate_contract_semantics(contract)
    out_dir = run_dir / "skills" / tag
    rec_p = out_dir / "receipt.json"
    if rec_p.exists():
        return read(rec_p)

    bb_gpu = load_v41(succ_ckpt, device)
    succ_reg = load_registry(succ_skill_specs, [r["skill_id"] for r in succ_rules], device)
    is_xrole_sep = (
        contract["skill_class"] == "cross_role_parallel"
        and bool(contract["roles"]["train_support_separately"])
        and contract["roles"]["support_mode"] != "none"
    )
    vec = LedgerEnv(workers, run_dir / f"native_skill_{tag}", seed + 11)
    try:
        bank = None
        bank_steps = 0
        if use_bank and total_native_budget >= 80_000:
            bank = scan_counterfactual_bank_v7(
                vec, bb_gpu, succ_reg, succ_rules, contract["target_scope"], bank_size=BANK_SIZE, seed=seed + 50_000, device=device
            )
            bank_steps = int(bank["steps_scanned"])
            save_json(out_dir / "bank_summary.json", {k: v for k, v in bank.items() if k not in ("fail_bank", "win_bank", "all_bank")})
            print(f"[{tag}] bank={bank['bank_size']} (fail={bank['n_fail']}, inc_wr={bank['inc_win_rate']*100:.1f}%) in {bank_steps:,} steps", flush=True)

        rem = max(20_000, int(total_native_budget) - bank_steps)
        if is_xrole_sep:
            p_budget = int(round(rem * 0.68))
            s_budget = int(rem - p_budget)
        else:
            p_budget = rem
            s_budget = 0

        eff_warmup = min(int(local_warmup_steps), p_budget // 3)
        env_p = TeamAwareSkillTrainEnvV7(
            vec,
            bb_gpu,
            contract,
            successor_registry=succ_reg,
            successor_rules=succ_rules,
            train_role="primary",
            counterfactual_bank=bank,
            fail_sample_prob=0.60,
            delta_v_weight=(1.0 if bank is not None else 0.0),
            coord_cost_weight=0.015,
            device=device,
            seed=seed + 17,
        )
        sum_p = train_functional_skill_ppo_v7(
            env_p,
            init_ckpt,
            out_dir / "primary",
            f"{tag}_P",
            total_skill_steps=131_072,
            max_total_native_steps=p_budget,
            local_warmup_native_steps=eff_warmup,
            seed=seed + 31,
            device=device,
        )
        support_ckpt = None
        sum_s = None
        if is_xrole_sep and s_budget >= 15_000:
            prim_gpu = load_v41(Path(sum_p["ckpt"]), device)
            env_s = TeamAwareSkillTrainEnvV7(
                vec,
                bb_gpu,
                contract,
                successor_registry=succ_reg,
                successor_rules=succ_rules,
                train_role="support",
                partner_model=prim_gpu,
                counterfactual_bank=bank,
                fail_sample_prob=0.60,
                delta_v_weight=(1.0 if bank is not None else 0.0),
                coord_cost_weight=0.015,
                device=device,
                seed=seed + 57,
            )
            sum_s = train_functional_skill_ppo_v7(
                env_s,
                init_ckpt,
                out_dir / "support",
                f"{tag}_S",
                total_skill_steps=65_536,
                max_total_native_steps=s_budget,
                local_warmup_native_steps=0,
                seed=seed + 71,
                device=device,
            )
            support_ckpt = sum_s["ckpt"]
        led = vec.counts()
    finally:
        vec.close()

    rec = dict(
        tag=tag,
        contract=contract,
        primary_ckpt=sum_p["ckpt"],
        primary_sha=sum_p["final_sha"],
        support_ckpt=support_ckpt,
        support_sha=sha(Path(support_ckpt)) if support_ckpt else None,
        bank_steps=bank_steps,
        ledger=led,
        total_native_steps=int(sum(led.values())),
        audit_primary=sum_p["audit"],
        audit_support=sum_s["audit"] if sum_s else None,
    )
    save_json(rec_p, rec)
    return rec


def train_successor_stage_v7(
    tag: str,
    init_ckpt: Path,
    skill_specs: Dict[str, Dict[str, Any]],
    active_rules: Sequence[Dict[str, Any]],
    steps: int,
    seed: int,
    device: torch.device,
    workers: int,
    run_dir: Path,
) -> Dict[str, Any]:
    out_dir = run_dir / "successors" / tag
    rec_p = out_dir / "receipt.json"
    if rec_p.exists():
        return read(rec_p)
    reg_gpu = load_registry(skill_specs, [r["skill_id"] for r in active_rules], device)
    vec = LedgerEnv(workers, run_dir / f"native_succ_{tag}", seed + 13)
    try:
        res = train_handover_aligned_successor_v7(
            vec,
            init_ckpt,
            reg_gpu,
            active_rules,
            out_dir,
            tag,
            total_env_steps=int(steps),
            seed=seed + 31,
            device=device,
        )
        led = vec.counts()
    finally:
        vec.close()
    rec = dict(tag=tag, ckpt=res["ckpt"], final_sha=res["final_sha"], ledger=led, total_native_steps=int(sum(led.values())), skill_triggers=res["skill_triggers_total"])
    save_json(rec_p, rec)
    return rec


def train_monolithic_gen(tag: str, total_steps: int, seed: int, device: torch.device, workers: int, run_dir: Path) -> Dict[str, Any]:
    out_dir = run_dir / "general" / tag
    rec_p = out_dir / "receipt.json"
    if rec_p.exists():
        return read(rec_p)
    steps_al = ((int(total_steps) + 2047) // 2048) * 2048
    d0 = read(INIT_D0_JSON)["contract"]
    vec = LedgerEnv(workers, run_dir / f"native_gen_{tag}", seed + 19)
    try:
        env = V52AlignedCombatEnv(vec, plan_none(), d0, None, device)
        train_v41_ppo(
            env,
            out_dir,
            f"v7_{tag}",
            total_env_steps=steps_al,
            regime="in_dist",
            seed=seed + 41,
            device=device,
            init_ckpt=INIT_BACKBONE_CKPT,
            ref_ckpt=INIT_BACKBONE_CKPT,
            override_logit_scale=1.0,
            kl_coef_start=0.015,
            kl_end_frac=0.25,
            entropy_coef_start=0.0014,
            entropy_coef_end=0.0003,
            actor_lr=9.0e-5,
            actor_lr_end=2.0e-5,
            critic_lr=2.5e-4,
            critic_lr_end=6.0e-5,
            clip_eps=0.12,
            target_kl=0.018,
            rollout_len=128,
            chunk_len=16,
            ppo_epochs=5,
            num_mini_batch=2,
            warmup_critic_updates=3,
            log_interval_updates=32,
        )
        led = vec.counts()
        rec = dict(tag=tag, ckpt=str(out_dir / "model_final.pt"), final_sha=sha(out_dir / "model_final.pt"), ledger=led, total_steps=int(sum(led.values())))
        save_json(rec_p, rec)
        return rec
    finally:
        vec.close()


def llm_replan_and_confirm(
    call_name: str,
    cur_plan: Dict[str, Any],
    cur_exp: Dict[str, Any],
    cur_conf: Dict[str, Any],
    skill_specs: Dict[str, Dict[str, Any]],
    succ_ckpts: Dict[str, str],
    lib_exp_evals: Dict[str, Dict[str, Any]],
    strict_cards: Dict[str, Dict[str, Any]],
    p_exp: Dict[str, Any],
    p_conf: Dict[str, Any],
    workers: int,
    run_dir: Path,
    seed: int,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Mandatory `gemini-4-neon-high` post-skill replanning with strict 3-way active diagnosis & independent confirm gate!"""
    diag3 = diagnose_active_plan_3way("active_current", cur_exp, lib_exp_evals)
    save_json(run_dir / f"decisions/diag3_{call_name}.json", diag3)

    skill_catalog = {
        sid: dict(
            skill_class=sp["contract"]["skill_class"],
            target_scope=sp["contract"]["target_scope"],
            trigger_kind=sp["contract"]["trigger"]["kind"],
            primary_role=sp["contract"]["roles"]["primary_role"],
            has_support_model=bool(sp.get("support_ckpt") is not None),
        )
        for sid, sp in skill_specs.items()
    }
    schema = context_plan_v7_schema(list(skill_specs.keys()), list(succ_ckpts.keys()))
    prompt = (
        "You are the upper-level strategic coordinator in BiCoSkill V7 (SMACv2 Protoss 5v5) performing "
        "POST-SKILL REPLANNING over the current version-retained skill library and combat successors.\n"
        "You are given ONLY `dev_explore_150` evidence:\n"
        "  1. `active_3way_diagnosis`: STRICTLY from the currently deployed plan — separating Type A (misrouted / "
        "     already solvable by another library skill), Type B (skill triggered but failed locally / aborted), "
        "     and Type C (true common failures).\n"
        "  2. `strict_capability_cards`: truthful strict local verifier pass rate (0% fake pass!), ally deaths, "
        "     exit reasons, paired saved/lost, AND strictly pre-call observable feature split tables (`by_cell`, "
        "     `by_spread`, `by_midline_margin`, `by_isolated_dist`, `by_rare_count`, `by_enemy_visible_t0`).\n"
        "Propose 2 or 3 distinct, parsimonious executable `ContextPlan` compositions (`successor_id` + ordered `rules`) "
        "to be tested live on an independent confirmation set:\n"
        "  - Fix Type A failures by dispatching winning skills/roles on their winning cells.\n"
        "  - Fix Type B failures by gating skills strictly to pre-call conditions where saved > lost (or disabling harmful rules).\n"
        "  - Combine complementary heterogeneous skills cleanly (e.g., opening_pre -> phased_handover / role_specialist / cross_role_parallel).\n"
        "  - Avoid overfitting tiny buckets (n < 8). Output JSON only. No tools, files, commands, or web.\n"
        + json.dumps(
            dict(
                current_plan=cur_plan,
                available_successors=sorted(succ_ckpts.keys()),
                skill_catalog=skill_catalog,
                active_3way_diagnosis=diag3,
                strict_capability_cards=strict_cards,
            ),
            sort_keys=True,
        )
    )
    ans = ask_llm(f"replan_{call_name}", prompt, schema, run_dir=run_dir)
    save_json(run_dir / f"decisions/replan_{call_name}.json", ans)

    ev_dir = run_dir / f"replan_evals/{call_name}"
    ev_dir.mkdir(parents=True, exist_ok=True)
    cands: List[Tuple[str, Dict[str, Any]]] = []
    for idx, cp in enumerate(ans["candidate_plans"]):
        plan_obj = dict(
            plan_name=cp["plan_name"],
            successor_id=cp["successor_id"],
            rules=sanitize_rules(cp["rules"], skill_specs),
        )
        cands.append((f"cand_{idx}", plan_obj))

    missing = [
        (pk, pnl, nm, pl)
        for pk, pnl in (("exp", p_exp), ("conf", p_conf))
        for nm, pl in cands
        if not (ev_dir / f"{pk}_{nm}.json").exists()
    ]
    if missing:
        vec = LedgerEnv(workers, run_dir / f"native_replan_{call_name}", seed)
        try:
            for pk, pnl, nm, pl in missing:
                d = eval_v7_plan(vec, pnl, Path(succ_ckpts[pl["successor_id"]]), skill_specs, pl["rules"], "dev_eval")
                save_json(ev_dir / f"{pk}_{nm}.json", d)
                print(f"[V7 replan {call_name} {pk}] {nm} ({pl['successor_id']}, {len(pl['rules'])} rules): {d['wins']}/{d['n']}", flush=True)
            save_json(run_dir / f"native_replan_{call_name}/steps.json", vec.counts())
        finally:
            vec.close()

    # Independent confirmation gate on `p_conf`: strictly requires positive net gain over `cur_conf`!
    best_plan = cur_plan
    best_exp = cur_exp
    best_conf = cur_conf
    best_net = 0
    cand_rows = {}
    for nm, pl in cands:
        ec = read(ev_dir / f"conf_{nm}.json")
        ee = read(ev_dir / f"exp_{nm}.json")
        cmp_c = compare(ec["outcomes"], cur_conf["outcomes"])
        cand_rows[nm] = dict(plan_name=pl["plan_name"], successor_id=pl["successor_id"], n_rules=len(pl["rules"]), exp_wins=ee["wins"], conf_wins=ec["wins"], conf_vs_inc=cmp_c)
        if cmp_c["net"] > best_net:
            best_net = int(cmp_c["net"])
            best_plan = pl
            best_exp = ee
            best_conf = ec

    rec = dict(
        call_name=call_name,
        adopted_new=(best_net > 0),
        best_conf_net=best_net,
        selected_plan=best_plan,
        candidates=cand_rows,
    )
    save_json(run_dir / f"decisions/confirm_{call_name}.json", rec)
    print(f"[V7 CONFIRM {call_name}] adopted={rec['adopted_new']} (net={best_net:+d}) -> {best_plan['plan_name']} ({best_conf['wins']}/150)", flush=True)
    return best_plan, best_exp, best_conf, rec


def llm_propose_demand_v7(
    call_name: str,
    cur_plan: Dict[str, Any],
    cur_exp: Dict[str, Any],
    lib_exp_evals: Dict[str, Dict[str, Any]],
    prior_cards: Dict[str, Dict[str, Any]],
    skill_specs: Dict[str, Dict[str, Any]],
    run_dir: Path,
) -> Dict[str, Any]:
    """`gemini-4-neon-high` downward demand synthesis strictly from `active_eval`'s 3-way diagnosis!"""
    diag3 = diagnose_active_plan_3way("active_current", cur_exp, lib_exp_evals)
    save_json(run_dir / f"decisions/demand_diag3_{call_name}.json", diag3)
    existing = {
        sid: dict(skill_class=sp["contract"]["skill_class"], target_scope=sp["contract"]["target_scope"], trigger=sp["contract"]["trigger"]["kind"])
        for sid, sp in skill_specs.items()
    }
    schema = functional_contract_schema(list(SKILL_CLASSES))
    prompt = (
        "You are the upper-level strategic scientist in BiCoSkill V7 (SMACv2 Protoss 5v5) proposing the NEXT "
        "executable functional skill contract D_r for lower-level RL exploration.\n"
        "You are given:\n"
        "  1. `active_3way_diagnosis`: STRICTLY from the currently deployed plan — showing Type A (misrouted), "
        "     Type B (triggered fail), and Type C (`true_common_fail` episodes that NO existing skill solves) "
        "     with exact battle anatomy (`mean_first_death_step`, `mean_engage_spread`, `mean_focus_conc`, "
        "     `mean_multi_drop`, `close_losses_ret12p`, `mean_rare_count`).\n"
        "  2. `existing_skills` and `prior_strict_cards` (with truthful strict local success rates & exit reasons).\n"
        "Target the LARGEST unsolved Type C `true_common_fail` gap (or replace a weak Type B mechanism) with ONE "
        "complementary functional skill from {opening_pre, role_specialist, cross_role_parallel, phased_handover}.\n"
        "NOTE: All 4 classes have faithful dense shaping & strict zero-death/anti-splash verifiers in V7.\n"
        "Semantic compatibility rules:\n"
        "  - opening_pre: trigger='opening_spread', primary_role='all_allies', support_mode='none'\n"
        "  - role_specialist: trigger in {'pressured_ranged','ranged_on_contact'}, primary_role in {'pressured_ranged','all_ranged','all_melee'}, support_mode='none'\n"
        "  - cross_role_parallel: trigger='pressured_ranged', primary_role='pressured_ranged', support_mode in {'none','nearest_melee','nearest_ally','all_melee'}\n"
        "  - phased_handover: trigger in {'first_contact_window','endgame_low_count'}, primary_role='all_allies', support_mode='none'\n"
        "Use `focused_workers=12`, `reset_successor_gru=false`, and a unique `skill_name`. Output JSON only.\n"
        + json.dumps(
            dict(
                round_tag=call_name,
                current_active_plan=cur_plan,
                existing_skills=existing,
                active_3way_diagnosis=diag3,
                prior_strict_cards=prior_cards,
            ),
            sort_keys=True,
        )
    )
    ans = ask_llm(f"demand_{call_name}", prompt, schema, run_dir=run_dir)
    validate_contract_semantics(ans)
    save_json(run_dir / f"decisions/demand_{call_name}.json", ans)
    print(f"[V7 DEMAND {call_name}] ({ans['skill_class']}, {ans['target_scope']}, {ans['trigger']['kind']}) name={ans['skill_name']}", flush=True)
    return ans


def run_all(device: torch.device, workers: int = 16, run_dir: Path = DIR) -> Dict[str, Any]:
    if not run_dir.exists():
        prepare(run_dir, execute=True)

    p_id = validate_panel(read(run_dir / "panels/p0_identity_60.json"))
    p_exp = validate_panel(read(run_dir / "panels/dev_explore_150.json"))
    p_conf = validate_panel(read(run_dir / "panels/dev_confirm_150.json"))
    p_fconf = validate_panel(read(run_dir / "panels/final_confirm_150.json"))

    # =====================================================================
    # STAGE 0: Build Shared K0 = {cb_v1, k0_basic_rally (35K), k0_basic_peel (35K)} + P0 Identity Gate!
    # =====================================================================
    c_k0_rally = canonical_contract_opening_pre(target_scope="spread_balanced")
    c_k0_rally["skill_name"] = "k0_basic_rally"
    c_k0_rally["focused_workers"] = 12
    c_k0_rally["handover"]["reset_successor_gru"] = False

    c_k0_peel = canonical_contract_cross_role_parallel(target_scope="balanced", support_mode="nearest_melee")
    c_k0_peel["skill_name"] = "k0_basic_peel"
    c_k0_peel["focused_workers"] = 12
    c_k0_peel["roles"]["train_support_separately"] = False
    c_k0_peel["handover"]["reset_successor_gru"] = False

    k0_rally_rec = train_one_skill_v7("k0_basic_rally", c_k0_rally, INIT_BACKBONE_CKPT, INIT_BACKBONE_CKPT, {}, [], K0_SKILL_NATIVE, 18001000, device, workers, run_dir, local_warmup_steps=16_000, use_bank=False)
    k0_peel_rec = train_one_skill_v7("k0_basic_peel", c_k0_peel, INIT_BACKBONE_CKPT, INIT_BACKBONE_CKPT, {}, [], K0_SKILL_NATIVE, 18002000, device, workers, run_dir, local_warmup_steps=10_000, use_bank=False)
    k0_init_steps = int(k0_rally_rec["total_native_steps"] + k0_peel_rec["total_native_steps"])

    k0_skills: Dict[str, Dict[str, Any]] = {
        "k0_basic_rally": dict(contract=c_k0_rally, primary_ckpt=k0_rally_rec["primary_ckpt"], support_ckpt=None),
        "k0_basic_peel": dict(contract=c_k0_peel, primary_ckpt=k0_peel_rec["primary_ckpt"], support_ckpt=None),
    }
    k0_succs: Dict[str, str] = {"succ_0_base": str(INIT_BACKBONE_CKPT)}

    # Mandatory P0 Zero-Train Identity Gate (0/60 action diffs!)
    id_p = run_dir / "stage0/p0_identity.json"
    if not id_p.exists():
        id_specs = {
            "id_rally": dict(contract=dict(c_k0_rally, skill_name="id_rally"), primary_ckpt=str(INIT_BACKBONE_CKPT), support_ckpt=None),
            "id_peel": dict(contract=dict(c_k0_peel, skill_name="id_peel"), primary_ckpt=str(INIT_BACKBONE_CKPT), support_ckpt=None),
        }
        id_rules = [default_rule_for_skill("id_rally", id_specs["id_rally"]["contract"]), default_rule_for_skill("id_peel", id_specs["id_peel"]["contract"])]
        vec = LedgerEnv(workers, run_dir / "native_p0_id", 18003000)
        try:
            e_bare = eval_v7_plan(vec, p_id, INIT_BACKBONE_CKPT, {}, [], "dev_eval")
            e_nest = eval_v7_plan(vec, p_id, INIT_BACKBONE_CKPT, id_specs, id_rules, "dev_eval")
        finally:
            vec.close()
        diffs = sum(a["planner_telemetry"]["actions_sha256"] != b["planner_telemetry"]["actions_sha256"] for a, b in zip(e_bare["episodes"], e_nest["episodes"]))
        save_json(id_p, dict(diffs=int(diffs), bare_wins=e_bare["wins"], nest_wins=e_nest["wins"]))
        print(f"[V7 STAGE 0 IDENTITY GATE] diffs={diffs}/60 (wins={e_bare['wins']}/60)", flush=True)
        require(diffs == 0, f"P0 identity gate failed: {diffs}/60 diffs")

    # Evaluate K0 baseline components on dev_explore_150 & dev_confirm_150
    s0_dir = run_dir / "stage0/evals"
    s0_dir.mkdir(parents=True, exist_ok=True)
    k0_probe_plans = {
        "k0_base": [],
        "k0_rally_only": [default_rule_for_skill("k0_basic_rally", c_k0_rally)],
        "k0_peel_only": [default_rule_for_skill("k0_basic_peel", c_k0_peel)],
        "k0_both": [default_rule_for_skill("k0_basic_rally", c_k0_rally), default_rule_for_skill("k0_basic_peel", c_k0_peel)],
    }
    miss0 = [(pk, pnl, nm) for pk, pnl in (("exp", p_exp), ("conf", p_conf)) for nm in k0_probe_plans if not (s0_dir / f"{pk}_{nm}.json").exists()]
    if miss0:
        vec = LedgerEnv(workers, run_dir / "native_s0_eval", 18004000)
        try:
            for pk, pnl, nm in miss0:
                d = eval_v7_plan(vec, pnl, INIT_BACKBONE_CKPT, k0_skills, k0_probe_plans[nm], "dev_eval")
                save_json(s0_dir / f"{pk}_{nm}.json", d)
                print(f"[V7 K0 {pk}] {nm:16s}: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
        finally:
            vec.close()

    k0_exp = {nm: read(s0_dir / f"exp_{nm}.json") for nm in k0_probe_plans}
    k0_conf = {nm: read(s0_dir / f"conf_{nm}.json") for nm in k0_probe_plans}
    k0_cards = {
        "k0_basic_rally": build_strict_capability_card(k0_exp["k0_base"], k0_exp["k0_rally_only"], "k0_basic_rally", "opening_pre", "spread_balanced", target_cells=["spread_balanced"]),
        "k0_basic_peel": build_strict_capability_card(k0_exp["k0_base"], k0_exp["k0_peel_only"], "k0_basic_peel", "cross_role_parallel", "balanced", target_cells=["compact_balanced", "spread_balanced"]),
    }

    # =====================================================================
    # GROUP 1: Planning-Only (0 new RL steps, 4 iterative `4-Neon-High` planning rounds over frozen K0!)
    # =====================================================================
    po_plan = dict(plan_name="k0_base", successor_id="succ_0_base", rules=[])
    po_exp = k0_exp["k0_base"]
    po_conf = k0_conf["k0_base"]
    po_lib_exp = dict(k0_exp)
    for it in range(1, N_ROUNDS + 1):
        po_plan, po_exp, po_conf, _ = llm_replan_and_confirm(
            f"planonly_r{it}",
            po_plan,
            po_exp,
            po_conf,
            k0_skills,
            k0_succs,
            po_lib_exp,
            k0_cards,
            p_exp,
            p_conf,
            workers,
            run_dir,
            18100000 + it * 1000,
        )
        po_lib_exp[f"po_r{it}"] = po_exp

    # =====================================================================
    # GROUP 2 (Exploration-Only) & GROUP 3 (Decoupled): SHARED 1.0M Autonomous 4-Round Library!
    # =====================================================================
    auto_skills = dict(k0_skills)
    auto_succs = dict(k0_succs)
    auto_cur_succ = "succ_0_base"
    auto_cur_rules: List[Dict[str, Any]] = []
    auto_cur_exp = k0_exp["k0_base"]
    auto_cur_conf = k0_conf["k0_base"]
    auto_lib_exp = dict(k0_exp)
    auto_cards = dict(k0_cards)
    auto_total_rl_steps = 0

    for r in range(1, N_ROUNDS + 1):
        ctr = autonomous_qd_next_contract(r, auto_cur_exp)
        sid = ctr["skill_name"]
        save_json(run_dir / f"decisions/auto_contract_r{r}.json", ctr)
        srec = train_one_skill_v7(
            f"auto_r{r}",
            ctr,
            Path(auto_succs[auto_cur_succ]),
            Path(auto_succs[auto_cur_succ]),
            auto_skills,
            auto_cur_rules,
            ROUND_SKILL_NATIVE,
            18200000 + r * 10000,
            device,
            workers,
            run_dir,
        )
        auto_total_rl_steps += int(srec["total_native_steps"])
        auto_skills[sid] = dict(contract=ctr, primary_ckpt=srec["primary_ckpt"], support_ckpt=srec["support_ckpt"])
        r_def = default_rule_for_skill(sid, ctr)
        # Non-LLM probe of the newly explored autonomous skill on dev_explore & dev_confirm
        ev_r_exp_p = run_dir / f"auto_evals/r{r}_skill_exp.json"
        ev_r_conf_p = run_dir / f"auto_evals/r{r}_skill_conf.json"
        if not (ev_r_exp_p.exists() and ev_r_conf_p.exists()):
            vec = LedgerEnv(workers, run_dir / f"native_auto_probe_r{r}", 18205000 + r * 100)
            try:
                save_json(ev_r_exp_p, eval_v7_plan(vec, p_exp, Path(auto_succs[auto_cur_succ]), auto_skills, [r_def, *auto_cur_rules], "dev_eval"))
                save_json(ev_r_conf_p, eval_v7_plan(vec, p_conf, Path(auto_succs[auto_cur_succ]), auto_skills, [r_def, *auto_cur_rules], "dev_eval"))
            finally:
                vec.close()
        e_sk_exp = read(ev_r_exp_p)
        e_sk_conf = read(ev_r_conf_p)
        auto_lib_exp[sid] = e_sk_exp
        auto_cards[sid] = build_strict_capability_card(auto_cur_exp, e_sk_exp, sid, ctr["skill_class"], ctr["target_scope"])

        # Non-LLM autonomous archive update: include skill if non-negative on dev_confirm
        if compare(e_sk_conf["outcomes"], auto_cur_conf["outcomes"])["net"] >= 0:
            auto_cur_rules = [r_def, *auto_cur_rules]

        # Handover-aligned combat successor co-adaptation (120K steps, 100% step utilization!)
        su_id = f"auto_succ_r{r}"
        su_rec = train_successor_stage_v7(
            su_id,
            Path(auto_succs[auto_cur_succ]),
            auto_skills,
            auto_cur_rules,
            ROUND_SUCC_NATIVE,
            18250000 + r * 10000,
            device,
            workers,
            run_dir,
        )
        auto_total_rl_steps += int(su_rec["total_native_steps"])
        auto_succs[su_id] = su_rec["ckpt"]
        auto_cur_succ = su_id

        # Evaluate updated autonomous successor (both bare & with active autonomous skills!)
        ev_su_bare_p = run_dir / f"auto_evals/r{r}_succ_bare_exp.json"
        ev_su_exp_p = run_dir / f"auto_evals/r{r}_succ_exp.json"
        ev_su_conf_p = run_dir / f"auto_evals/r{r}_succ_conf.json"
        if not (ev_su_bare_p.exists() and ev_su_exp_p.exists() and ev_su_conf_p.exists()):
            vec = LedgerEnv(workers, run_dir / f"native_auto_succ_eval_r{r}", 18260000 + r * 100)
            try:
                save_json(ev_su_bare_p, eval_v7_plan(vec, p_exp, Path(auto_succs[su_id]), auto_skills, [], "dev_eval"))
                save_json(ev_su_exp_p, eval_v7_plan(vec, p_exp, Path(auto_succs[su_id]), auto_skills, auto_cur_rules, "dev_eval"))
                save_json(ev_su_conf_p, eval_v7_plan(vec, p_conf, Path(auto_succs[su_id]), auto_skills, auto_cur_rules, "dev_eval"))
            finally:
                vec.close()
        auto_lib_exp[f"{su_id}_bare"] = read(ev_su_bare_p)
        auto_cur_exp = read(ev_su_exp_p)
        auto_cur_conf = read(ev_su_conf_p)
        auto_lib_exp[f"{su_id}_stack"] = auto_cur_exp
        print(f"[V7 AUTO R{r}] cum_steps={auto_total_rl_steps:,} | exp={auto_cur_exp['wins']}/150 | conf={auto_cur_conf['wins']}/150", flush=True)

    # Probe every skill individually on top of final autonomous successor `auto_succ_r4` for fair Exploration-Only & Decoupled cards!
    final_auto_succ = auto_cur_succ
    auto_final_base_exp = read(run_dir / f"auto_evals/r{N_ROUNDS}_succ_bare_exp.json")
    auto_final_base_conf_p = run_dir / "auto_evals/final_succ_bare_conf.json"
    if not auto_final_base_conf_p.exists():
        vec = LedgerEnv(workers, run_dir / "native_auto_final_bare", 18290000)
        try:
            save_json(auto_final_base_conf_p, eval_v7_plan(vec, p_conf, Path(auto_succs[final_auto_succ]), auto_skills, [], "dev_eval"))
        finally:
            vec.close()
    auto_final_base_conf = read(auto_final_base_conf_p)

    auto_single_exp: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    auto_final_cards: Dict[str, Dict[str, Any]] = {}
    miss_as = [sid for sid in auto_skills if not (run_dir / f"auto_evals/final_single_{sid}.json").exists()]
    if miss_as:
        vec = LedgerEnv(workers, run_dir / "native_auto_final_singles", 18291000)
        try:
            for sid in miss_as:
                r1 = default_rule_for_skill(sid, auto_skills[sid]["contract"])
                save_json(run_dir / f"auto_evals/final_single_{sid}.json", eval_v7_plan(vec, p_exp, Path(auto_succs[final_auto_succ]), auto_skills, [r1], "dev_eval"))
        finally:
            vec.close()
    for sid in auto_skills:
        ev_s = read(run_dir / f"auto_evals/final_single_{sid}.json")
        auto_single_exp[sid] = (ev_s, default_rule_for_skill(sid, auto_skills[sid]["contract"]))
        auto_lib_exp[f"final_{sid}"] = ev_s
        auto_final_cards[sid] = build_strict_capability_card(
            auto_final_base_exp, ev_s, sid, auto_skills[sid]["contract"]["skill_class"], auto_skills[sid]["contract"]["target_scope"]
        )

    # GROUP 2 Final Plan: Non-LLM Statistical Context Selector over shared autonomous library (gated on dev_confirm!)
    stat_raw = statistical_context_selector(auto_final_base_exp, auto_single_exp, min_bucket_n=8, shrinkage_prior=4.0, min_shrunk_net=0.03)
    stat_cand_plan = dict(plan_name="exploration_only_stat", successor_id=final_auto_succ, rules=sanitize_rules(stat_raw["rules"], auto_skills))
    stat_conf_p = run_dir / "auto_evals/exploration_only_stat_conf.json"
    if not stat_conf_p.exists():
        vec = LedgerEnv(workers, run_dir / "native_expl_stat_conf", 18292000)
        try:
            save_json(stat_conf_p, eval_v7_plan(vec, p_conf, Path(auto_succs[final_auto_succ]), auto_skills, stat_cand_plan["rules"], "dev_eval"))
        finally:
            vec.close()
    stat_conf_ev = read(stat_conf_p)
    if compare(stat_conf_ev["outcomes"], auto_final_base_conf["outcomes"])["net"] >= 0:
        expl_only_plan = stat_cand_plan
    else:
        expl_only_plan = dict(plan_name="exploration_only_base_succ", successor_id=final_auto_succ, rules=[])
    save_json(run_dir / "decisions/exploration_only_plan.json", expl_only_plan)

    # GROUP 3 (Decoupled): Exact same shared 1.0M library + 4 iterative `4-Neon-High` planning rounds!
    dec_plan = dict(plan_name="decoupled_init_bare", successor_id=final_auto_succ, rules=[])
    dec_exp = auto_final_base_exp
    dec_conf = auto_final_base_conf
    dec_lib_exp = dict(auto_lib_exp)
    for it in range(1, N_ROUNDS + 1):
        dec_plan, dec_exp, dec_conf, _ = llm_replan_and_confirm(
            f"decoupled_r{it}",
            dec_plan,
            dec_exp,
            dec_conf,
            auto_skills,
            auto_succs,
            dec_lib_exp,
            auto_final_cards,
            p_exp,
            p_conf,
            workers,
            run_dir,
            18300000 + it * 1000,
        )
        dec_lib_exp[f"dec_r{it}"] = dec_exp

    # =====================================================================
    # GROUP 4: BiCoSkill V7 Full Bidirectional Co-Evolution (1.0M = 4 x 250K!)
    # =====================================================================
    coev_skills = dict(k0_skills)
    coev_succs = dict(k0_succs)
    coev_plan = dict(plan_name="k0_base", successor_id="succ_0_base", rules=[])
    coev_exp = k0_exp["k0_base"]
    coev_conf = k0_conf["k0_base"]
    coev_lib_exp = dict(k0_exp)
    coev_cards = dict(k0_cards)
    coev_learned_sids: List[str] = []
    coev_total_rl_steps = 0

    for r in range(1, N_ROUNDS + 1):
        # Step 1: Active-Plan 3-Way Diagnosis -> `gemini-4-neon-high` Downward Demand D_r!
        ctr = llm_propose_demand_v7(f"coev_r{r}", coev_plan, coev_exp, coev_lib_exp, coev_cards, coev_skills, run_dir)
        sid = f"coev_r{r}_{ctr['skill_name']}"[:42]
        ctr = dict(ctr, skill_name=sid)
        coev_learned_sids.append(sid)

        # Step 2: Faithful Lower Skill Acquisition (130K steps incl. bank scan + local mastery + team Delta-V!)
        cur_succ_ckpt = Path(coev_succs[coev_plan["successor_id"]])
        srec = train_one_skill_v7(
            f"coev_r{r}",
            ctr,
            cur_succ_ckpt,
            cur_succ_ckpt,
            coev_skills,
            coev_plan["rules"],
            ROUND_SKILL_NATIVE,
            18400000 + r * 10000,
            device,
            workers,
            run_dir,
        )
        coev_total_rl_steps += int(srec["total_native_steps"])
        coev_skills[sid] = dict(contract=ctr, primary_ckpt=srec["primary_ckpt"], support_ckpt=srec["support_ckpt"])

        # Step 3: Evaluate new skill on `dev_explore_150` -> Strict Grounded Capability Card!
        r_def = default_rule_for_skill(sid, ctr)
        ev_c_exp_p = run_dir / f"coev_evals/r{r}_skill_probe_exp.json"
        if not ev_c_exp_p.exists():
            vec = LedgerEnv(workers, run_dir / f"native_coev_probe_r{r}", 18405000 + r * 100)
            try:
                save_json(ev_c_exp_p, eval_v7_plan(vec, p_exp, cur_succ_ckpt, coev_skills, [r_def, *coev_plan["rules"]], "dev_eval"))
            finally:
                vec.close()
        e_new_exp = read(ev_c_exp_p)
        coev_lib_exp[sid] = e_new_exp
        coev_cards[sid] = build_strict_capability_card(coev_exp, e_new_exp, sid, ctr["skill_class"], ctr["target_scope"])

        # Step 4: MANDATORY Post-Skill `gemini-4-neon-high` Upward Replanning (P_{r-1} -> P_r)!
        coev_plan, coev_exp, coev_conf, _ = llm_replan_and_confirm(
            f"coev_r{r}",
            coev_plan,
            coev_exp,
            coev_conf,
            coev_skills,
            coev_succs,
            coev_lib_exp,
            coev_cards,
            p_exp,
            p_conf,
            workers,
            run_dir,
            18410000 + r * 1000,
        )
        coev_lib_exp[f"coev_replan_r{r}"] = coev_exp

        # Step 5: Handover-Aligned Combat Successor Co-Adaptation LIVE under reorganized plan P_r (120K steps)!
        su_id = f"coev_succ_r{r}"
        su_rec = train_successor_stage_v7(
            su_id,
            Path(coev_succs[coev_plan["successor_id"]]),
            coev_skills,
            coev_plan["rules"],
            ROUND_SUCC_NATIVE,
            18450000 + r * 10000,
            device,
            workers,
            run_dir,
        )
        coev_total_rl_steps += int(su_rec["total_native_steps"])
        coev_succs[su_id] = su_rec["ckpt"]

        # Confirm co-adapted successor on `dev_confirm_150` (keep best version-retained successor!)
        ev_su_exp_p = run_dir / f"coev_evals/r{r}_succ_exp.json"
        ev_su_conf_p = run_dir / f"coev_evals/r{r}_succ_conf.json"
        if not (ev_su_exp_p.exists() and ev_su_conf_p.exists()):
            vec = LedgerEnv(workers, run_dir / f"native_coev_succ_eval_r{r}", 18460000 + r * 100)
            try:
                save_json(ev_su_exp_p, eval_v7_plan(vec, p_exp, Path(coev_succs[su_id]), coev_skills, coev_plan["rules"], "dev_eval"))
                save_json(ev_su_conf_p, eval_v7_plan(vec, p_conf, Path(coev_succs[su_id]), coev_skills, coev_plan["rules"], "dev_eval"))
            finally:
                vec.close()
        su_exp = read(ev_su_exp_p)
        su_conf = read(ev_su_conf_p)
        coev_lib_exp[f"{su_id}_with_plan"] = su_exp
        if compare(su_conf["outcomes"], coev_conf["outcomes"])["net"] >= 0:
            coev_plan = dict(coev_plan, successor_id=su_id)
            coev_exp = su_exp
            coev_conf = su_conf
        print(f"[V7 BICOSKILL R{r}] cum_steps={coev_total_rl_steps:,} | succ={coev_plan['successor_id']} | rules={len(coev_plan['rules'])} | exp={coev_exp['wins']}/150 | conf={coev_conf['wins']}/150", flush=True)

    # Zero-extra-training causal ablations on BiCoSkill's learned library:
    #   - `bicoskill_no_replan`: attaches BiCoSkill's 4 learned skills with coarse default rules (no post-skill replan!)
    #   - `bicoskill_succ_only`: BiCoSkill's final co-adapted successor with skills disabled (`rules=[]`)
    no_replan_rules = [default_rule_for_skill(sid, coev_skills[sid]["contract"]) for sid in coev_learned_sids]
    coev_no_replan_plan = dict(plan_name="bicoskill_no_replan", successor_id=coev_plan["successor_id"], rules=no_replan_rules)
    coev_succ_only_plan = dict(plan_name="bicoskill_succ_only", successor_id=coev_plan["successor_id"], rules=[])

    # =====================================================================
    # STAGE 4: External Monolithic PPO Baselines (`GEN-EQ` & `GEN-Scoped`, matching `K0 + 1.0M`!)
    # =====================================================================
    gen_budget = k0_init_steps + max(auto_total_rl_steps, coev_total_rl_steps)
    gen_rec = train_monolithic_gen("gen_eq_1m", gen_budget, 18500000, device, workers, run_dir)

    # =====================================================================
    # STAGE 5: Freeze `test_lock.json` & Sealed 4-Panel Blind Evaluation!
    # =====================================================================
    all_skills = {**auto_skills, **coev_skills}
    all_succs = {**auto_succs, **coev_succs}

    lock_p = run_dir / "test_lock.json"
    lock_obj = dict(
        init_backbone_sha=sha(INIT_BACKBONE_CKPT),
        model=MODEL,
        rl_budgets=dict(
            k0_init=k0_init_steps,
            exploration_and_decoupled=auto_total_rl_steps,
            bicoskill_v7=coev_total_rl_steps,
            gen_eq_1m=int(gen_rec["total_steps"]),
        ),
        plans=dict(
            k0_base=dict(kind="rules", backbone=str(INIT_BACKBONE_CKPT), rules=[]),
            planning_only=dict(kind="rules", backbone=all_succs[po_plan["successor_id"]], rules=po_plan["rules"]),
            exploration_only=dict(kind="rules", backbone=all_succs[expl_only_plan["successor_id"]], rules=expl_only_plan["rules"]),
            decoupled=dict(kind="rules", backbone=all_succs[dec_plan["successor_id"]], rules=dec_plan["rules"]),
            bicoskill_no_replan=dict(kind="rules", backbone=all_succs[coev_no_replan_plan["successor_id"]], rules=coev_no_replan_plan["rules"]),
            bicoskill_succ_only=dict(kind="rules", backbone=all_succs[coev_succ_only_plan["successor_id"]], rules=[]),
            bicoskill_v7_full=dict(kind="rules", backbone=all_succs[coev_plan["successor_id"]], rules=coev_plan["rules"]),
            gen_eq_1m=dict(kind="rules", backbone=gen_rec["ckpt"], rules=[]),
            gen_scoped_1m=dict(kind="scoped_gen", backbone=str(INIT_BACKBONE_CKPT), gen_ckpt=gen_rec["ckpt"], scoped_cells=["compact_balanced", "spread_balanced"]),
        ),
        panels=read(run_dir / "protocol.json")["panels"],
    )
    if not lock_p.exists():
        save_json(lock_p, lock_obj)
    lock = read(lock_p)
    lock_sha = sha(lock_p)

    seen: Dict[str, str] = {}
    src_map: Dict[str, str] = {}
    for k in sorted(lock["plans"].keys()):
        sg = digest(lock["plans"][k])
        src_map[k] = seen.setdefault(sg, k)
    unique_labels = sorted(set(src_map.values()))

    def _run_spec(vec_env, panel, spec: Dict[str, Any], is_ledger: bool) -> Dict[str, Any]:
        if spec["kind"] == "scoped_gen":
            runner = ScopedGeneralRunner(
                load_v41(Path(spec["backbone"]), CPU),
                load_v41(Path(spec["gen_ckpt"]), CPU),
                spec["scoped_cells"],
                vec_env.n_envs,
                CPU,
            )
            d = vec_env.evaluate_panel(panel, runner, column="test_eval") if is_ledger else vec_env.evaluate_panel(panel, runner, deterministic=True, strict_restart=True)
            assert_paired(d, d)
            return d
        bb = load_v41(Path(spec["backbone"]), CPU)
        reg = load_registry(all_skills, [r["skill_id"] for r in spec["rules"]], CPU)
        coord = ContextSkillCoordinatorV7(bb, reg, spec["rules"], vec_env.n_envs, CPU, race="protoss", history_mode="inherit")
        d = vec_env.evaluate_panel(panel, coord, column="test_eval") if is_ledger else vec_env.evaluate_panel(panel, coord, deterministic=True, strict_restart=True)
        assert_paired(d, d)
        return d

    blind_dir = run_dir / "blind"
    blind_dir.mkdir(exist_ok=True)
    vec5 = LedgerEnv(workers, run_dir / "native_blind_5v5", 18600000)
    try:
        for pkey in ("blind_300", "ood_roster_150", "ood_surrounded_150"):
            panel = validate_panel(read(run_dir / "panels" / f"{pkey}.json"))
            pout = blind_dir / pkey
            pout.mkdir(exist_ok=True)
            for lbl in unique_labels:
                fp = pout / f"{lbl}.json"
                if fp.exists():
                    continue
                d = _run_spec(vec5, panel, lock["plans"][lbl], is_ledger=True)
                d["lock_sha256"] = lock_sha
                save_json(fp, d)
                print(f"[V7 {pkey}] {lbl:20s}: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
        save_json(run_dir / "native_blind_5v5/steps.json", vec5.counts())
    finally:
        vec5.close()

    p6 = validate_panel(read(run_dir / "panels/blind_6v6_150.json"))
    p6out = blind_dir / "blind_6v6_150"
    p6out.mkdir(exist_ok=True)
    w6 = min(12, workers)
    vec6 = SubprocSMACVecEnv(n_envs=w6, race="protoss", regime="in_dist", n_units=6, base_seed=18650000)
    try:
        for lbl in unique_labels:
            fp = p6out / f"{lbl}.json"
            if fp.exists():
                continue
            d = _run_spec(vec6, p6, lock["plans"][lbl], is_ledger=False)
            d["lock_sha256"] = lock_sha
            save_json(fp, d)
            print(f"[V7 blind_6v6_150] {lbl:20s}: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
    finally:
        vec6.close()

    return render_report_v7(run_dir, src_map)


def render_report_v7(run_dir: Path, src_map: Dict[str, str]) -> Dict[str, Any]:
    lock = read(run_dir / "test_lock.json")
    blind_dir = run_dir / "blind"
    d300 = {k: read(blind_dir / "blind_300" / f"{v}.json") for k, v in src_map.items()}
    for k in d300:
        assert_paired(d300["k0_base"], d300[k])

    core_pairs = [
        ("bicoskill_v7_full", "decoupled"),           # ④ vs ③: CORE BIDIRECTIONAL CO-EVOLUTION PROOF!
        ("decoupled", "planning_only"),               # ③ vs ①: RL skill exploration breaks K0 ceiling
        ("decoupled", "exploration_only"),            # ③ vs ②: 4-Neon-High planning vs stat selector on identical library
        ("bicoskill_v7_full", "planning_only"),       # ④ vs ①: Demand-driven skill expansion
        ("bicoskill_v7_full", "exploration_only"),    # ④ vs ②: Upper planning + downward guidance
        ("bicoskill_v7_full", "bicoskill_no_replan"), # ④ vs One-Way Downward: post-skill replanning gain!
        ("bicoskill_v7_full", "bicoskill_succ_only"), # ④ vs Co-adapted successor alone: active skill-stack gain!
        ("bicoskill_v7_full", "gen_eq_1m"),           # ④ vs External Monolithic 1M PPO
        ("bicoskill_v7_full", "gen_scoped_1m"),       # ④ vs External Same-Scope 1M PPO
    ]
    tests = {f"{a}_vs_{b}": compare(d300[a]["outcomes"], d300[b]["outcomes"]) for a, b in core_pairs}
    holm_p = holm({k: tests[k]["p"] for k in ("bicoskill_v7_full_vs_decoupled", "decoupled_vs_planning_only", "decoupled_vs_exploration_only", "bicoskill_v7_full_vs_planning_only", "bicoskill_v7_full_vs_exploration_only")})

    b = lock["rl_budgets"]
    L = ["# BiCoSkill V7（1.0M 步严格四组核心消融 + 外部基线）封存盲测报告\n"]
    L.append(f"- **运行目录**：`{run_dir}`；**顶层模型**：`{MODEL}`；**起点主干**：`cb_v1`（共享 `K0` 含 `k0_basic_rally` + `k0_basic_peel`）")
    L.append(f"- **严格 RL 原生步预算**：`K0_init={b['k0_init']:,}`，`Exploration-Only / Decoupled={b['exploration_and_decoupled']:,}`，`BiCoSkill_V7={b['bicoskill_v7']:,}`，`GEN-EQ_1M={b['gen_eq_1m']:,}`\n")

    L.append("## 1. 封存四面板主表（`blind_300` + `ood_roster_150` + 真 `ood_surrounded_150` + 零样本 `6v6_150`）")
    L.append("| 方法 | 规则数 | `blind_300` (5v5) | `ood_roster_150` | `ood_surrounded_150` | `blind_6v6_150` |")
    L.append("|---|---:|---|---|---|---|")
    order = (
        "k0_base",
        "planning_only",
        "exploration_only",
        "decoupled",
        "bicoskill_no_replan",
        "bicoskill_succ_only",
        "bicoskill_v7_full",
        "gen_eq_1m",
        "gen_scoped_1m",
    )
    for k in order:
        e3 = d300[k]
        lo, hi = wilson_ci(e3["wins"], e3["n"])
        nr = len(lock["plans"][k].get("rules", [])) if lock["plans"][k]["kind"] == "rules" else 1
        dr = read(blind_dir / "ood_roster_150" / f"{src_map[k]}.json")
        ds = read(blind_dir / "ood_surrounded_150" / f"{src_map[k]}.json")
        d6 = read(blind_dir / "blind_6v6_150" / f"{src_map[k]}.json")
        L.append(
            f"| `{k}` | {nr} | **{e3['wins']}/{e3['n']} ({e3['win_rate']*100:.1f}%)** [{lo*100:.1f}–{hi*100:.1f}%] | "
            f"{dr['wins']}/{dr['n']} ({dr['win_rate']*100:.1f}%) | {ds['wins']}/{ds['n']} ({ds['win_rate']*100:.1f}%) | "
            f"{d6['wins']}/{d6['n']} ({d6['win_rate']*100:.1f}%) |"
        )

    L.append("\n## 2. 论文核心六大配对检验（`blind_300`）")
    L.append("| 对比 | 净胜（救回/丢掉） | 差值 (pp) | 95% CI (pp) | 双侧 $p$ | Holm-5 $p$ |")
    L.append("|---|---:|---:|---|---:|---:|")
    for k, t in tests.items():
        hp = f"{holm_p[k]:.5g}" if k in holm_p else "—"
        L.append(f"| `{k}` | `{t['net']:+d}` (`+{t['saved']}/−{t['lost']}`) | **{t['pp']:+.2f}** | [{t['paired_ci95_pp'][0]:+.2f}, {t['paired_ci95_pp'][1]:+.2f}] | {t['p']:.5g} | {hp} |")

    (run_dir / "V7_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    summary = dict(tests=tests, holm=holm_p, blind_300={k: dict(wins=d300[k]["wins"], n=d300[k]["n"]) for k in d300}, source=src_map)
    save_json(run_dir / "v7_results.json", summary)
    print(f"[V7 REPORT] Written to {run_dir / 'V7_REPORT.md'}", flush=True)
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
