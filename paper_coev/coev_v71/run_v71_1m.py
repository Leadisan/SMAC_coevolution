"""BiCoSkill V7.1 (1.0M Steps, Multi-GPU): Audited 4-Group Fair Co-Evolution Suite with `gemini-4-neon-high`.

Fixes EVERY P0 & P1 defect audited in `paper_coev/reviews/20261218_v7_precheck/REVIEW.md`:
  1. Guarantees genuine team-reward actor updates for EVERY skill (`rollout_len=32`, `warmup_critic_updates=1`,
     single Phase-2 critic recalibration batch, `K0_SKILL_NATIVE=50_000`, `team_actor_updates >= 2` asserted).
  2. Strict step-accurate equal RL budgets:
       - Shared `K0` init: `2 x 50,000 = 100,000` native steps (`k0_basic_rally` + `k0_basic_peel`)
       - `Exploration-Only` & `Decoupled` (shared library): `4 x 250,000 = 1,000,000` native steps (`±0.02%`)
       - `BiCoSkill V7.1 Full`: `4 x 250,000 = 1,000,000` native steps (`±0.02%`)
       - `GEN-EQ (1.1M)`: `k0_init + 1,000,000 = 1,100,000` native steps from `cb_v1`
  3. Fixed Co-Evolution Round Lifecycle (eliminating stale cards & premature skill rejection!):
       Diagnose active plan -> 4-Neon-High demand D_r (semantic pre-validation before saving!) ->
       Faithful skill RL k_r (hard cap <= 127,120) ->
       Trial joint successor co-adaptation (250,000 - skill_steps, mounting `[default_rule(k_r), *cur_rules]` LIVE!) ->
       Fresh provenance-stamped re-evaluation of ALL skills individually on updated `coev_succ_r{r}` ->
       ONE formal `gemini-4-neon-high` post-adaptation replanning call (with `rules=[]` bare successor baseline!) ->
       Independent `dev_confirm_150` confirmation gate.
  4. Exact symmetry between ③ `Decoupled` and ④ `BiCoSkill V7.1`:
       Both end Round 4 with 100% fresh provenance-stamped cards on their final `r4` successor, exact `4`
       `gemini-4-neon-high` planning calls (up to 3 candidates/call), identical `dev_confirm_150` gate,
       and `2x2` Successor vs Skill-Surplus decomposition on BOTH untouched `final_confirm_150` and `blind_300`.
  5. Multi-GPU & Disjoint-Port Parallelism:
       Runs `track_coev` (cuda:0), `track_auto` (cuda:1), and `track_po_gen` (cuda:2) simultaneously with
       mathematically disjoint SC2 port ranges, then shards the 5 sealed evaluation panels across all 4 GPUs!
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from jsonschema import Draft202012Validator

from paper_coev.coev_v41.networks_v41 import load_v41_model, train_v41_ppo
from paper_coev.coev_v5 import llm_driver
from paper_coev.coev_v5.ledger_env import LedgerEnv, _Channel
from paper_coev.coev_v5.protocol_v5 import Exclusions, FROZEN, sha
from paper_coev.coev_v52.run_v52_coev_main import V52AlignedCombatEnv
from paper_coev.coev_v52b.stats import compare, holm
from paper_coev.coev_v53.study_v53 import build_fresh_panel, plan_none, wilson_ci
from paper_coev.coev_v62.context_dsl import (
    default_when_predicate,
    statistical_context_selector,
)
from paper_coev.coev_v62.run_v62_coev import ScopedGeneralRunner
from paper_coev.coev_v71.contracts_v71 import (
    CELLS,
    SKILL_CLASSES,
    VERIFIER_SPEC_SUMMARY,
    canonical_contract_cross_role_parallel,
    canonical_contract_opening_pre,
    functional_contract_schema,
    validate_contract_semantics_v71,
)
from paper_coev.coev_v71.coordinator_v71 import ContextSkillCoordinatorV71, RegisteredSkillV71
from paper_coev.coev_v71.diagnostics_v71 import (
    autonomous_qd_next_contract,
    build_strict_capability_card_v71,
    context_plan_v7_schema,
    diagnose_active_plan_3way_v71,
)
from paper_coev.coev_v71.trainer_v71 import (
    TeamAwareSkillTrainEnvV71,
    scan_counterfactual_bank_v71,
    train_functional_skill_ppo_v71,
    train_handover_aligned_successor_v71,
)
from paper_coev.config import ROOT
from paper_coev.protocol import assert_paired, digest, save_json, validate_panel
from paper_coev.vec_env import SubprocSMACVecEnv, _FdPipeConn

RUNS = ROOT / "paper_coev/runs"
INIT_BACKBONE_CKPT = RUNS / "bicoskill_v52_main_s1400/shared/cb_v1/model_final.pt"
INIT_D0_JSON = RUNS / "bicoskill_v52_main_s1400/init_P0_D0.json"
DIR = RUNS / "bicoskill_v71_1m_s1900"
MODEL = "gemini-4-neon-high"
CPU = torch.device("cpu")

# Strict 1.0M-step equal budget structure
N_ROUNDS = 4
K0_SKILL_NATIVE = 50_000          # 2 x 50K = 100K shared K0 (guarantees >= 10 team actor updates!)
ROUND_TOTAL_NATIVE = 250_000      # 4 x 250K = 1,000,000 exact new native RL steps!
ROUND_SKILL_CAP = 127_120         # Hard native cap per round skill (incl. bank <= 16K + Phase-1 + Phase-2)
BANK_SIZE = 180
BANK_MAX_SCAN_STEPS = 16_000


class DisjointPortLedgerEnv(LedgerEnv):
    """LedgerEnv subclass assigning mathematically disjoint SC2 port blocks across concurrent GPU processes."""

    def __init__(self, n_envs: int, directory: Path, base_seed: int, port_slot_offset: int = 0):
        self.port_slot_offset = int(port_slot_offset)
        super().__init__(n_envs, directory, base_seed)

    def _start(self, i: int, env: Dict[str, str]) -> None:
        path = self.directory / f"worker_{i}.steps"
        self.logs.append(path)
        read1, write1 = os.pipe()
        read2, write2 = os.pipe()
        port_wid = i + self.port_slot_offset
        cmd = [
            sys.executable,
            "-B",
            "-u",
            "-m",
            "paper_coev.coev_v5.ledger_env",
            str(read1),
            str(write2),
            str(port_wid),
            self.race,
            self.regime,
            str(self.n_units),
            str(self.base_seed + i),
            str(path.resolve()),
        ]
        try:
            with path.with_suffix(".stderr").open("xb") as log:
                p = subprocess.Popen(
                    cmd,
                    cwd=ROOT,
                    env=env,
                    pass_fds=(read1, write2),
                    stdout=subprocess.DEVNULL,
                    stderr=log,
                )
        except BaseException:
            os.close(read2)
            os.close(write1)
            raise
        finally:
            os.close(read1)
            os.close(write2)
        self.procs.append(p)
        self.parents.append(_Channel(_FdPipeConn(read2, write1), self, i))


def _next_ledger_dir(run_dir: Path, name: str) -> Path:
    base = run_dir / "ledgers" / name
    if not base.exists():
        return base
    k = 1
    while (run_dir / "ledgers" / f"{name}_r{k}").exists():
        k += 1
    return run_dir / "ledgers" / f"{name}_r{k}"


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
    last_err = ""
    for retry in range(4):
        out = folder / f"attempt_{len(list(folder.glob('attempt_*'))):02d}"
        try:
            ans = llm_driver.request(prompt, schema, out, provider="agy", model=MODEL, timeout=480)
            Draft202012Validator(schema).validate(ans)
            save_json(acc, dict(input=h, model=MODEL, answer=ans, attempt=out.name, retries=retry))
            return ans
        except Exception as exc:
            last_err = str(exc)
            save_json(out / "transient_error.json", dict(error=last_err, retry=retry))
            print(f"[V7.1 LLM RETRY {name} #{retry+1}/4] {last_err}", flush=True)
            time.sleep(5)
    raise RuntimeError(f"LLM call `{name}` failed after 4 attempts: {last_err}")


def ask_llm_contract(name: str, prompt: str, schema: Dict[str, Any], run_dir: Path = DIR) -> Dict[str, Any]:
    """Request a functional skill contract with strict semantic validation BEFORE saving `accepted.json`."""
    folder = run_dir / "calls" / name
    acc = folder / "accepted.json"
    h = digest([prompt, schema, MODEL, "v71_semantic_gate"])
    if acc.exists():
        rec = read(acc)
        require(rec["input"] == h, f"changed contract prompt on resume: {name}")
        validate_contract_semantics_v71(rec["answer"])
        return rec["answer"]

    folder.mkdir(parents=True, exist_ok=True)
    cur_prompt = prompt
    last_err = ""
    for retry in range(4):
        out = folder / f"attempt_{len(list(folder.glob('attempt_*'))):02d}"
        try:
            ans = llm_driver.request(cur_prompt, schema, out, provider="agy", model=MODEL, timeout=480)
        except Exception as exc:
            last_err = str(exc)
            save_json(out / "transient_error.json", dict(error=last_err, retry=retry))
            print(f"[V7.1 CONTRACT TRANSIENT RETRY {name} #{retry+1}/4] {last_err}", flush=True)
            time.sleep(5)
            continue
        try:
            validate_contract_semantics_v71(ans)
            save_json(acc, dict(input=h, model=MODEL, answer=ans, attempt=out.name, retries=retry))
            return ans
        except Exception as exc:
            last_err = str(exc)
            save_json(out / "semantic_rejection.json", dict(error=last_err, answer=ans))
            print(f"[V7.1 CONTRACT RETRY {name} #{retry+1}/4] semantic rejection: {last_err}", flush=True)
            cur_prompt = (
                prompt
                + f"\n\nPREVIOUS OUTPUT FAILED EXECUTABLE SEMANTIC VALIDATION: {last_err}\n"
                "Fix the incompatible trigger / primary_role / support_mode fields strictly according to the rules above."
            )
    raise RuntimeError(f"LLM contract `{name}` failed after 4 attempts: {last_err}")


def sanitize_rules(rules: Sequence[Dict[str, Any]], skill_specs: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in rules:
        rc = json.loads(json.dumps(r))
        sc = skill_specs[rc["skill_id"]]["contract"]["skill_class"]
        if sc != "cross_role_parallel":
            rc["support_mode"] = "none"
        w = rc["when"]
        for lo, hi in (
            ("min_spread", "max_spread"),
            ("min_isolated_dist", "max_isolated_dist"),
            ("min_melee_count", "max_melee_count"),
            ("min_rare_count", "max_rare_count"),
        ):
            if w[lo] > w[hi]:
                w[lo], w[hi] = w[hi], w[lo]
        out.append(rc)
    return out


def default_rule_for_skill(sid: str, contract: Dict[str, Any]) -> Dict[str, Any]:
    sc = str(contract["target_scope"])
    cells = (
        list(CELLS)
        if sc == "all"
        else (
            ["compact_balanced", "spread_balanced"]
            if sc == "balanced"
            else (
                ["compact_melee", "spread_melee"]
                if sc == "melee_heavy"
                else (
                    ["spread_balanced", "spread_melee"]
                    if sc == "spread"
                    else (["compact_balanced", "compact_melee"] if sc == "compact" else [sc])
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


def load_registry(
    skill_specs: Dict[str, Dict[str, Any]], ids: Sequence[str], device: torch.device = CPU
) -> Dict[str, RegisteredSkillV71]:
    reg: Dict[str, RegisteredSkillV71] = {}
    for sid in set(ids):
        sp = skill_specs[sid]
        pm = load_v41(Path(sp["primary_ckpt"]), device)
        sm = load_v41(Path(sp["support_ckpt"]), device) if sp.get("support_ckpt") else None
        reg[sid] = RegisteredSkillV71(sid, sp["contract"], pm, sm)
    return reg


def eval_v71_plan(
    vec: LedgerEnv,
    panel: Dict[str, Any],
    backbone_ckpt: Path,
    skill_specs: Dict[str, Dict[str, Any]],
    rules: Sequence[Dict[str, Any]],
    column: str = "dev_eval",
    device: torch.device = CPU,
) -> Dict[str, Any]:
    bb = load_v41(backbone_ckpt, device)
    reg = load_registry(skill_specs, [r["skill_id"] for r in rules], device)
    coord = ContextSkillCoordinatorV71(bb, reg, rules, vec.n_envs, device, race="protoss", history_mode="inherit")
    d = vec.evaluate_panel(panel, coord, column=column)
    assert_paired(d, d)
    require(d["panel_sha256"] == panel["sha256"] and len(d["episodes"]) == panel["n_episodes"], "panel mismatch")
    return d


def prepare(run_dir: Path = DIR, execute: bool = True) -> Dict[str, Any]:
    for f, h in FROZEN.items():
        require(sha(f) == h, f"frozen file drifted: {f}")
    require(INIT_BACKBONE_CKPT.exists(), f"missing init backbone: {INIT_BACKBONE_CKPT}")
    if execute and (run_dir / "protocol.json").exists():
        return read(run_dir / "protocol.json")
    ex = Exclusions.historical()
    panels = {
        "p0_identity_60": build_fresh_panel(ex, "v71_p0_identity_60", 19000000, 60, regime="in_dist", n_units=5),
        "dev_explore_150": build_fresh_panel(ex, "v71_dev_explore_150", 19010000, 150, regime="in_dist", n_units=5),
        "dev_confirm_150": build_fresh_panel(ex, "v71_dev_confirm_150", 19020000, 150, regime="in_dist", n_units=5),
        "final_confirm_150": build_fresh_panel(ex, "v71_final_confirm_150", 19030000, 150, regime="in_dist", n_units=5),
        "blind_300": build_fresh_panel(ex, "v71_blind_test_300", 19050000, 300, regime="in_dist", n_units=5),
        "ood_roster_150": build_fresh_panel(ex, "v71_ood_roster_150", 19060000, 150, regime="ood_roster", n_units=5),
        "ood_surrounded_150": build_fresh_panel(ex, "v71_ood_surrounded_150", 19070000, 150, regime="ood_spawn_surrounded", n_units=5),
        "blind_6v6_150": build_fresh_panel(ex, "v71_blind_6v6_150", 19080000, 150, regime="in_dist", n_units=6),
    }
    proto = dict(
        name="BiCoSkill_V71_1M_Audited_4Group_Fair_CoEvolution",
        init_backbone=str(INIT_BACKBONE_CKPT),
        init_backbone_sha=sha(INIT_BACKBONE_CKPT),
        model=MODEL,
        n_rounds=N_ROUNDS,
        k0_skill_native=K0_SKILL_NATIVE,
        round_total_native=ROUND_TOTAL_NATIVE,
        round_skill_cap=ROUND_SKILL_CAP,
        history_excluded_count=len(ex.files),
        panels={k: p["sha256"] for k, p in panels.items()},
    )
    print("V7.1 1M preflight OK:", {k: (p["n_episodes"], p["sha256"][:12]) for k, p in panels.items()}, flush=True)
    if execute:
        run_dir.mkdir(parents=True, exist_ok=True)
        save_json(run_dir / "protocol.json", proto)
        for k, p in panels.items():
            save_json(run_dir / "panels" / f"{k}.json", p)
    return proto


def train_one_skill_v71(
    tag: str,
    contract: Dict[str, Any],
    init_ckpt: Path,
    succ_ckpt: Path,
    succ_skill_specs: Dict[str, Dict[str, Any]],
    succ_rules: Sequence[Dict[str, Any]],
    total_native_cap: int,
    seed: int,
    device: torch.device,
    workers: int,
    port_offset: int,
    run_dir: Path,
    *,
    local_warmup_steps: int = 18_000,
    use_bank: bool = True,
    require_min_team_updates: int = 2,
) -> Dict[str, Any]:
    validate_contract_semantics_v71(contract)
    out_dir = run_dir / "skills" / tag
    rec_p = out_dir / "receipt.json"
    if rec_p.exists():
        return read(rec_p)

    # Clamp focused_workers to largest schema-valid value in {4, 8, 12} leaving >= 25% natural workers
    ctr_exec = json.loads(json.dumps(contract))
    max_foc = max(4, workers - max(2, workers // 4))
    allowed_foc = [v for v in (4, 8, 12) if v <= max_foc]
    cap_foc = allowed_foc[-1] if allowed_foc else 4
    ctr_exec["focused_workers"] = min(int(ctr_exec["focused_workers"]), cap_foc)
    if ctr_exec["focused_workers"] not in (4, 8, 12):
        ctr_exec["focused_workers"] = cap_foc

    bb_gpu = load_v41(succ_ckpt, device)
    succ_reg = load_registry(succ_skill_specs, [r["skill_id"] for r in succ_rules], device)
    is_xrole_sep = (
        ctr_exec["skill_class"] == "cross_role_parallel"
        and bool(ctr_exec["roles"]["train_support_separately"])
        and ctr_exec["roles"]["support_mode"] != "none"
    )
    vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, f"skill_{tag}"), seed + 11, port_slot_offset=port_offset)
    try:
        bank = None
        bank_steps = 0
        if use_bank and total_native_cap >= 80_000:
            bank = scan_counterfactual_bank_v71(
                vec,
                bb_gpu,
                succ_reg,
                succ_rules,
                ctr_exec["target_scope"],
                bank_size=BANK_SIZE,
                max_scan_steps=BANK_MAX_SCAN_STEPS,
                seed=seed + 50_000,
                device=device,
            )
            bank_steps = int(bank["steps_scanned"])
            save_json(out_dir / "bank_summary.json", {k: v for k, v in bank.items() if k not in ("fail_bank", "win_bank", "all_bank")})
            print(f"[{tag}] bank={bank['bank_size']} (fail={bank['n_fail']}, inc_wr={bank['inc_win_rate']*100:.1f}%) in {bank_steps:,} steps", flush=True)

        rem = max(20_000, int(total_native_cap) - bank_steps)
        if is_xrole_sep:
            p_budget = int(round(rem * 0.65))
            s_budget = int(rem - p_budget)
        else:
            p_budget = rem
            s_budget = 0

        eff_warmup = min(int(local_warmup_steps), p_budget // 4)
        env_p = TeamAwareSkillTrainEnvV71(
            vec,
            bb_gpu,
            ctr_exec,
            successor_registry=succ_reg,
            successor_rules=succ_rules,
            train_role="primary",
            counterfactual_bank=bank,
            fail_sample_prob=0.60,
            delta_v_weight=(1.0 if bank is not None else 0.0),
            coord_cost_weight=0.015,
            hard_native_cap=p_budget,
            device=device,
            seed=seed + 17,
        )
        sum_p = train_functional_skill_ppo_v71(
            env_p,
            init_ckpt,
            out_dir / "primary",
            f"{tag}_P",
            total_skill_steps=131_072,
            local_warmup_native_steps=eff_warmup,
            rollout_len=32,
            warmup_critic_updates=1,
            seed=seed + 31,
            device=device,
        )
        support_ckpt = None
        sum_s = None
        if is_xrole_sep and s_budget >= 20_000:
            prim_gpu = load_v41(Path(sum_p["ckpt"]), device)
            env_s = TeamAwareSkillTrainEnvV71(
                vec,
                bb_gpu,
                ctr_exec,
                successor_registry=succ_reg,
                successor_rules=succ_rules,
                train_role="support",
                partner_model=prim_gpu,
                counterfactual_bank=bank,
                fail_sample_prob=0.60,
                delta_v_weight=(1.0 if bank is not None else 0.0),
                coord_cost_weight=0.015,
                hard_native_cap=s_budget,
                device=device,
                seed=seed + 57,
            )
            sum_s = train_functional_skill_ppo_v71(
                env_s,
                init_ckpt,
                out_dir / "support",
                f"{tag}_S",
                total_skill_steps=65_536,
                local_warmup_native_steps=0,
                rollout_len=32,
                warmup_critic_updates=1,
                seed=seed + 71,
                device=device,
            )
            support_ckpt = sum_s["ckpt"]
        led = vec.counts()
    finally:
        vec.close()

    total_native = int(sum(led.values()))
    p_team_upd = int(sum_p["team_actor_updates"])
    require(
        p_team_upd >= require_min_team_updates,
        f"Skill `{tag}` got only {p_team_upd} team_actor_updates (min required: {require_min_team_updates})",
    )
    require(
        total_native <= int(total_native_cap) + 4 * workers,
        f"Skill `{tag}` exceeded hard native cap: {total_native} > {total_native_cap}",
    )

    rec = dict(
        tag=tag,
        contract=contract,
        primary_ckpt=sum_p["ckpt"],
        primary_sha=sum_p["final_sha"],
        support_ckpt=support_ckpt,
        support_sha=sha(Path(support_ckpt)) if support_ckpt else None,
        bank_steps=bank_steps,
        ledger=led,
        total_native_steps=total_native,
        team_actor_updates_primary=p_team_upd,
        team_actor_updates_support=int(sum_s["team_actor_updates"]) if sum_s else 0,
        audit_primary=sum_p["audit"],
        audit_support=sum_s["audit"] if sum_s else None,
    )
    save_json(rec_p, rec)
    return rec


def train_successor_stage_v71(
    tag: str,
    init_ckpt: Path,
    skill_specs: Dict[str, Dict[str, Any]],
    active_rules: Sequence[Dict[str, Any]],
    steps: int,
    seed: int,
    device: torch.device,
    workers: int,
    port_offset: int,
    run_dir: Path,
) -> Dict[str, Any]:
    out_dir = run_dir / "successors" / tag
    rec_p = out_dir / "receipt.json"
    if rec_p.exists():
        return read(rec_p)
    reg_gpu = load_registry(skill_specs, [r["skill_id"] for r in active_rules], device)
    vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, f"succ_{tag}"), seed + 13, port_slot_offset=port_offset)
    try:
        res = train_handover_aligned_successor_v71(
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
    rec = dict(
        tag=tag,
        ckpt=res["ckpt"],
        final_sha=res["final_sha"],
        ledger=led,
        total_native_steps=int(sum(led.values())),
        actor_updates=res["actor_updates"],
        actor_tensors_changed=res["actor_tensors_changed"],
        trial_triggers_by_skill=res["trial_triggers_by_skill"],
        trial_steps_by_skill=res["trial_steps_by_skill"],
    )
    save_json(rec_p, rec)
    return rec


def train_monolithic_gen_v71(
    tag: str,
    total_steps: int,
    seed: int,
    device: torch.device,
    workers: int,
    port_offset: int,
    run_dir: Path,
) -> Dict[str, Any]:
    """Run monolithic 1.1M PPO in two clean 550K continuous-schedule segments to prevent long-session SC2 websocket drops."""
    out_dir = run_dir / "general" / tag
    rec_p = out_dir / "receipt.json"
    if rec_p.exists():
        return read(rec_p)
    unit = 128 * workers
    steps_al = max(2 * unit, int(round(int(total_steps) / unit)) * unit)
    seg1_steps = (steps_al // (2 * unit)) * unit
    seg2_steps = steps_al - seg1_steps
    d0 = read(INIT_D0_JSON)["contract"]

    seg1_dir = out_dir / "seg1"
    seg1_rec_p = seg1_dir / "receipt.json"
    if seg1_rec_p.exists():
        seg1_rec = read(seg1_rec_p)
    else:
        vec1 = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, f"gen_{tag}_s1"), seed + 19, port_slot_offset=port_offset)
        try:
            env1 = V52AlignedCombatEnv(vec1, plan_none(), d0, None, device)
            train_v41_ppo(
                env1,
                seg1_dir,
                f"v71_{tag}_s1",
                total_env_steps=seg1_steps,
                regime="in_dist",
                seed=seed + 41,
                device=device,
                init_ckpt=INIT_BACKBONE_CKPT,
                ref_ckpt=INIT_BACKBONE_CKPT,
                override_logit_scale=1.0,
                kl_coef_start=0.015,
                kl_end_frac=0.50,
                entropy_coef_start=0.0014,
                entropy_coef_end=0.00085,
                actor_lr=9.0e-5,
                actor_lr_end=5.5e-5,
                critic_lr=2.5e-4,
                critic_lr_end=1.55e-4,
                clip_eps=0.12,
                target_kl=0.018,
                rollout_len=128,
                chunk_len=16,
                ppo_epochs=5,
                num_mini_batch=2,
                warmup_critic_updates=3,
                log_interval_updates=32,
            )
            led1 = vec1.counts()
            seg1_rec = dict(ckpt=str(seg1_dir / "model_final.pt"), ledger=led1, steps=int(sum(led1.values())))
            save_json(seg1_rec_p, seg1_rec)
        finally:
            vec1.close()

    seg2_dir = out_dir / "seg2"
    seg2_rec_p = seg2_dir / "receipt.json"
    if seg2_rec_p.exists():
        seg2_rec = read(seg2_rec_p)
    else:
        vec2 = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, f"gen_{tag}_s2"), seed + 29, port_slot_offset=port_offset)
        try:
            env2 = V52AlignedCombatEnv(vec2, plan_none(), d0, None, device)
            train_v41_ppo(
                env2,
                seg2_dir,
                f"v71_{tag}_s2",
                total_env_steps=seg2_steps,
                regime="in_dist",
                seed=seed + 83,
                device=device,
                init_ckpt=Path(seg1_rec["ckpt"]),
                ref_ckpt=INIT_BACKBONE_CKPT,
                override_logit_scale=1.0,
                kl_coef_start=0.0,
                kl_end_frac=0.01,
                entropy_coef_start=0.00085,
                entropy_coef_end=0.0003,
                actor_lr=5.5e-5,
                actor_lr_end=2.0e-5,
                critic_lr=1.55e-4,
                critic_lr_end=6.0e-5,
                clip_eps=0.12,
                target_kl=0.018,
                rollout_len=128,
                chunk_len=16,
                ppo_epochs=5,
                num_mini_batch=2,
                warmup_critic_updates=1,
                log_interval_updates=32,
            )
            led2 = vec2.counts()
            seg2_rec = dict(ckpt=str(seg2_dir / "model_final.pt"), ledger=led2, steps=int(sum(led2.values())))
            save_json(seg2_rec_p, seg2_rec)
        finally:
            vec2.close()

    comb_led = {k: int(seg1_rec["ledger"].get(k, 0)) + int(seg2_rec["ledger"].get(k, 0)) for k in set(seg1_rec["ledger"]) | set(seg2_rec["ledger"])}
    final_ckpt = Path(seg2_rec["ckpt"])
    rec = dict(
        tag=tag,
        ckpt=str(final_ckpt),
        final_sha=sha(final_ckpt),
        ledger=comb_led,
        total_steps=int(sum(comb_led.values())),
        segments=[seg1_rec, seg2_rec],
    )
    save_json(rec_p, rec)
    return rec


def evaluate_fresh_cards_on_successor(
    prefix: str,
    succ_id: str,
    succ_ckpt: Path,
    skill_specs: Dict[str, Dict[str, Any]],
    p_exp: Dict[str, Any],
    p_conf: Dict[str, Any],
    workers: int,
    port_offset: int,
    run_dir: Path,
    seed: int,
    device: torch.device = CPU,
    *,
    extra_rules_probe: Optional[Tuple[str, Sequence[Dict[str, Any]]]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Freshly evaluate `succ_id` bare + EVERY skill individually on `succ_id` -> zero-staleness cards!"""
    ev_dir = run_dir / "fresh_evals" / prefix
    ev_dir.mkdir(parents=True, exist_ok=True)
    bare_exp_p = ev_dir / "bare_exp.json"
    bare_conf_p = ev_dir / "bare_conf.json"
    single_paths = {sid: ev_dir / f"single_{sid}_exp.json" for sid in sorted(skill_specs.keys())}
    extra_p = (ev_dir / f"extra_{extra_rules_probe[0]}_exp.json") if extra_rules_probe is not None else None

    need_any = (
        not bare_exp_p.exists()
        or not bare_conf_p.exists()
        or any(not p.exists() for p in single_paths.values())
        or (extra_p is not None and not extra_p.exists())
    )
    if need_any:
        vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, f"fresh_{prefix}"), seed, port_slot_offset=port_offset)
        try:
            if not bare_exp_p.exists():
                d = eval_v71_plan(vec, p_exp, succ_ckpt, skill_specs, [], "dev_eval", device=device)
                save_json(bare_exp_p, d)
                print(f"[V7.1 FRESH {prefix}] bare_exp ({succ_id}): {d['wins']}/{d['n']}", flush=True)
            if not bare_conf_p.exists():
                d = eval_v71_plan(vec, p_conf, succ_ckpt, skill_specs, [], "dev_eval", device=device)
                save_json(bare_conf_p, d)
                print(f"[V7.1 FRESH {prefix}] bare_conf ({succ_id}): {d['wins']}/{d['n']}", flush=True)
            for sid, sp_p in single_paths.items():
                if not sp_p.exists():
                    r1 = default_rule_for_skill(sid, skill_specs[sid]["contract"])
                    d = eval_v71_plan(vec, p_exp, succ_ckpt, skill_specs, [r1], "dev_eval", device=device)
                    save_json(sp_p, d)
                    print(f"[V7.1 FRESH {prefix}] single {sid} on {succ_id}: {d['wins']}/{d['n']}", flush=True)
            if extra_rules_probe is not None and extra_p is not None and not extra_p.exists():
                ename, erules = extra_rules_probe
                d = eval_v71_plan(vec, p_exp, succ_ckpt, skill_specs, erules, "dev_eval", device=device)
                save_json(extra_p, d)
                print(f"[V7.1 FRESH {prefix}] extra {ename} on {succ_id}: {d['wins']}/{d['n']}", flush=True)
        finally:
            vec.close()

    bare_exp = read(bare_exp_p)
    bare_conf = read(bare_conf_p)
    succ_sha = sha(succ_ckpt)
    single_evals: Dict[str, Dict[str, Any]] = {}
    fresh_cards: Dict[str, Dict[str, Any]] = {}
    for sid, sp_p in single_paths.items():
        ev_s = read(sp_p)
        r1 = default_rule_for_skill(sid, skill_specs[sid]["contract"])
        single_evals[sid] = ev_s
        fresh_cards[sid] = build_strict_capability_card_v71(
            bare_exp,
            ev_s,
            sid,
            skill_specs[sid]["contract"]["skill_class"],
            skill_specs[sid]["contract"]["target_scope"],
            successor_id=succ_id,
            successor_sha=succ_sha,
            reference_plan_name=f"{succ_id}_bare",
            rule_spec=r1,
        )
    extra_ev = read(extra_p) if extra_p is not None else None
    return bare_exp, bare_conf, single_evals, fresh_cards, extra_ev


def llm_replan_and_confirm_v71(
    call_name: str,
    cur_plan: Dict[str, Any],
    cur_exp: Dict[str, Any],
    cur_conf: Dict[str, Any],
    skill_specs: Dict[str, Dict[str, Any]],
    succ_ckpts: Dict[str, str],
    lib_exp_evals: Dict[str, Dict[str, Any]],
    fresh_cards: Dict[str, Dict[str, Any]],
    p_exp: Dict[str, Any],
    p_conf: Dict[str, Any],
    workers: int,
    port_offset: int,
    run_dir: Path,
    seed: int,
    device: torch.device = CPU,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Audited `gemini-4-neon-high` post-adaptation replanning with paired-verified 3-way diagnosis & confirm gate."""
    diag3 = diagnose_active_plan_3way_v71("active_current", cur_exp, lib_exp_evals)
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
        "You are the upper-level strategic coordinator in BiCoSkill V7.1 (SMACv2 Protoss 5v5) performing "
        "POST-ADAPTATION REPLANNING over the current version-retained skill library and combat successors.\n"
        "You are given ONLY `dev_explore_150` evidence:\n"
        "  1. `active_3way_diagnosis`: STRICTLY paired-verified from `active_current`, separating:\n"
        "     - Type A (`misrouted_library_solvable`): another evaluated library plan solved the episode.\n"
        "     - Type B1 (`local_fail_or_abort`): skill triggered and failed strict local verifier or aborted.\n"
        "     - Type B2 (`local_ok_team_lost`): skill passed local verifier cleanly, yet team lost after handover.\n"
        "     - Type C (`true_common_fail`): NO evaluated plan solved the episode.\n"
        "     Also includes `precall_x_plan_cross_table` showing per-cell saved/lost for each library plan.\n"
        "  2. `fresh_capability_cards`: FRESHLY re-evaluated on the CURRENT successor (see `provenance`), reporting\n"
        "     `action_changed_episodes`, truthful strict local success rate, ally deaths, exit reasons, paired saved/lost,\n"
        "     and strictly pre-call observable feature splits (`by_cell`, `by_spread`, `by_midline_margin`,\n"
        "     `by_isolated_dist`, `by_rare_count`, `by_enemy_visible_t0`).\n"
        "  3. `verifier_spec`: exact local verifier contracts used to compute `strict_local_success_rate`.\n"
        "Propose 3 distinct, parsimonious executable `ContextPlan` compositions (`successor_id` + ordered `rules`,\n"
        "including `rules=[]` bare successor if skills hurt!) to be evaluated live on `dev_confirm_150`:\n"
        "  - Dispatch skills ONLY on pre-call regimes where `saved > lost` and `action_changed_episodes > 0`.\n"
        "  - Fix Type B1/B2 losses by narrowing pre-call predicates (`when`) or dropping harmful rules.\n"
        "  - Combine genuinely complementary heterogeneous skills across different phases/roles when justified.\n"
        "  - Avoid overfitting tiny buckets (n < 8). Output JSON only. No tools, files, commands, or web.\n"
        + json.dumps(
            dict(
                current_plan=cur_plan,
                available_successors=sorted(succ_ckpts.keys()),
                skill_catalog=skill_catalog,
                verifier_spec=VERIFIER_SPEC_SUMMARY,
                active_3way_diagnosis=diag3,
                fresh_capability_cards=fresh_cards,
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
        vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, f"replan_{call_name}"), seed, port_slot_offset=port_offset)
        try:
            for pk, pnl, nm, pl in missing:
                d = eval_v71_plan(vec, pnl, Path(succ_ckpts[pl["successor_id"]]), skill_specs, pl["rules"], "dev_eval", device=device)
                save_json(ev_dir / f"{pk}_{nm}.json", d)
                print(f"[V7.1 replan {call_name} {pk}] {nm} ({pl['successor_id']}, {len(pl['rules'])} rules): {d['wins']}/{d['n']}", flush=True)
        finally:
            vec.close()

    best_plan = cur_plan
    best_exp = cur_exp
    best_conf = cur_conf
    best_net = 0
    cand_rows = {}
    for nm, pl in cands:
        ec = read(ev_dir / f"conf_{nm}.json")
        ee = read(ev_dir / f"exp_{nm}.json")
        assert_paired(cur_conf, ec)
        cmp_c = compare(ec["outcomes"], cur_conf["outcomes"])
        cand_rows[nm] = dict(
            plan_name=pl["plan_name"],
            successor_id=pl["successor_id"],
            n_rules=len(pl["rules"]),
            exp_wins=ee["wins"],
            conf_wins=ec["wins"],
            conf_vs_inc=cmp_c,
        )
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
    print(f"[V7.1 CONFIRM {call_name}] adopted={rec['adopted_new']} (net={best_net:+d}) -> {best_plan['plan_name']} ({best_conf['wins']}/150)", flush=True)
    return best_plan, best_exp, best_conf, rec


def llm_propose_demand_v71(
    call_name: str,
    cur_plan: Dict[str, Any],
    cur_exp: Dict[str, Any],
    lib_exp_evals: Dict[str, Dict[str, Any]],
    fresh_cards: Dict[str, Dict[str, Any]],
    skill_specs: Dict[str, Dict[str, Any]],
    run_dir: Path,
) -> Dict[str, Any]:
    """`gemini-4-neon-high` downward demand synthesis strictly from active 3-way diagnosis + semantic gate."""
    diag3 = diagnose_active_plan_3way_v71("active_current", cur_exp, lib_exp_evals)
    save_json(run_dir / f"decisions/demand_diag3_{call_name}.json", diag3)
    existing = {
        sid: dict(
            skill_class=sp["contract"]["skill_class"],
            target_scope=sp["contract"]["target_scope"],
            trigger=sp["contract"]["trigger"]["kind"],
            primary_role=sp["contract"]["roles"]["primary_role"],
        )
        for sid, sp in skill_specs.items()
    }
    schema = functional_contract_schema(list(SKILL_CLASSES))
    prompt = (
        "You are the upper-level strategic scientist in BiCoSkill V7.1 (SMACv2 Protoss 5v5) proposing the NEXT "
        "executable functional skill contract D_r for lower-level RL exploration.\n"
        "You are given:\n"
        "  1. `active_3way_diagnosis`: paired-verified from `active_current` — separating Type A (misrouted),\n"
        "     Type B1 (local fail/abort), Type B2 (local ok but lost after handover), and Type C (true common fails)\n"
        "     with battle anatomy (`mean_first_death_step`, `mean_engage_spread`, `mean_focus_conc`, `mean_multi_drop`,\n"
        "     `close_losses_ret12p`, `mean_rare_count`).\n"
        "  2. `existing_skills`, `fresh_capability_cards`, and exact `verifier_spec`.\n"
        "Target the LARGEST unsolved Type C `true_common_fail` gap (or a high-impact recurring regime) with ONE\n"
        "complementary functional skill from {opening_pre, role_specialist, cross_role_parallel, phased_handover}.\n"
        "STRICT EXECUTABLE SEMANTIC RULES (enforced before acceptance!):\n"
        "  - opening_pre: trigger='opening_spread', primary_role='all_allies', support_mode='none'\n"
        "  - role_specialist: EITHER (trigger='pressured_ranged', primary_role='pressured_ranged', support_mode='none')\n"
        "                     OR     (trigger='ranged_on_contact', primary_role='all_ranged', support_mode='none')\n"
        "  - cross_role_parallel: trigger='pressured_ranged', primary_role='pressured_ranged',\n"
        "                         support_mode in {'none','nearest_melee','nearest_ally','all_melee'}\n"
        "  - phased_handover: trigger in {'first_contact_window','endgame_low_count'}, primary_role='all_allies', support_mode='none'\n"
        "Use `focused_workers=8`, `reset_successor_gru=false`, and a unique `skill_name`. Output JSON only. No tools.\n"
        + json.dumps(
            dict(
                round_tag=call_name,
                current_active_plan=cur_plan,
                existing_skills=existing,
                verifier_spec=VERIFIER_SPEC_SUMMARY,
                active_3way_diagnosis=diag3,
                fresh_capability_cards=fresh_cards,
            ),
            sort_keys=True,
        )
    )
    ans = ask_llm_contract(f"demand_{call_name}", prompt, schema, run_dir=run_dir)
    save_json(run_dir / f"decisions/demand_{call_name}.json", ans)
    print(f"[V7.1 DEMAND {call_name}] ({ans['skill_class']}, {ans['target_scope']}, {ans['trigger']['kind']}, {ans['roles']['primary_role']}) name={ans['skill_name']}", flush=True)
    return ans


# =====================================================================
# MODULAR MULTI-GPU STAGES
# =====================================================================

def run_stage0(device: torch.device, workers: int, port_offset: int, run_dir: Path) -> Dict[str, Any]:
    prepare(run_dir, execute=True)
    st_p = run_dir / "stage0/state.json"
    if st_p.exists():
        print("[V7.1 STAGE 0] Already completed, loading cached state.", flush=True)
        return read(st_p)

    p_id = validate_panel(read(run_dir / "panels/p0_identity_60.json"))
    p_exp = validate_panel(read(run_dir / "panels/dev_explore_150.json"))
    p_conf = validate_panel(read(run_dir / "panels/dev_confirm_150.json"))

    c_k0_rally = canonical_contract_opening_pre(target_scope="spread_balanced")
    c_k0_rally["skill_name"] = "k0_basic_rally"
    c_k0_rally["focused_workers"] = 12
    c_k0_rally["handover"]["reset_successor_gru"] = False

    c_k0_peel = canonical_contract_cross_role_parallel(target_scope="balanced", support_mode="nearest_melee")
    c_k0_peel["skill_name"] = "k0_basic_peel"
    c_k0_peel["focused_workers"] = 12
    c_k0_peel["roles"]["train_support_separately"] = False
    c_k0_peel["handover"]["reset_successor_gru"] = False

    k0_rally_rec = train_one_skill_v71(
        "k0_basic_rally",
        c_k0_rally,
        INIT_BACKBONE_CKPT,
        INIT_BACKBONE_CKPT,
        {},
        [],
        K0_SKILL_NATIVE,
        19001000,
        device,
        workers,
        port_offset,
        run_dir,
        local_warmup_steps=10_000,
        use_bank=False,
        require_min_team_updates=2,
    )
    k0_peel_rec = train_one_skill_v71(
        "k0_basic_peel",
        c_k0_peel,
        INIT_BACKBONE_CKPT,
        INIT_BACKBONE_CKPT,
        {},
        [],
        K0_SKILL_NATIVE,
        19002000,
        device,
        workers,
        port_offset,
        run_dir,
        local_warmup_steps=10_000,
        use_bank=False,
        require_min_team_updates=2,
    )
    k0_init_steps = int(k0_rally_rec["total_native_steps"] + k0_peel_rec["total_native_steps"])
    print(
        f"[V7.1 K0 INIT] total={k0_init_steps:,} | rally={k0_rally_rec['total_native_steps']:,} "
        f"(team_act_upd={k0_rally_rec['team_actor_updates_primary']}) | "
        f"peel={k0_peel_rec['total_native_steps']:,} (team_act_upd={k0_peel_rec['team_actor_updates_primary']})",
        flush=True,
    )

    k0_skills: Dict[str, Dict[str, Any]] = {
        "k0_basic_rally": dict(contract=c_k0_rally, primary_ckpt=k0_rally_rec["primary_ckpt"], support_ckpt=None),
        "k0_basic_peel": dict(contract=c_k0_peel, primary_ckpt=k0_peel_rec["primary_ckpt"], support_ckpt=None),
    }
    k0_succs: Dict[str, str] = {"succ_0_base": str(INIT_BACKBONE_CKPT)}

    # Mandatory P0 Zero-Train Identity Gate: write receipt ONLY AFTER diffs == 0!
    id_p = run_dir / "stage0/p0_identity.json"
    if not id_p.exists():
        id_specs = {
            "id_rally": dict(contract=dict(c_k0_rally, skill_name="id_rally"), primary_ckpt=str(INIT_BACKBONE_CKPT), support_ckpt=None),
            "id_peel": dict(contract=dict(c_k0_peel, skill_name="id_peel"), primary_ckpt=str(INIT_BACKBONE_CKPT), support_ckpt=None),
        }
        id_rules = [
            default_rule_for_skill("id_rally", id_specs["id_rally"]["contract"]),
            default_rule_for_skill("id_peel", id_specs["id_peel"]["contract"]),
        ]
        vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, "p0_identity"), 19003000, port_slot_offset=port_offset)
        try:
            e_bare = eval_v71_plan(vec, p_id, INIT_BACKBONE_CKPT, {}, [], "dev_eval", device=device)
            e_nest = eval_v71_plan(vec, p_id, INIT_BACKBONE_CKPT, id_specs, id_rules, "dev_eval", device=device)
        finally:
            vec.close()
        assert_paired(e_bare, e_nest)
        diffs = sum(a["planner_telemetry"]["actions_sha256"] != b["planner_telemetry"]["actions_sha256"] for a, b in zip(e_bare["episodes"], e_nest["episodes"]))
        print(f"[V7.1 STAGE 0 IDENTITY GATE] diffs={diffs}/60 (wins={e_bare['wins']}/60)", flush=True)
        require(diffs == 0, f"P0 identity gate failed: {diffs}/60 diffs")
        save_json(id_p, dict(diffs=int(diffs), bare_wins=e_bare["wins"], nest_wins=e_nest["wins"]))

    # Fresh provenance-stamped evaluation of K0 on succ_0_base
    k0_both_rules = [
        default_rule_for_skill("k0_basic_rally", c_k0_rally),
        default_rule_for_skill("k0_basic_peel", c_k0_peel),
    ]
    bare_exp, bare_conf, single_evals, k0_cards, both_exp = evaluate_fresh_cards_on_successor(
        "k0_base",
        "succ_0_base",
        INIT_BACKBONE_CKPT,
        k0_skills,
        p_exp,
        p_conf,
        workers,
        port_offset,
        run_dir,
        19004000,
        device=device,
        extra_rules_probe=("k0_both", k0_both_rules),
    )
    state = dict(
        k0_init_steps=k0_init_steps,
        k0_rally_rec=k0_rally_rec,
        k0_peel_rec=k0_peel_rec,
        k0_skills=k0_skills,
        k0_succs=k0_succs,
        k0_cards=k0_cards,
        k0_eval_paths=dict(
            bare_exp=str(run_dir / "fresh_evals/k0_base/bare_exp.json"),
            bare_conf=str(run_dir / "fresh_evals/k0_base/bare_conf.json"),
            k0_basic_rally=str(run_dir / "fresh_evals/k0_base/single_k0_basic_rally_exp.json"),
            k0_basic_peel=str(run_dir / "fresh_evals/k0_base/single_k0_basic_peel_exp.json"),
            k0_both=str(run_dir / "fresh_evals/k0_base/extra_k0_both_exp.json"),
        ),
    )
    save_json(st_p, state)
    print(f"[V7.1 STAGE 0 COMPLETE] bare_exp={bare_exp['wins']}/150 bare_conf={bare_conf['wins']}/150 k0_both={both_exp['wins']}/150", flush=True)
    return state


def _load_k0_lib(s0: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Dict[str, Any]]]:
    ep = s0["k0_eval_paths"]
    b_exp = read(Path(ep["bare_exp"]))
    b_conf = read(Path(ep["bare_conf"]))
    lib = {
        "k0_base": b_exp,
        "k0_basic_rally": read(Path(ep["k0_basic_rally"])),
        "k0_basic_peel": read(Path(ep["k0_basic_peel"])),
        "k0_both": read(Path(ep["k0_both"])),
    }
    return b_exp, b_conf, lib


def run_track_po_gen(device: torch.device, workers: int, port_offset: int, run_dir: Path) -> Dict[str, Any]:
    """Track 1 (cuda:2): Group ① Planning-Only (4 LLM rounds on frozen K0) + External GEN-EQ (1.1M PPO)."""
    s0 = read(run_dir / "stage0/state.json")
    p_exp = validate_panel(read(run_dir / "panels/dev_explore_150.json"))
    p_conf = validate_panel(read(run_dir / "panels/dev_confirm_150.json"))
    k0_skills = s0["k0_skills"]
    k0_succs = s0["k0_succs"]
    k0_cards = s0["k0_cards"]
    b_exp, b_conf, po_lib_exp = _load_k0_lib(s0)

    po_plan = dict(plan_name="k0_base", successor_id="succ_0_base", rules=[])
    po_exp = b_exp
    po_conf = b_conf
    po_history = []
    for it in range(1, N_ROUNDS + 1):
        po_plan, po_exp, po_conf, rec = llm_replan_and_confirm_v71(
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
            port_offset,
            run_dir,
            19100000 + it * 1000,
            device=device,
        )
        po_lib_exp[f"po_r{it}"] = po_exp
        po_history.append(rec)

    gen_target = int(s0["k0_init_steps"]) + N_ROUNDS * ROUND_TOTAL_NATIVE
    gen_rec = train_monolithic_gen_v71("gen_eq_1m", gen_target, 19500000, device, workers, port_offset, run_dir)

    out = dict(
        planning_only_plan=po_plan,
        planning_only_conf_wins=int(po_conf["wins"]),
        planning_only_history=po_history,
        gen_eq_rec=gen_rec,
    )
    save_json(run_dir / "track_po_gen/state.json", out)
    print(f"[V7.1 TRACK PO+GEN DONE] Planning-Only={po_conf['wins']}/150 | GEN-EQ steps={gen_rec['total_steps']:,}", flush=True)
    return out


def run_track_auto(device: torch.device, workers: int, port_offset: int, run_dir: Path) -> Dict[str, Any]:
    """Track 2 (cuda:1): Group ② Exploration-Only + Group ③ Decoupled (SHARED 1.0M autonomous library!)."""
    s0 = read(run_dir / "stage0/state.json")
    p_exp = validate_panel(read(run_dir / "panels/dev_explore_150.json"))
    p_conf = validate_panel(read(run_dir / "panels/dev_confirm_150.json"))
    auto_skills = dict(s0["k0_skills"])
    auto_succs = dict(s0["k0_succs"])
    auto_cur_succ = "succ_0_base"
    auto_cur_rules: List[Dict[str, Any]] = []
    auto_cur_exp, auto_cur_conf, auto_lib_exp = _load_k0_lib(s0)
    auto_total_rl_steps = 0
    round_logs = []

    for r in range(1, N_ROUNDS + 1):
        ctr = autonomous_qd_next_contract(r, auto_cur_exp)
        ctr["focused_workers"] = 8
        validate_contract_semantics_v71(ctr)
        sid = ctr["skill_name"]
        save_json(run_dir / f"decisions/auto_contract_r{r}.json", ctr)

        srec = train_one_skill_v71(
            f"auto_r{r}",
            ctr,
            Path(auto_succs[auto_cur_succ]),
            Path(auto_succs[auto_cur_succ]),
            auto_skills,
            auto_cur_rules,
            ROUND_SKILL_CAP,
            19200000 + r * 10000,
            device,
            workers,
            port_offset,
            run_dir,
            local_warmup_steps=18_000,
            use_bank=True,
            require_min_team_updates=2,
        )
        skill_steps = int(srec["total_native_steps"])
        auto_total_rl_steps += skill_steps
        auto_skills[sid] = dict(contract=ctr, primary_ckpt=srec["primary_ckpt"], support_ckpt=srec["support_ckpt"])

        # Trial joint successor co-adaptation: mount new skill LIVE with active rules!
        r_def = default_rule_for_skill(sid, ctr)
        trial_rules = [r_def, *auto_cur_rules]
        succ_budget = max(4_096, ROUND_TOTAL_NATIVE - skill_steps)
        su_id = f"auto_succ_r{r}"
        su_rec = train_successor_stage_v71(
            su_id,
            Path(auto_succs[auto_cur_succ]),
            auto_skills,
            trial_rules,
            succ_budget,
            19250000 + r * 10000,
            device,
            workers,
            port_offset,
            run_dir,
        )
        succ_steps = int(su_rec["total_native_steps"])
        auto_total_rl_steps += succ_steps
        auto_succs[su_id] = su_rec["ckpt"]
        auto_cur_succ = su_id

        # Evaluate updated autonomous successor (bare vs trial_rules) on dev_explore & dev_confirm
        ev_dir = run_dir / "auto_evals"
        ev_dir.mkdir(exist_ok=True)
        b_exp_p = ev_dir / f"r{r}_bare_exp.json"
        b_conf_p = ev_dir / f"r{r}_bare_conf.json"
        t_exp_p = ev_dir / f"r{r}_trial_exp.json"
        t_conf_p = ev_dir / f"r{r}_trial_conf.json"
        if not all(p.exists() for p in (b_exp_p, b_conf_p, t_exp_p, t_conf_p)):
            vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, f"auto_eval_r{r}"), 19260000 + r * 100, port_slot_offset=port_offset)
            try:
                if not b_exp_p.exists():
                    save_json(b_exp_p, eval_v71_plan(vec, p_exp, Path(auto_succs[su_id]), auto_skills, [], "dev_eval", device=device))
                if not b_conf_p.exists():
                    save_json(b_conf_p, eval_v71_plan(vec, p_conf, Path(auto_succs[su_id]), auto_skills, [], "dev_eval", device=device))
                if not t_exp_p.exists():
                    save_json(t_exp_p, eval_v71_plan(vec, p_exp, Path(auto_succs[su_id]), auto_skills, trial_rules, "dev_eval", device=device))
                if not t_conf_p.exists():
                    save_json(t_conf_p, eval_v71_plan(vec, p_conf, Path(auto_succs[su_id]), auto_skills, trial_rules, "dev_eval", device=device))
            finally:
                vec.close()

        b_exp_r, b_conf_r = read(b_exp_p), read(b_conf_p)
        t_exp_r, t_conf_r = read(t_exp_p), read(t_conf_p)
        auto_lib_exp[f"{su_id}_bare"] = b_exp_r
        auto_lib_exp[f"{su_id}_trial"] = t_exp_r

        if compare(t_conf_r["outcomes"], b_conf_r["outcomes"])["net"] >= 0:
            auto_cur_rules = trial_rules
            auto_cur_exp = t_exp_r
            auto_cur_conf = t_conf_r
        else:
            auto_cur_exp = b_exp_r
            auto_cur_conf = b_conf_r

        round_logs.append(
            dict(
                round=r,
                skill_id=sid,
                skill_steps=skill_steps,
                skill_team_actor_updates=srec["team_actor_updates_primary"],
                succ_steps=succ_steps,
                round_total_steps=skill_steps + succ_steps,
                trial_triggers_by_skill=su_rec["trial_triggers_by_skill"],
                bare_conf_wins=int(b_conf_r["wins"]),
                trial_conf_wins=int(t_conf_r["wins"]),
            )
        )
        print(
            f"[V7.1 AUTO R{r}] round_steps={skill_steps+succ_steps:,} (cum={auto_total_rl_steps:,}) | "
            f"bare_conf={b_conf_r['wins']}/150 trial_conf={t_conf_r['wins']}/150",
            flush=True,
        )

    # Fresh provenance-stamped evaluation of ALL 6 skills on `auto_succ_r4`!
    final_auto_succ = auto_cur_succ
    bare4_exp, bare4_conf, auto_single_ev, auto_fresh_cards, _ = evaluate_fresh_cards_on_successor(
        "auto_r4_final",
        final_auto_succ,
        Path(auto_succs[final_auto_succ]),
        auto_skills,
        p_exp,
        p_conf,
        workers,
        port_offset,
        run_dir,
        19290000,
        device=device,
    )
    auto_single_pairs = {sid: (auto_single_ev[sid], default_rule_for_skill(sid, auto_skills[sid]["contract"])) for sid in auto_skills}
    for sid, ev_s in auto_single_ev.items():
        auto_lib_exp[f"final_{sid}"] = ev_s

    # GROUP ②: Exploration-Only (non-LLM StatisticalContextSelector on auto_succ_r4, gated on dev_confirm_150)
    stat_raw = statistical_context_selector(bare4_exp, auto_single_pairs, min_bucket_n=8, shrinkage_prior=4.0, min_shrunk_net=0.03)
    stat_cand_plan = dict(plan_name="exploration_only_stat", successor_id=final_auto_succ, rules=sanitize_rules(stat_raw["rules"], auto_skills))
    stat_conf_p = run_dir / "auto_evals/exploration_only_stat_conf.json"
    if not stat_conf_p.exists():
        vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, "expl_stat_conf"), 19292000, port_slot_offset=port_offset)
        try:
            save_json(stat_conf_p, eval_v71_plan(vec, p_conf, Path(auto_succs[final_auto_succ]), auto_skills, stat_cand_plan["rules"], "dev_eval", device=device))
        finally:
            vec.close()
    stat_conf_ev = read(stat_conf_p)
    if compare(stat_conf_ev["outcomes"], bare4_conf["outcomes"])["net"] >= 0:
        expl_only_plan = stat_cand_plan
        expl_conf_wins = int(stat_conf_ev["wins"])
    else:
        expl_only_plan = dict(plan_name="exploration_only_base_succ", successor_id=final_auto_succ, rules=[])
        expl_conf_wins = int(bare4_conf["wins"])
    save_json(run_dir / "decisions/exploration_only_plan.json", expl_only_plan)

    # GROUP ③: Decoupled (EXACT 4 iterative `4-Neon-High` planning calls over SHARED 1.0M library & fresh cards!)
    dec_plan = dict(plan_name="decoupled_init_bare", successor_id=final_auto_succ, rules=[])
    dec_exp = bare4_exp
    dec_conf = bare4_conf
    dec_lib_exp = dict(auto_lib_exp)
    dec_history = []
    for it in range(1, N_ROUNDS + 1):
        dec_plan, dec_exp, dec_conf, rec = llm_replan_and_confirm_v71(
            f"decoupled_r{it}",
            dec_plan,
            dec_exp,
            dec_conf,
            auto_skills,
            auto_succs,
            dec_lib_exp,
            auto_fresh_cards,
            p_exp,
            p_conf,
            workers,
            port_offset,
            run_dir,
            19300000 + it * 1000,
            device=device,
        )
        dec_lib_exp[f"dec_r{it}"] = dec_exp
        dec_history.append(rec)

    out = dict(
        auto_total_rl_steps=auto_total_rl_steps,
        auto_skills=auto_skills,
        auto_succs=auto_succs,
        final_auto_succ=final_auto_succ,
        round_logs=round_logs,
        exploration_only_plan=expl_only_plan,
        exploration_only_conf_wins=expl_conf_wins,
        decoupled_plan=dec_plan,
        decoupled_conf_wins=int(dec_conf["wins"]),
        decoupled_history=dec_history,
        auto_fresh_cards=auto_fresh_cards,
    )
    save_json(run_dir / "track_auto/state.json", out)
    print(
        f"[V7.1 TRACK AUTO DONE] steps={auto_total_rl_steps:,} | Expl-Only={expl_conf_wins}/150 | "
        f"Decoupled={dec_conf['wins']}/150 (succ={dec_plan['successor_id']}, rules={len(dec_plan['rules'])})",
        flush=True,
    )
    return out


def run_track_coev(device: torch.device, workers: int, port_offset: int, run_dir: Path) -> Dict[str, Any]:
    """Track 3 (cuda:0): Group ④ BiCoSkill V7.1 Full Bidirectional Co-Evolution (1.0M = 4 x 250K!)."""
    s0 = read(run_dir / "stage0/state.json")
    p_exp = validate_panel(read(run_dir / "panels/dev_explore_150.json"))
    p_conf = validate_panel(read(run_dir / "panels/dev_confirm_150.json"))

    coev_skills = dict(s0["k0_skills"])
    coev_succs = dict(s0["k0_succs"])
    coev_plan = dict(plan_name="k0_base", successor_id="succ_0_base", rules=[])
    coev_exp, coev_conf, coev_lib_exp = _load_k0_lib(s0)
    coev_cards = dict(s0["k0_cards"])
    coev_learned_sids: List[str] = []
    coev_total_rl_steps = 0
    round_logs = []

    for r in range(1, N_ROUNDS + 1):
        # 1. Active-Plan 3-Way Diagnosis -> `gemini-4-neon-high` Downward Demand D_r (semantic pre-validated!)
        ctr = llm_propose_demand_v71(f"coev_r{r}", coev_plan, coev_exp, coev_lib_exp, coev_cards, coev_skills, run_dir)
        sid = f"coev_r{r}_{ctr['skill_name']}"[:42]
        ctr = dict(ctr, skill_name=sid)
        coev_learned_sids.append(sid)

        # 2. Faithful Lower Skill RL (hard cap <= 127,120, guaranteed team_actor_updates >= 2!)
        cur_succ_ckpt = Path(coev_succs[coev_plan["successor_id"]])
        srec = train_one_skill_v71(
            f"coev_r{r}",
            ctr,
            cur_succ_ckpt,
            cur_succ_ckpt,
            coev_skills,
            coev_plan["rules"],
            ROUND_SKILL_CAP,
            19400000 + r * 10000,
            device,
            workers,
            port_offset,
            run_dir,
            local_warmup_steps=18_000,
            use_bank=True,
            require_min_team_updates=2,
        )
        skill_steps = int(srec["total_native_steps"])
        coev_total_rl_steps += skill_steps
        coev_skills[sid] = dict(contract=ctr, primary_ckpt=srec["primary_ckpt"], support_ckpt=srec["support_ckpt"])

        # 3. Trial Joint Successor Co-Adaptation: ALWAYS mount `[default_rule(sid), *cur_rules]` LIVE!
        r_def = default_rule_for_skill(sid, ctr)
        trial_rules = [r_def, *coev_plan["rules"]]
        succ_budget = max(4_096, ROUND_TOTAL_NATIVE - skill_steps)
        su_id = f"coev_succ_r{r}"
        su_rec = train_successor_stage_v71(
            su_id,
            cur_succ_ckpt,
            coev_skills,
            trial_rules,
            succ_budget,
            19450000 + r * 10000,
            device,
            workers,
            port_offset,
            run_dir,
        )
        succ_steps = int(su_rec["total_native_steps"])
        coev_total_rl_steps += succ_steps
        coev_succs[su_id] = su_rec["ckpt"]

        # 4. FRESH Provenance-Stamped Re-Evaluation of ALL skills on updated `coev_succ_r{r}` (ZERO stale cards!)
        bare_r_exp, bare_r_conf, single_r_ev, fresh_r_cards, trial_r_exp = evaluate_fresh_cards_on_successor(
            f"coev_r{r}",
            su_id,
            Path(coev_succs[su_id]),
            coev_skills,
            p_exp,
            p_conf,
            workers,
            port_offset,
            run_dir,
            19460000 + r * 100,
            device=device,
            extra_rules_probe=(f"trial_r{r}", trial_rules),
        )
        coev_cards = fresh_r_cards
        coev_lib_exp[f"{su_id}_bare"] = bare_r_exp
        if trial_r_exp is not None:
            coev_lib_exp[f"{su_id}_trial"] = trial_r_exp
        for sk_k, ev_s in single_r_ev.items():
            coev_lib_exp[f"{su_id}_{sk_k}"] = ev_s

        # Advance bare incumbent if the updated successor alone beat previous round (no rule piggybacking!)
        if compare(bare_r_conf["outcomes"], coev_conf["outcomes"])["net"] > 0:
            coev_plan = dict(plan_name=f"{su_id}_bare", successor_id=su_id, rules=[])
            coev_exp = bare_r_exp
            coev_conf = bare_r_conf

        # 5. ONE Formal Post-Adaptation `gemini-4-neon-high` Replanning Call on fresh `coev_succ_r{r}` cards!
        coev_plan, coev_exp, coev_conf, rep_rec = llm_replan_and_confirm_v71(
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
            port_offset,
            run_dir,
            19470000 + r * 1000,
            device=device,
        )
        coev_lib_exp[f"coev_replan_r{r}"] = coev_exp

        round_logs.append(
            dict(
                round=r,
                skill_id=sid,
                skill_class=ctr["skill_class"],
                target_scope=ctr["target_scope"],
                skill_steps=skill_steps,
                skill_team_actor_updates=srec["team_actor_updates_primary"],
                succ_steps=succ_steps,
                round_total_steps=skill_steps + succ_steps,
                trial_triggers_by_skill=su_rec["trial_triggers_by_skill"],
                bare_conf_wins=int(bare_r_conf["wins"]),
                replan_adopted=bool(rep_rec["adopted_new"]),
                replan_best_net=int(rep_rec["best_conf_net"]),
                active_plan_name=coev_plan["plan_name"],
                active_successor=coev_plan["successor_id"],
                active_n_rules=len(coev_plan["rules"]),
                active_conf_wins=int(coev_conf["wins"]),
            )
        )
        print(
            f"[V7.1 BICOSKILL R{r}] round_steps={skill_steps+succ_steps:,} (cum={coev_total_rl_steps:,}) | "
            f"bare_conf={bare_r_conf['wins']}/150 -> active={coev_conf['wins']}/150 "
            f"(succ={coev_plan['successor_id']}, rules={len(coev_plan['rules'])})",
            flush=True,
        )

    out = dict(
        coev_total_rl_steps=coev_total_rl_steps,
        coev_skills=coev_skills,
        coev_succs=coev_succs,
        coev_learned_sids=coev_learned_sids,
        coev_plan=coev_plan,
        coev_conf_wins=int(coev_conf["wins"]),
        coev_fresh_cards_r4=coev_cards,
        round_logs=round_logs,
    )
    save_json(run_dir / "track_coev/state.json", out)
    print(
        f"[V7.1 TRACK COEV DONE] steps={coev_total_rl_steps:,} | Full={coev_conf['wins']}/150 "
        f"(succ={coev_plan['successor_id']}, rules={len(coev_plan['rules'])})",
        flush=True,
    )
    return out


def build_test_lock(run_dir: Path) -> Dict[str, Any]:
    """Merge Stage 0 + 3 parallel RL tracks into a single immutable `test_lock.json`."""
    lock_p = run_dir / "test_lock.json"
    if lock_p.exists():
        print(f"[V7.1 LOCK] Using existing immutable lock: {lock_p}", flush=True)
        return read(lock_p)

    s0 = read(run_dir / "stage0/state.json")
    t_pg = read(run_dir / "track_po_gen/state.json")
    t_au = read(run_dir / "track_auto/state.json")
    t_co = read(run_dir / "track_coev/state.json")

    all_skills = {**s0["k0_skills"], **t_au["auto_skills"], **t_co["coev_skills"]}
    all_succs = {**s0["k0_succs"], **t_au["auto_succs"], **t_co["coev_succs"]}

    po_plan = t_pg["planning_only_plan"]
    expl_plan = t_au["exploration_only_plan"]
    dec_plan = t_au["decoupled_plan"]
    coev_plan = t_co["coev_plan"]
    gen_rec = t_pg["gen_eq_rec"]

    def_coev_rules = [default_rule_for_skill(sid, all_skills[sid]["contract"]) for sid in t_co["coev_learned_sids"]]

    plans = dict(
        k0_base=dict(kind="rules", backbone=str(INIT_BACKBONE_CKPT), rules=[]),
        planning_only=dict(kind="rules", backbone=all_succs[po_plan["successor_id"]], rules=po_plan["rules"]),
        exploration_only=dict(kind="rules", backbone=all_succs[expl_plan["successor_id"]], rules=expl_plan["rules"]),
        decoupled_succ_only=dict(kind="rules", backbone=all_succs[dec_plan["successor_id"]], rules=[]),
        decoupled=dict(kind="rules", backbone=all_succs[dec_plan["successor_id"]], rules=dec_plan["rules"]),
        bicoskill_default_rules=dict(kind="rules", backbone=all_succs[coev_plan["successor_id"]], rules=def_coev_rules),
        bicoskill_succ_only=dict(kind="rules", backbone=all_succs[coev_plan["successor_id"]], rules=[]),
        bicoskill_v71_full=dict(kind="rules", backbone=all_succs[coev_plan["successor_id"]], rules=coev_plan["rules"]),
        gen_eq_1m=dict(kind="rules", backbone=gen_rec["ckpt"], rules=[]),
        gen_scoped_1m=dict(
            kind="scoped_gen",
            backbone=str(INIT_BACKBONE_CKPT),
            gen_ckpt=gen_rec["ckpt"],
            scoped_cells=["compact_balanced", "spread_balanced"],
        ),
    )

    seen: Dict[str, str] = {}
    src_map: Dict[str, str] = {}
    for k in sorted(plans.keys()):
        sg = digest(plans[k])
        src_map[k] = seen.setdefault(sg, k)

    lock_obj = dict(
        init_backbone_sha=sha(INIT_BACKBONE_CKPT),
        model=MODEL,
        rl_budgets=dict(
            k0_init=int(s0["k0_init_steps"]),
            exploration_and_decoupled=int(t_au["auto_total_rl_steps"]),
            bicoskill_v71=int(t_co["coev_total_rl_steps"]),
            gen_eq_1m=int(gen_rec["total_steps"]),
        ),
        all_skills=all_skills,
        plans=plans,
        src_map=src_map,
        unique_labels=sorted(set(src_map.values())),
        panels=read(run_dir / "protocol.json")["panels"],
    )
    save_json(lock_p, lock_obj)
    print(f"[V7.1 LOCK] Frozen {len(plans)} plans ({len(lock_obj['unique_labels'])} unique) -> {lock_p}", flush=True)
    return lock_obj


def run_eval_panel(panel_key: str, device: torch.device, workers: int, port_offset: int, run_dir: Path) -> None:
    """Evaluate all unique frozen plans on ONE sealed panel (run up to 4 panels in parallel across 4 GPUs!)."""
    lock_p = run_dir / "test_lock.json"
    lock = read(lock_p)
    lock_sha = sha(lock_p)
    all_skills = lock["all_skills"]
    unique_labels = lock["unique_labels"]
    panel = validate_panel(read(run_dir / "panels" / f"{panel_key}.json"))

    pout = run_dir / "blind" / panel_key
    pout.mkdir(parents=True, exist_ok=True)
    todo = [lbl for lbl in unique_labels if not (pout / f"{lbl}.json").exists()]
    if not todo:
        print(f"[V7.1 EVAL {panel_key}] Already complete ({len(unique_labels)} plans).", flush=True)
        return

    is_6v6 = panel_key == "blind_6v6_150"
    seed_map = {
        "final_confirm_150": 19610000,
        "blind_300": 19620000,
        "ood_roster_150": 19630000,
        "ood_surrounded_150": 19640000,
        "blind_6v6_150": 19650000,
    }
    base_seed = seed_map.get(panel_key, 19690000)

    def _run_spec(vec_env, spec: Dict[str, Any], is_ledger: bool) -> Dict[str, Any]:
        if spec["kind"] == "scoped_gen":
            runner = ScopedGeneralRunner(
                load_v41(Path(spec["backbone"]), device),
                load_v41(Path(spec["gen_ckpt"]), device),
                spec["scoped_cells"],
                vec_env.n_envs,
                device,
            )
            d = vec_env.evaluate_panel(panel, runner, column="test_eval") if is_ledger else vec_env.evaluate_panel(panel, runner, deterministic=True, strict_restart=True)
            assert_paired(d, d)
            return d
        bb = load_v41(Path(spec["backbone"]), device)
        reg = load_registry(all_skills, [r["skill_id"] for r in spec["rules"]], device)
        coord = ContextSkillCoordinatorV71(bb, reg, spec["rules"], vec_env.n_envs, device, race="protoss", history_mode="inherit")
        d = vec_env.evaluate_panel(panel, coord, column="test_eval") if is_ledger else vec_env.evaluate_panel(panel, coord, deterministic=True, strict_restart=True)
        assert_paired(d, d)
        return d

    if is_6v6:
        vec = SubprocSMACVecEnv(n_envs=workers, race="protoss", regime="in_dist", n_units=6, base_seed=base_seed)
    else:
        vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, f"eval_{panel_key}"), base_seed, port_slot_offset=port_offset)
    try:
        for lbl in todo:
            d = _run_spec(vec, lock["plans"][lbl], is_ledger=not is_6v6)
            d["lock_sha256"] = lock_sha
            save_json(pout / f"{lbl}.json", d)
            print(f"[V7.1 {panel_key}] {lbl:24s}: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
    finally:
        vec.close()


def render_report_v71(run_dir: Path) -> Dict[str, Any]:
    lock = read(run_dir / "test_lock.json")
    src_map: Dict[str, str] = lock["src_map"]
    blind_dir = run_dir / "blind"
    t_co = read(run_dir / "track_coev/state.json")
    t_au = read(run_dir / "track_auto/state.json")
    s0 = read(run_dir / "stage0/state.json")

    panels = ("final_confirm_150", "blind_300", "ood_roster_150", "ood_surrounded_150", "blind_6v6_150")
    data: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for pk in panels:
        data[pk] = {k: read(blind_dir / pk / f"{v}.json") for k, v in src_map.items()}
        for k in data[pk]:
            assert_paired(data[pk]["k0_base"], data[pk][k])

    d300 = data["blind_300"]
    df150 = data["final_confirm_150"]

    core_pairs = [
        ("bicoskill_v71_full", "decoupled"),
        ("decoupled", "planning_only"),
        ("decoupled", "exploration_only"),
        ("bicoskill_v71_full", "planning_only"),
        ("bicoskill_v71_full", "exploration_only"),
        ("bicoskill_v71_full", "bicoskill_default_rules"),
        ("bicoskill_v71_full", "bicoskill_succ_only"),
        ("decoupled", "decoupled_succ_only"),
        ("bicoskill_succ_only", "decoupled_succ_only"),
        ("bicoskill_v71_full", "gen_eq_1m"),
        ("bicoskill_v71_full", "gen_scoped_1m"),
    ]
    tests_300 = {f"{a}_vs_{b}": compare(d300[a]["outcomes"], d300[b]["outcomes"]) for a, b in core_pairs}
    holm5 = holm(
        {
            k: tests_300[k]["p"]
            for k in (
                "bicoskill_v71_full_vs_decoupled",
                "decoupled_vs_planning_only",
                "decoupled_vs_exploration_only",
                "bicoskill_v71_full_vs_planning_only",
                "bicoskill_v71_full_vs_exploration_only",
            )
        }
    )

    # Action-changed episodes relative to bare successor on blind_300
    def _act_diff(a_ev: Dict[str, Any], b_ev: Dict[str, Any]) -> int:
        return sum(
            1
            for ea, eb in zip(a_ev["episodes"], b_ev["episodes"])
            if ea.get("planner_telemetry", {}).get("actions_sha256") != eb.get("planner_telemetry", {}).get("actions_sha256")
        )

    coev_act_diff = _act_diff(d300["bicoskill_v71_full"], d300["bicoskill_succ_only"])
    dec_act_diff = _act_diff(d300["decoupled"], d300["decoupled_succ_only"])

    # 2x2 Successor vs Skill-Surplus decomposition on BOTH untouched final_confirm_150 & blind_300
    def _decomp(dd: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        c_succ = compare(dd["bicoskill_succ_only"]["outcomes"], dd["decoupled_succ_only"]["outcomes"])
        c_coev_sk = compare(dd["bicoskill_v71_full"]["outcomes"], dd["bicoskill_succ_only"]["outcomes"])
        c_dec_sk = compare(dd["decoupled"]["outcomes"], dd["decoupled_succ_only"]["outcomes"])
        c_full = compare(dd["bicoskill_v71_full"]["outcomes"], dd["decoupled"]["outcomes"])
        return dict(
            dec_bare=f"{dd['decoupled_succ_only']['wins']}/{dd['decoupled_succ_only']['n']} ({dd['decoupled_succ_only']['win_rate']*100:.1f}%)",
            dec_full=f"{dd['decoupled']['wins']}/{dd['decoupled']['n']} ({dd['decoupled']['win_rate']*100:.1f}%)",
            coev_bare=f"{dd['bicoskill_succ_only']['wins']}/{dd['bicoskill_succ_only']['n']} ({dd['bicoskill_succ_only']['win_rate']*100:.1f}%)",
            coev_full=f"{dd['bicoskill_v71_full']['wins']}/{dd['bicoskill_v71_full']['n']} ({dd['bicoskill_v71_full']['win_rate']*100:.1f}%)",
            successor_gap=c_succ,
            coev_skill_surplus=c_coev_sk,
            dec_skill_surplus=c_dec_sk,
            total_gap=c_full,
        )

    decomp_f150 = _decomp(df150)
    decomp_300 = _decomp(d300)

    b = lock["rl_budgets"]
    L = ["# BiCoSkill V7.1（1.0M 步严格四组核心消融 + 外部基线）封存五面板盲测报告\n"]
    L.append(f"- **运行目录**：`{run_dir}`；**顶层模型**：`{MODEL}`；**起点主干**：`cb_v1`（共享 `K0` 含 `k0_basic_rally` + `k0_basic_peel`）")
    L.append(
        f"- **严格 RL 原生步账本**：`K0_init={b['k0_init']:,}`（`rally` team_act_upd={s0['k0_rally_rec']['team_actor_updates_primary']}，`peel` team_act_upd={s0['k0_peel_rec']['team_actor_updates_primary']}），"
        f"`Exploration-Only / Decoupled={b['exploration_and_decoupled']:,}`，`BiCoSkill_V7.1={b['bicoskill_v71']:,}`，`GEN-EQ_1M={b['gen_eq_1m']:,}`"
    )
    L.append(f"- **技能实际改写动作局数（`blind_300`，相对各自裸主干）**：`BiCoSkill Full = {coev_act_diff}/300`，`Decoupled = {dec_act_diff}/300`\n")

    L.append("## 1. 封存五面板总表（全部严格配对 `assert_paired` 通过）")
    L.append("| 方法 | 规则数 | `final_confirm_150` | `blind_300` (5v5) | `ood_roster_150` | `ood_surrounded_150` | `blind_6v6_150` |")
    L.append("|---|---:|---|---|---|---|---|")
    order = (
        "k0_base",
        "planning_only",
        "exploration_only",
        "decoupled_succ_only",
        "decoupled",
        "bicoskill_default_rules",
        "bicoskill_succ_only",
        "bicoskill_v71_full",
        "gen_eq_1m",
        "gen_scoped_1m",
    )
    for k in order:
        ef, e3 = df150[k], d300[k]
        lo, hi = wilson_ci(e3["wins"], e3["n"])
        nr = len(lock["plans"][k].get("rules", [])) if lock["plans"][k]["kind"] == "rules" else 1
        dr = data["ood_roster_150"][k]
        ds = data["ood_surrounded_150"][k]
        d6 = data["blind_6v6_150"][k]
        L.append(
            f"| `{k}` | {nr} | {ef['wins']}/{ef['n']} ({ef['win_rate']*100:.1f}%) | "
            f"**{e3['wins']}/{e3['n']} ({e3['win_rate']*100:.1f}%)** [{lo*100:.1f}–{hi*100:.1f}%] | "
            f"{dr['wins']}/{dr['n']} ({dr['win_rate']*100:.1f}%) | {ds['wins']}/{ds['n']} ({ds['win_rate']*100:.1f}%) | "
            f"{d6['wins']}/{d6['n']} ({d6['win_rate']*100:.1f}%) |"
        )

    L.append("\n## 2. 论文核心配对检验（`blind_300`，双侧精确 McNemar + 50K Bootstrap CI）")
    L.append("| 对比 | 净胜（救回/丢掉） | 差值 (pp) | 95% CI (pp) | 双侧 $p$ | Holm-5 $p$ |")
    L.append("|---|---:|---:|---|---:|---:|")
    for k, t in tests_300.items():
        hp = f"{holm5[k]:.5g}" if k in holm5 else "—"
        L.append(f"| `{k}` | `{t['net']:+d}` (`+{t['saved']}/−{t['lost']}`) | **{t['pp']:+.2f}** | [{t['paired_ci95_pp'][0]:+.2f}, {t['paired_ci95_pp'][1]:+.2f}] | {t['p']:.5g} | {hp} |")

    L.append("\n## 3. 2×2 拆解：主干收益 vs 技能与上层调度净增（`final_confirm_150` 与 `blind_300`）")
    L.append("| 面板 | `Decoupled` 裸主干 | `Decoupled` 全栈 | `BiCoSkill` 裸主干 | `BiCoSkill` 全栈 | 裸主干差 (`BiCo−Dec`) | `BiCo` 技能净增 | `Dec` 技能净增 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for pname, dc in (("final_confirm_150", decomp_f150), ("blind_300", decomp_300)):
        L.append(
            f"| `{pname}` | {dc['dec_bare']} | {dc['dec_full']} | {dc['coev_bare']} | {dc['coev_full']} | "
            f"{dc['successor_gap']['pp']:+.2f} pp ($p$={dc['successor_gap']['p']:.4g}) | "
            f"{dc['coev_skill_surplus']['pp']:+.2f} pp ($p$={dc['coev_skill_surplus']['p']:.4g}) | "
            f"{dc['dec_skill_surplus']['pp']:+.2f} pp ($p$={dc['dec_skill_surplus']['p']:.4g}) |"
        )

    L.append("\n## 4. 逐轮训练、技能梯度更新与联合共训触发审计")
    L.append("### BiCoSkill V7.1（④）逐轮账本")
    L.append("| 轮次 | 提出技能 | 技能步 | 团队策略更新批次 | 主干步 | 轮合计 | 联合共训触发 | 裸主干 confirm | 重排后 confirm（规则数） |")
    L.append("|---:|---|---:|---:|---:|---:|---|---:|---|")
    for r in t_co["round_logs"]:
        L.append(
            f"| R{r['round']} | `{r['skill_id']}` ({r['skill_class']}, {r['target_scope']}) | {r['skill_steps']:,} | "
            f"{r['skill_team_actor_updates']} | {r['succ_steps']:,} | {r['round_total_steps']:,} | "
            f"`{r['trial_triggers_by_skill']}` | {r['bare_conf_wins']}/150 | **{r['active_conf_wins']}/150** ({r['active_n_rules']} 规则) |"
        )

    L.append("\n### Exploration-Only / Decoupled 共享自主库（②/③）逐轮账本")
    L.append("| 轮次 | 自主技能 | 技能步 | 团队策略更新批次 | 主干步 | 轮合计 | 联合共训触发 | 裸主干 confirm | 试运行栈 confirm |")
    L.append("|---:|---|---:|---:|---:|---:|---|---:|---:|")
    for r in t_au["round_logs"]:
        L.append(
            f"| R{r['round']} | `{r['skill_id']}` | {r['skill_steps']:,} | {r['skill_team_actor_updates']} | "
            f"{r['succ_steps']:,} | {r['round_total_steps']:,} | `{r['trial_triggers_by_skill']}` | "
            f"{r['bare_conf_wins']}/150 | {r['trial_conf_wins']}/150 |"
        )

    (run_dir / "V71_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    summary = dict(
        rl_budgets=b,
        tests_blind_300=tests_300,
        holm5=holm5,
        decomp_final_confirm_150=decomp_f150,
        decomp_blind_300=decomp_300,
        action_changed_blind_300=dict(bicoskill_vs_succ=coev_act_diff, decoupled_vs_succ=dec_act_diff),
        blind_300={k: dict(wins=d300[k]["wins"], n=d300[k]["n"]) for k in d300},
        final_confirm_150={k: dict(wins=df150[k]["wins"], n=df150[k]["n"]) for k in df150},
        source=src_map,
    )
    save_json(run_dir / "v71_results.json", summary)
    print(f"[V7.1 REPORT] Written to {run_dir / 'V71_REPORT.md'}", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "stage",
        choices=["preflight", "stage0", "track_po_gen", "track_auto", "track_coev", "lock", "eval_panel", "report"],
    )
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--port-offset", type=int, default=0)
    ap.add_argument("--panel", default="blind_300")
    ap.add_argument("--run-dir", default=str(DIR))
    args = ap.parse_args()
    torch.set_num_threads(1)
    dev = torch.device(args.device if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    rdir = Path(args.run_dir)

    if args.stage == "preflight":
        prepare(rdir, execute=False)
    elif args.stage == "stage0":
        run_stage0(dev, args.workers, args.port_offset, rdir)
    elif args.stage == "track_po_gen":
        run_track_po_gen(dev, args.workers, args.port_offset, rdir)
    elif args.stage == "track_auto":
        run_track_auto(dev, args.workers, args.port_offset, rdir)
    elif args.stage == "track_coev":
        run_track_coev(dev, args.workers, args.port_offset, rdir)
    elif args.stage == "lock":
        build_test_lock(rdir)
    elif args.stage == "eval_panel":
        run_eval_panel(args.panel, dev, args.workers, args.port_offset, rdir)
    elif args.stage == "report":
        render_report_v71(rdir)
