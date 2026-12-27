"""BiCoSkill V6.2 Stages P1 -> P2 -> P3: Context Reorganization, Gap-Driven Exploration, & 2x2 Cross-Deployment.

Directly implements Mechanisms 1-3 & GPT's `20261217_v61_audit` (`REVIEW.md` §6 + `PLAN_OVERLAP.md`):
  - Reuses Stage P0's audited parent library `{BB, p1_xrole (A/AB), rally_team_dv}` & P0's dev panels
    (`p0_dev_explore_150` for discovery, `p0_dev_confirm_150` for independent P1 confirmation).
  - Stage P1 (Context-Conditioned Composition over Fixed Library):
      Compares on independent `p0_dev_confirm_150` (live SC2 execution, zero offline stitching!):
        * `P1_fixed_bb`       : bare frozen backbone
        * `P1_fixed_ab`       : V6.1 fixed deployment (AB on `balanced`)
        * `P1_fixed_rally_ab` : always Rally + AB on `spread_balanced`
        * `P1_stat_context`   : matched-information non-LLM shrunk statistical context selector
        * `P1_llm_context`    : real `gemini-4-neon-medium` context plan DSL (proposes up to 3 candidate
                                pre-call context plans on `dev_explore_150`, gated conservatively on
                                independent `dev_confirm_150`!)
  - Stage P2 (Four-Category Gap-Driven Demand vs Lowest-WR Demand):
      From identical parent library K1 with anonymous neutral prompt labels:
        * `D2_lowest_wr`      : coarse per-cell win-rate feedback ONLY (no 4-category gap matrix)
        * `D2_gap_old_tactic` : 4-category gap matrix + common_fail anatomy under OLD tactic `P1_fixed_ab`
        * `D2_gap_new_tactic` : 4-category gap matrix + common_fail anatomy under NEW tactic `P1_llm_context`
  - Stage P3 (2x2 Cross-Deployment + Strict Equal-Budget General & Pre-Registered Same-Scope General PPO):
      * Trains all distinct Round-2 contracts with exact matched total native budget (240K incl. bank scan),
        same seed, true deployed-team successor continuation, and counterfactual Delta-V!
      * Evaluates the full 2x2 Cross-Deployment matrix `{Old Tactic, New Context Tactic} x {None, +k2_old, +k2_new}`
        (+ `+k2_lowest_wr`) on a BRAND-NEW independent `v62_r2_confirm_150` panel (never reusing P1 confirm!).
      * Gives BOTH branches identical final context-replanning & confirmation opportunity, freezes `test_lock.json`,
        and evaluates ALL frozen systems (incl. `gen_eq_p3` AND live pre-registered `gen_scoped_eq`!) on:
          - `v62_blind_300`          (5v5 `in_dist`, 300 eps)
          - `v62_ood_roster_150`     (5v5 `ood_roster`, 150 eps)
          - `v62_ood_surrounded_150` (5v5 TRUE `ood_spawn_surrounded`, 150 eps)
          - `v62_blind_6v6_150`      (zero-shot 6v6 `in_dist`, 150 eps)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from jsonschema import Draft202012Validator

from paper_coev.coev_v41.networks_v41 import load_v41_model, train_v41_ppo
from paper_coev.coev_v5 import llm_driver
from paper_coev.coev_v5.ledger_env import LedgerEnv
from paper_coev.coev_v5.protocol_v5 import Exclusions, FROZEN, sha
from paper_coev.coev_v52.run_v52_coev_main import V52AlignedCombatEnv
from paper_coev.coev_v52b.stats import compare
from paper_coev.coev_v53.study_v53 import build_fresh_panel, plan_none, wilson_ci
from paper_coev.coev_v61.contracts_v61 import (
    CELLS,
    SKILL_CLASSES,
    functional_contract_schema,
    opening_cell_from_label,
    opening_info_from_obs,
    validate_contract_semantics,
)
from paper_coev.coev_v62.context_dsl import (
    compute_four_category_overlap,
    context_plan_schema,
    default_when_predicate,
    extract_opening_precall_features,
    statistical_context_selector,
    summarize_precall_feature_splits,
)
from paper_coev.coev_v62.coordinator_v62 import ContextSkillCoordinatorV62, RegisteredSkillV62
from paper_coev.coev_v62.p0_team_successor import (
    BACKBONE_CKPT,
    OUT_DIR as P0_DIR,
    P1_PRIM_CKPT,
    P1_SUPP_CKPT,
    p0_rally_contract,
    p1_xrole_contract,
    rule_a_balanced,
    rule_ab_balanced,
    rule_rally_spread_bal,
)
from paper_coev.coev_v62.team_trainer_v62 import (
    TeamAwareSkillTrainEnvV62,
    scan_counterfactual_bank,
    train_functional_skill_ppo_v62,
)
from paper_coev.config import ROOT
from paper_coev.protocol import assert_paired, digest, save_json, validate_panel
from paper_coev.vec_env import SubprocSMACVecEnv

RUNS = ROOT / "paper_coev/runs"
INIT_D0_JSON = RUNS / "bicoskill_v52_main_s1400/init_P0_D0.json"
DIR = RUNS / "bicoskill_v62_coev_s1720"
MODEL = "gemini-4-neon-medium"
CPU = torch.device("cpu")

R2_TOTAL_NATIVE = 240_000
R2_BANK_SIZE = 240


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
    ans = llm_driver.request(prompt, schema, out, provider="agy", model=MODEL, timeout=360)
    Draft202012Validator(schema).validate(ans)
    save_json(acc, dict(input=h, model=MODEL, answer=ans, attempt=out.name))
    return ans


class ScopedGeneralRunner:
    """Pre-registered live SC2 runner for `gen_scoped_eq` (GPT `REVIEW.md` §3).

    Uses `gen_model` when opening cell is inside `scoped_cells`, and frozen `backbone_model`
    otherwise — live SC2 execution with zero post-hoc stitching!
    """

    def __init__(
        self,
        backbone_model: torch.nn.Module,
        gen_model: torch.nn.Module,
        scoped_cells: Sequence[str],
        n_envs: int,
        device: torch.device = CPU,
        race: str = "protoss",
    ):
        self.backbone = backbone_model.eval()
        self.gen = gen_model.eval()
        self.scoped_cells = set(scoped_cells)
        self.n_envs = int(n_envs)
        self.device = device
        self.race = race
        self.n_agents = 0
        self.n_actions = 0
        self.h: Optional[torch.Tensor] = None
        self.last_act: Optional[torch.Tensor] = None
        self.use_gen: List[Optional[bool]] = [None] * self.n_envs
        self.opening_precall: List[Optional[Dict[str, Any]]] = [None] * self.n_envs
        self.act_hashers: List[Any] = [hashlib.sha256() for _ in range(self.n_envs)]

    def _ensure(self, n_agents: int, n_actions: int) -> None:
        if self.h is not None and self.n_agents == n_agents and self.n_actions == n_actions:
            return
        self.n_agents = int(n_agents)
        self.n_actions = int(n_actions)
        self.h = torch.zeros(1, self.n_envs, n_agents, int(self.backbone.hidden_dim), device=self.device)
        self.last_act = torch.zeros(self.n_envs, n_agents, n_actions, device=self.device)

    def reset_envs(self, env_indices: Sequence[int], obs_batch: np.ndarray, avail_batch: np.ndarray) -> None:
        self._ensure(int(obs_batch.shape[-2]), int(avail_batch.shape[-1]))
        assert self.h is not None and self.last_act is not None
        for b_i, w in enumerate(env_indices):
            w = int(w)
            self.h[:, w].zero_()
            self.last_act[w].zero_()
            f0 = extract_opening_precall_features(obs_batch[b_i], avail_batch[b_i], self.race)
            self.opening_precall[w] = f0
            self.use_gen[w] = f0["cell"] in self.scoped_cells
            self.act_hashers[w] = hashlib.sha256()

    @torch.no_grad()
    def act(
        self,
        obs_batch: np.ndarray,
        avail_batch: np.ndarray,
        env_indices: Sequence[int],
        deterministic: bool = True,
    ) -> np.ndarray:
        self._ensure(int(obs_batch.shape[-2]), int(avail_batch.shape[-1]))
        assert self.h is not None and self.last_act is not None
        ids_1 = torch.eye(self.n_agents, device=self.device)
        acts_out = np.zeros((len(env_indices), self.n_agents), dtype=np.int64)
        for b_i, w in enumerate(env_indices):
            w = int(w)
            obs = obs_batch[b_i]
            avail = avail_batch[b_i]
            mod = self.gen if self.use_gen[w] else self.backbone
            ot = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
            avt = torch.as_tensor(avail, dtype=torch.float32, device=self.device)
            acts_t, _, _, h_n, _ = mod.act_step(ot, avt, self.last_act[w], ids_1, self.h[:, w], deterministic=deterministic)
            self.h[:, w] = h_n
            acts = acts_t.detach().cpu().numpy().astype(np.int64)
            for ag in range(self.n_agents):
                if avail[ag, int(acts[ag])] < 0.5:
                    acts[ag] = int(np.argmax(avail[ag]))
            self.last_act[w] = F.one_hot(torch.as_tensor(acts, dtype=torch.long, device=self.device), num_classes=self.n_actions).float()
            self.act_hashers[w].update(acts.astype(np.int64).tobytes())
            acts_out[b_i] = acts
        return acts_out

    def on_terminal(self, env_idx: int, obs: np.ndarray, avail: Optional[np.ndarray] = None) -> None:
        return None

    def get_env_telemetry(self, env_idx: int) -> Dict[str, Any]:
        w = int(env_idx)
        f0 = self.opening_precall[w]
        return dict(
            opening_cell=str(f0["cell"]) if f0 else "",
            opening_precall_features=f0,
            used_gen_model=bool(self.use_gen[w]),
            skills_triggered=[],
            skill_events=[],
            n_skill_triggers=0,
            any_skill_triggered=False,
            actions_sha256=self.act_hashers[w].hexdigest()[:16],
        )


def prepare(run_dir: Path = DIR, execute: bool = True) -> Dict[str, Any]:
    for f, h in FROZEN.items():
        require(sha(f) == h, f"frozen file drifted: {f}")
    require((P0_DIR / "p0_summary.json").exists(), f"Stage P0 must finish first: {P0_DIR}")
    require(not run_dir.exists(), f"refuse to overwrite: {run_dir}")
    ex = Exclusions.historical()
    panels = {
        "r2_confirm_150": build_fresh_panel(ex, "v62_r2_confirm_150", 17200000, 150, regime="in_dist", n_units=5),
        "blind_300": build_fresh_panel(ex, "v62_blind_test_300", 17210000, 300, regime="in_dist", n_units=5),
        "ood_roster_150": build_fresh_panel(ex, "v62_ood_roster_150", 17220000, 150, regime="ood_roster", n_units=5),
        "ood_surrounded_150": build_fresh_panel(ex, "v62_ood_surrounded_150", 17230000, 150, regime="ood_spawn_surrounded", n_units=5),
        "blind_6v6_150": build_fresh_panel(ex, "v62_blind_6v6_150", 17240000, 150, regime="in_dist", n_units=6),
    }
    proto = dict(
        name="BiCoSkill_V6.2_Context_GapDriven_CrossDeploy",
        p0_source=str(P0_DIR),
        backbone=str(BACKBONE_CKPT),
        backbone_sha=sha(BACKBONE_CKPT),
        model=MODEL,
        history_excluded_count=len(ex.files),
        panels={k: p["sha256"] for k, p in panels.items()},
    )
    print("V6.2 P1-P3 preflight OK:", {k: (p["n_episodes"], p["sha256"][:12]) for k, p in panels.items()}, flush=True)
    if execute:
        run_dir.mkdir(parents=True, exist_ok=False)
        save_json(run_dir / "protocol.json", proto)
        for k, p in panels.items():
            save_json(run_dir / "panels" / f"{k}.json", p)
    return proto


def load_skill_registry(skill_specs: Dict[str, Dict[str, Any]], device: torch.device = CPU) -> Dict[str, RegisteredSkillV62]:
    reg: Dict[str, RegisteredSkillV62] = {}
    for sid, sp in skill_specs.items():
        pm = load_v41(Path(sp["primary_ckpt"]), device)
        sm = load_v41(Path(sp["support_ckpt"]), device) if sp.get("support_ckpt") else None
        reg[sid] = RegisteredSkillV62(sid, sp["contract"], pm, sm)
    return reg


def eval_rules(
    vec: LedgerEnv,
    panel: Dict[str, Any],
    skill_specs: Dict[str, Dict[str, Any]],
    rules: Sequence[Dict[str, Any]],
    column: str,
    backbone_path: Path = BACKBONE_CKPT,
) -> Dict[str, Any]:
    bb = load_v41(backbone_path, CPU)
    needed_ids = {r["skill_id"] for r in rules}
    reg = load_skill_registry({k: skill_specs[k] for k in needed_ids}, CPU)
    coord = ContextSkillCoordinatorV62(bb, reg, rules, vec.n_envs, CPU, race="protoss", history_mode="inherit")
    d = vec.evaluate_panel(panel, coord, column=column)
    assert_paired(d, d)
    require(d["panel_sha256"] == panel["sha256"] and len(d["episodes"]) == panel["n_episodes"], "panel mismatch")
    return d


def multi_context_plans_schema(available_skill_ids: Sequence[str]) -> Dict[str, Any]:
    """Schema allowing LLM to propose 1..3 distinct candidate context-conditioned plans for confirmation."""
    single = context_plan_schema(available_skill_ids)
    return {
        "type": "object",
        "properties": {
            "analysis": {"type": "string", "minLength": 15},
            "candidate_plans": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "items": single,
            },
        },
        "required": ["analysis", "candidate_plans"],
        "additionalProperties": False,
    }


def sanitize_context_rules(rules: Sequence[Dict[str, Any]], skill_specs: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Enforce semantic compatibility of `support_mode` with each skill's class."""
    out: List[Dict[str, Any]] = []
    for r in rules:
        rc = json.loads(json.dumps(r))
        sc = skill_specs[rc["skill_id"]]["contract"]["skill_class"]
        if sc != "cross_role_parallel":
            rc["support_mode"] = "none"
        # Ensure min <= max on numeric bounds
        w = rc["when"]
        if float(w["min_spread"]) > float(w["max_spread"]):
            w["min_spread"], w["max_spread"] = w["max_spread"], w["min_spread"]
        if float(w["min_isolated_dist"]) > float(w["max_isolated_dist"]):
            w["min_isolated_dist"], w["max_isolated_dist"] = w["max_isolated_dist"], w["min_isolated_dist"]
        if int(w["min_melee_count"]) > int(w["max_melee_count"]):
            w["min_melee_count"], w["max_melee_count"] = w["max_melee_count"], w["min_melee_count"]
        if int(w["min_rare_count"]) > int(w["max_rare_count"]):
            w["min_rare_count"], w["max_rare_count"] = w["max_rare_count"], w["min_rare_count"]
        out.append(rc)
    return out


def train_r2_skill_v62(
    tag: str,
    contract: Dict[str, Any],
    successor_specs: Dict[str, Dict[str, Any]],
    successor_rules: Sequence[Dict[str, Any]],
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

    bb_gpu = load_v41(BACKBONE_CKPT, device)
    needed_ids = {r["skill_id"] for r in successor_rules}
    succ_reg = load_skill_registry({k: successor_specs[k] for k in needed_ids}, device)
    is_xrole_sep = (
        contract["skill_class"] == "cross_role_parallel"
        and bool(contract["roles"]["train_support_separately"])
        and contract["roles"]["support_mode"] != "none"
    )
    use_local_warmup = 36_000 if contract["skill_class"] == "opening_pre" else 0

    vec = LedgerEnv(workers, run_dir / f"native_train_{tag}", seed + 11)
    try:
        bank = scan_counterfactual_bank(
            vec,
            bb_gpu,
            succ_reg,
            successor_rules,
            contract["target_scope"],
            bank_size=R2_BANK_SIZE,
            seed=seed + 50_000,
            device=device,
        )
        save_json(out_dir / "bank_summary.json", {k: v for k, v in bank.items() if k not in ("fail_bank", "win_bank", "all_bank")})
        rem = max(80_000, int(total_native_budget) - int(bank["steps_scanned"]))
        if is_xrole_sep:
            p_budget = int(round(rem * 2.0 / 3.0))
            s_budget = int(rem - p_budget)
        else:
            p_budget = rem
            s_budget = 0

        env_p = TeamAwareSkillTrainEnvV62(
            vec,
            bb_gpu,
            contract,
            successor_registry=succ_reg,
            successor_rules=successor_rules,
            train_role="primary",
            counterfactual_bank=bank,
            fail_sample_prob=0.60,
            delta_v_weight=1.0,
            coord_cost_weight=0.015,
            device=device,
            seed=seed + 17,
        )
        sum_p = train_functional_skill_ppo_v62(
            env_p,
            BACKBONE_CKPT,
            out_dir / "primary",
            f"{tag}_P",
            total_skill_steps=131_072,
            max_total_native_steps=p_budget,
            local_warmup_native_steps=use_local_warmup,
            seed=seed + 31,
            device=device,
        )
        support_ckpt = None
        sum_s = None
        if is_xrole_sep and s_budget > 0:
            prim_gpu = load_v41(Path(sum_p["ckpt"]), device)
            env_s = TeamAwareSkillTrainEnvV62(
                vec,
                bb_gpu,
                contract,
                successor_registry=succ_reg,
                successor_rules=successor_rules,
                train_role="support",
                partner_model=prim_gpu,
                counterfactual_bank=bank,
                fail_sample_prob=0.60,
                delta_v_weight=1.0,
                coord_cost_weight=0.015,
                device=device,
                seed=seed + 57,
            )
            sum_s = train_functional_skill_ppo_v62(
                env_s,
                BACKBONE_CKPT,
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
        backbone_sha=sha(BACKBONE_CKPT),
        primary_ckpt=sum_p["ckpt"],
        primary_sha=sum_p["final_sha"],
        support_ckpt=support_ckpt,
        support_sha=sha(Path(support_ckpt)) if support_ckpt else None,
        bank_steps=int(bank["steps_scanned"]),
        ledger=led,
        total_native_steps=int(sum(led.values())),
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
            f"v62_{tag}",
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
            log_interval_updates=20,
        )
        led = vec.counts()
        rec = dict(tag=tag, ckpt=str(out_dir / "model_final.pt"), final_sha=sha(out_dir / "model_final.pt"), ledger=led, total_steps=sum(led.values()))
        save_json(rec_p, rec)
        return rec
    finally:
        vec.close()


def run_all(device: torch.device, workers: int = 16, run_dir: Path = DIR) -> Dict[str, Any]:
    if not run_dir.exists():
        prepare(run_dir, execute=True)

    p0_sum = read(P0_DIR / "p0_summary.json")
    p_exp = validate_panel(read(P0_DIR / "panels/p0_dev_explore_150.json"))
    p_conf1 = validate_panel(read(P0_DIR / "panels/p0_dev_confirm_150.json"))
    p_conf2 = validate_panel(read(run_dir / "panels/r2_confirm_150.json"))

    # Parent skill library K1: {p1_xrole_peel_screen (A/AB), rally_team_dv}
    rally_ckpt = p0_sum["trt"]["ckpt"]
    c_xrole = p1_xrole_contract()
    c_rally = dict(p0_rally_contract(), skill_name="rally_team_dv")
    lib_k1: Dict[str, Dict[str, Any]] = {
        "p1_xrole_peel_screen": dict(contract=c_xrole, primary_ckpt=str(P1_PRIM_CKPT), support_ckpt=str(P1_SUPP_CKPT)),
        "rally_team_dv": dict(contract=c_rally, primary_ckpt=str(rally_ckpt), support_ckpt=None),
    }

    # Load P0 explore & confirm evals (strictly separated: explore = discovery, confirm1 = independent P1 gate!)
    ev_exp = {k: read(P0_DIR / f"evals/explore_150_{k}.json") for k in ("BB", "A", "AB", "RALLY_TEAM_DV_AB")}
    ev_c1 = {k: read(P0_DIR / f"evals/confirm_150_{k}.json") for k in ("BB", "A", "AB", "RALLY_TEAM_DV_AB")}

    # =====================================================================
    # STAGE P1: Fixed-Library Context Reorganization (Fixed vs Stat vs Real LLM)
    # =====================================================================
    ov_p1_exp = compute_four_category_overlap(ev_exp, newest_key="RALLY_TEAM_DV_AB")
    splits_p1_exp = dict(
        A_vs_BB=summarize_precall_feature_splits(ev_exp["BB"], ev_exp["A"], CELLS),
        AB_vs_A=summarize_precall_feature_splits(ev_exp["A"], ev_exp["AB"], ["compact_balanced", "spread_balanced"]),
        RALLY_vs_AB=summarize_precall_feature_splits(ev_exp["AB"], ev_exp["RALLY_TEAM_DV_AB"], ["spread_balanced"]),
    )

    # 1) Matched-information non-LLM statistical context selector (fit strictly on explore_150 vs incumbent AB!)
    stat_cands = {
        "A": (ev_exp["A"], rule_a_balanced()),
        "RALLY": (ev_exp["RALLY_TEAM_DV_AB"], rule_rally_spread_bal("rally_team_dv", False)),
    }
    stat_plan = statistical_context_selector(ev_exp["AB"], stat_cands, min_bucket_n=8, shrinkage_prior=4.0, min_shrunk_net=0.03)
    # Keep incumbent AB on cells where statistical selector chose `keep_incumbent` (and underneath RALLY!)
    stat_rules = list(stat_plan["rules"])
    covered_xrole_cells = {c for r in stat_rules if r["skill_id"] == "p1_xrole_peel_screen" for c in r["when"]["cells"]}
    rem_bal = [c for c in ("compact_balanced", "spread_balanced") if c not in covered_xrole_cells]
    if rem_bal:
        stat_rules.append(dict(rule_ab_balanced(), rule_id="stat_keep_ab_rem", when=default_when_predicate(rem_bal)))
    stat_plan["rules"] = sanitize_context_rules(stat_rules, lib_k1)
    save_json(run_dir / "decisions/p1_stat_plan.json", stat_plan)

    # 2) Real LLM Context Reorganization (proposes 1..3 candidate plans strictly from explore_150!)
    p1_prompt = (
        "You are the upper-level tactical coordinator in BiCoSkill V6.2 (SMACv2 Protoss 5v5).\n"
        "You have a frozen skill library K1 with two learned functional skills:\n"
        "  - `p1_xrole_peel_screen` (cross_role_parallel): mid-battle pressured ranged disengage (`support_mode='none'` = A solo, "
        "`'nearest_melee'` = AB with closest Zealot screening, etc.).\n"
        "  - `rally_team_dv` (opening_pre): opening rally before first contact (`support_mode='none'`).\n"
        "You are given ONLY `dev_explore_150` paired results: the 4-category overlap matrix (`all_solve`, `partial_solve`, "
        "`new_only_solve`, `common_fail`) AND strictly pre-call observable feature split tables (`by_cell`, `by_spread`, "
        "`by_isolated_dist`, `by_midline_margin`, `by_rare_count`, `by_melee_count`, `by_enemy_visible_t0`).\n"
        "Design 2 or 3 distinct, parsimonious executable ContextPlans to be tested on an independent confirmation set:\n"
        "  - Each rule specifies `skill_id`, `support_mode`, `reset_successor_gru`, and pre-call `when` predicates.\n"
        "  - You MAY dispatch DIFFERENT `support_mode` for `p1_xrole_peel_screen` in different cells (e.g., `none` on compact_balanced, "
        "`nearest_melee` on spread_balanced) and gate `rally_team_dv` ONLY to pre-call conditions where saved > lost!\n"
        "  - Avoid overfitting tiny buckets (n < 8); prefer clean, physically meaningful predicates.\n"
        "Output JSON only. No tools, files, commands, or web.\n"
        + json.dumps(dict(overlap=ov_p1_exp, precall_splits=splits_p1_exp), sort_keys=True)
    )
    p1_llm_raw = ask_llm("p1_context_plans", p1_prompt, multi_context_plans_schema(list(lib_k1.keys())), run_dir=run_dir)
    save_json(run_dir / "decisions/p1_llm_candidates.json", p1_llm_raw)

    # Live SC2 evaluation of `stat_plan` + LLM candidate plans on BOTH `dev_explore_150` and independent `dev_confirm_150`!
    p1_cand_rules: Dict[str, List[Dict[str, Any]]] = {"stat_context": stat_plan["rules"]}
    for idx, cp in enumerate(p1_llm_raw["candidate_plans"]):
        p1_cand_rules[f"llm_cand_{idx}"] = sanitize_context_rules(cp["rules"], lib_k1)

    p1_dir = run_dir / "p1_evals"
    p1_dir.mkdir(exist_ok=True)
    needed_p1 = [
        (pk, pnl, name)
        for pk, pnl in (("explore_150", p_exp), ("confirm1_150", p_conf1))
        for name in p1_cand_rules
        if not (p1_dir / f"{pk}_{name}.json").exists()
    ]
    if needed_p1:
        vec = LedgerEnv(workers, run_dir / "native_p1_eval", 17205000)
        try:
            for pk, pnl, name in needed_p1:
                d = eval_rules(vec, pnl, lib_k1, p1_cand_rules[name], "dev_eval")
                save_json(p1_dir / f"{pk}_{name}.json", d)
                print(f"[V6.2 P1 {pk}] {name:16s}: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
            save_json(run_dir / "native_p1_eval/steps.json", vec.counts())
        finally:
            vec.close()

    # Independent confirmation gate on `p0_dev_confirm_150` vs incumbent `AB`!
    ab_c1 = ev_c1["AB"]
    stat_c1 = read(p1_dir / "confirm1_150_stat_context.json")
    best_llm_name = "keep_ab"
    best_llm_rules: List[Dict[str, Any]] = [rule_ab_balanced()]
    best_llm_net = 0
    best_llm_c1 = ab_c1
    best_llm_exp = ev_exp["AB"]
    p1_confirm_rows = dict(
        BB=dict(wins=ev_c1["BB"]["wins"], vs_AB=compare(ev_c1["BB"]["outcomes"], ab_c1["outcomes"])),
        A=dict(wins=ev_c1["A"]["wins"], vs_AB=compare(ev_c1["A"]["outcomes"], ab_c1["outcomes"])),
        AB=dict(wins=ab_c1["wins"], vs_AB=compare(ab_c1["outcomes"], ab_c1["outcomes"])),
        RALLY_AB=dict(wins=ev_c1["RALLY_TEAM_DV_AB"]["wins"], vs_AB=compare(ev_c1["RALLY_TEAM_DV_AB"]["outcomes"], ab_c1["outcomes"])),
        stat_context=dict(wins=stat_c1["wins"], vs_AB=compare(stat_c1["outcomes"], ab_c1["outcomes"])),
    )
    for idx in range(len(p1_llm_raw["candidate_plans"])):
        nm = f"llm_cand_{idx}"
        ec = read(p1_dir / f"confirm1_150_{nm}.json")
        cmp = compare(ec["outcomes"], ab_c1["outcomes"])
        p1_confirm_rows[nm] = dict(wins=ec["wins"], vs_AB=cmp, n_rules=len(p1_cand_rules[nm]))
        if cmp["net"] > best_llm_net:
            best_llm_net = int(cmp["net"])
            best_llm_name = nm
            best_llm_rules = p1_cand_rules[nm]
            best_llm_c1 = ec
            best_llm_exp = read(p1_dir / f"explore_150_{nm}.json")

    p1_reorg_changed = digest(best_llm_rules) != digest([rule_ab_balanced()])
    # Also keep best LLM candidate even if tied (labeled strictly as diagnostic if net <= 0)
    save_json(
        run_dir / "decisions/p1_selected.json",
        dict(
            selected_name=best_llm_name,
            reorganized_vs_ab=p1_reorg_changed,
            confirm1_net_vs_ab=best_llm_net,
            rules=best_llm_rules,
            confirm1_table=p1_confirm_rows,
        ),
    )
    print(
        f"[V6.2 P1 CONFIRMED] selected={best_llm_name} ({best_llm_c1['wins']}/150, net_vs_AB={best_llm_net:+d}) | "
        f"stat={stat_c1['wins']}/150 | AB={ab_c1['wins']}/150 | changed={p1_reorg_changed}",
        flush=True,
    )

    # =====================================================================
    # STAGE P2: Gap-Driven Demand vs Lowest-WR Demand (Neutral Labels!)
    # =====================================================================
    # Build three strictly controlled demand prompts (anonymous neutral tags: T1, T2, T3!)
    def _cell_wr_summary(ev: Dict[str, Any]) -> Dict[str, Any]:
        out = {}
        for c in CELLS:
            sub = [e for e in ev["episodes"] if opening_cell_from_label(e["opening_regime"]) == c]
            w = sum(int(e["won"]) for e in sub)
            out[c] = dict(n=len(sub), wins=w, losses=len(sub) - w, win_rate=round(w / max(1, len(sub)), 4))
        return out

    # D2_lowest_wr (Ablation: coarse per-cell win rate ONLY under fixed AB)
    prompt_lwr = (
        "You are an upper-level planner in SMACv2 Protoss 5v5 proposing ONE executable functional skill contract "
        "from {opening_pre, role_specialist, cross_role_parallel, phased_handover}.\n"
        "You are given the current team's per-cell win rates on `dev_explore_150`.\n"
        "Semantic rules:\n"
        "  - opening_pre: trigger='opening_spread', primary_role='all_allies', support_mode='none'\n"
        "  - role_specialist: trigger in {'pressured_ranged','ranged_on_contact'}, primary_role in {'pressured_ranged','all_ranged','all_melee'}, support_mode='none'\n"
        "  - cross_role_parallel: trigger='pressured_ranged', primary_role='pressured_ranged', support_mode in {'none','nearest_melee','nearest_ally','all_melee'}\n"
        "  - phased_handover: trigger in {'first_contact_window','endgame_low_count'}, primary_role='all_allies', support_mode='none'\n"
        "Keep `focused_workers` in {8,12} and `reset_successor_gru=false` unless clearly justified. Output JSON only.\n"
        + json.dumps(dict(task_id="T1", overall_wins=ev_exp["AB"]["wins"], overall_n=150, by_cell=_cell_wr_summary(ev_exp["AB"])), sort_keys=True)
    )
    d2_lwr = ask_llm("d2_lowest_wr", prompt_lwr, functional_contract_schema(list(SKILL_CLASSES)), run_dir=run_dir)
    validate_contract_semantics(d2_lwr)

    # D2_gap_old (Ablation: 4-category gap matrix under fixed old tactic AB)
    ov_old = compute_four_category_overlap({k: ev_exp[k] for k in ("BB", "A", "AB", "RALLY_TEAM_DV_AB")}, newest_key="RALLY_TEAM_DV_AB")
    prompt_gap_old = (
        "You are an upper-level planner in BiCoSkill V6.2 (SMACv2 Protoss 5v5) proposing ONE NEW complementary "
        "functional skill contract from {opening_pre, role_specialist, cross_role_parallel, phased_handover}.\n"
        "Your current active team already deploys `p1_xrole_peel_screen` (AB on balanced) and has `rally_team_dv` in library.\n"
        "Focus strictly on `common_fail` (episodes that ALL existing library skills fail to solve!) and its battle anatomy "
        "(`close_losses_ret12p`, `mean_first_death_step`, `mean_engage_spread`, `mean_multi_drop`, `mean_rare_count`).\n"
        "Do NOT repeat an already-covered mechanism; target the largest unsolved `common_fail` capability gap!\n"
        "Semantic rules:\n"
        "  - opening_pre: trigger='opening_spread', primary_role='all_allies', support_mode='none'\n"
        "  - role_specialist: trigger in {'pressured_ranged','ranged_on_contact'}, primary_role in {'pressured_ranged','all_ranged','all_melee'}, support_mode='none'\n"
        "  - cross_role_parallel: trigger='pressured_ranged', primary_role='pressured_ranged', support_mode in {'none','nearest_melee','nearest_ally','all_melee'}\n"
        "  - phased_handover: trigger in {'first_contact_window','endgame_low_count'}, primary_role='all_allies', support_mode='none'\n"
        "Keep `focused_workers` in {8,12}. Output JSON only.\n"
        + json.dumps(
            dict(
                task_id="T2",
                active_plan_rules=[rule_ab_balanced()],
                four_category_overlap={k: v for k, v in ov_old.items() if k not in ("common_fail_indices", "new_only_indices")},
            ),
            sort_keys=True,
        )
    )
    d2_gap_old = ask_llm("d2_gap_old_tactic", prompt_gap_old, functional_contract_schema(list(SKILL_CLASSES)), run_dir=run_dir)
    validate_contract_semantics(d2_gap_old)

    # D2_gap_new (Full BiCoSkill: 4-category gap matrix under REORGANIZED context tactic P1!)
    ov_new = compute_four_category_overlap(
        dict(BB=ev_exp["BB"], A=ev_exp["A"], AB=ev_exp["AB"], RALLY=ev_exp["RALLY_TEAM_DV_AB"], ACTIVE_P1=best_llm_exp),
        newest_key="ACTIVE_P1",
    )
    prompt_gap_new = (
        "You are an upper-level planner in BiCoSkill V6.2 (SMACv2 Protoss 5v5) proposing ONE NEW complementary "
        "functional skill contract from {opening_pre, role_specialist, cross_role_parallel, phased_handover}.\n"
        "Your active team runs the context-conditioned plan listed in `active_plan_rules` over library K1.\n"
        "Focus strictly on `common_fail` (episodes that ALL existing library skills AND the active plan still fail!) "
        "and its battle anatomy (`close_losses_ret12p`, `mean_first_death_step`, `mean_engage_spread`, `mean_multi_drop`, `mean_rare_count`).\n"
        "Do NOT repeat an already-covered mechanism; target the largest unsolved `common_fail` capability gap that will complement `active_plan_rules`!\n"
        "Semantic rules:\n"
        "  - opening_pre: trigger='opening_spread', primary_role='all_allies', support_mode='none'\n"
        "  - role_specialist: trigger in {'pressured_ranged','ranged_on_contact'}, primary_role in {'pressured_ranged','all_ranged','all_melee'}, support_mode='none'\n"
        "  - cross_role_parallel: trigger='pressured_ranged', primary_role='pressured_ranged', support_mode in {'none','nearest_melee','nearest_ally','all_melee'}\n"
        "  - phased_handover: trigger in {'first_contact_window','endgame_low_count'}, primary_role='all_allies', support_mode='none'\n"
        "Keep `focused_workers` in {8,12}. Output JSON only.\n"
        + json.dumps(
            dict(
                task_id="T3",
                active_plan_rules=best_llm_rules,
                four_category_overlap={k: v for k, v in ov_new.items() if k not in ("common_fail_indices", "new_only_indices")},
            ),
            sort_keys=True,
        )
    )
    d2_gap_new = ask_llm("d2_gap_new_tactic", prompt_gap_new, functional_contract_schema(list(SKILL_CLASSES)), run_dir=run_dir)
    validate_contract_semantics(d2_gap_new)

    save_json(run_dir / "decisions/p2_demands.json", dict(lowest_wr=d2_lwr, gap_old=d2_gap_old, gap_new=d2_gap_new))
    print(
        f"[V6.2 P2 DEMANDS] LWR=({d2_lwr['skill_class']},{d2_lwr['target_scope']},{d2_lwr['trigger']['kind']}) | "
        f"GAP_OLD=({d2_gap_old['skill_class']},{d2_gap_old['target_scope']},{d2_gap_old['trigger']['kind']}) | "
        f"GAP_NEW=({d2_gap_new['skill_class']},{d2_gap_new['target_scope']},{d2_gap_new['trigger']['kind']})",
        flush=True,
    )

    # =====================================================================
    # STAGE P3: Train Distinct R2 Skills + Equal-Budget General PPO + 2x2 Cross-Deployment
    # =====================================================================
    # Deduplicate exact executable contracts + successor plan so identical training jobs run once
    def _exec_sig(c: Dict[str, Any], succ_rules: Sequence[Dict[str, Any]]) -> str:
        core = {k: v for k, v in c.items() if k not in ("need", "expected_team_change", "skill_name")}
        return digest([core, list(succ_rules)])

    demand_jobs = [
        ("r2_lowest_wr", d2_lwr, [rule_ab_balanced()]),
        ("r2_gap_old", d2_gap_old, [rule_ab_balanced()]),
        ("r2_gap_new", d2_gap_new, best_llm_rules),
    ]
    trained_by_sig: Dict[str, Dict[str, Any]] = {}
    r2_recs: Dict[str, Dict[str, Any]] = {}
    for tag, ctr, succ_r in demand_jobs:
        sig = _exec_sig(ctr, succ_r)
        if sig in trained_by_sig:
            r2_recs[tag] = trained_by_sig[sig]
        else:
            rec = train_r2_skill_v62(tag, ctr, lib_k1, succ_r, R2_TOTAL_NATIVE, 17250000, device, workers, run_dir)
            trained_by_sig[sig] = rec
            r2_recs[tag] = rec

    # Train exact total-budget general PPO matching (P0 Rally_team_dv + P3 R2_gap_new) native steps!
    p0_rally_steps = int(p0_sum["trt"]["total_native_steps"])
    tot_v62_steps = p0_rally_steps + int(r2_recs["r2_gap_new"]["total_native_steps"])
    gen_p3 = train_general_continuation("gen_eq_p3", tot_v62_steps, 17260000, device, workers, run_dir)

    # Assemble expanded library K2
    lib_k2 = dict(lib_k1)
    for tag in ("r2_lowest_wr", "r2_gap_old", "r2_gap_new"):
        rec = r2_recs[tag]
        c_copy = dict(rec["contract"], skill_name=tag)
        lib_k2[tag] = dict(contract=c_copy, primary_ckpt=rec["primary_ckpt"], support_ckpt=rec["support_ckpt"])

    def _rule_for_r2(tag: str) -> Dict[str, Any]:
        ctr = lib_k2[tag]["contract"]
        sc = ctr["target_scope"]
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
        sup = ctr["roles"]["support_mode"] if ctr["skill_class"] == "cross_role_parallel" else "none"
        return dict(
            rule_id=f"rule_{tag}",
            skill_id=tag,
            support_mode=sup,
            reset_successor_gru=bool(ctr["handover"]["reset_successor_gru"]),
            when=w,
        )

    # 2x2 Cross-Deployment Matrix on BRAND-NEW `v62_r2_confirm_150`!
    old_base_rules = [rule_ab_balanced()]
    new_base_rules = list(best_llm_rules)
    cross_plans: Dict[str, List[Dict[str, Any]]] = {
        "old_none": old_base_rules,
        "old_plus_lwr": [_rule_for_r2("r2_lowest_wr"), *old_base_rules],
        "old_plus_gap_old": [_rule_for_r2("r2_gap_old"), *old_base_rules],
        "old_plus_gap_new": [_rule_for_r2("r2_gap_new"), *old_base_rules],
        "new_none": new_base_rules,
        "new_plus_gap_old": [_rule_for_r2("r2_gap_old"), *new_base_rules],
        "new_plus_gap_new": [_rule_for_r2("r2_gap_new"), *new_base_rules],
    }

    c2_dir = run_dir / "confirm2_evals"
    c2_dir.mkdir(exist_ok=True)
    # Deduplicate identical rule lists on confirm2
    c2_sig_map: Dict[str, str] = {}
    c2_src: Dict[str, str] = {}
    for nm in sorted(cross_plans.keys()):
        sg = digest(cross_plans[nm])
        c2_src[nm] = c2_sig_map.setdefault(sg, nm)
    unique_c2 = sorted(set(c2_src.values()))
    missing_c2 = [nm for nm in unique_c2 if not (c2_dir / f"{nm}.json").exists()]
    if missing_c2:
        vec = LedgerEnv(workers, run_dir / "native_confirm2", 17270000)
        try:
            for nm in missing_c2:
                d = eval_rules(vec, p_conf2, lib_k2, cross_plans[nm], "dev_eval")
                save_json(c2_dir / f"{nm}.json", d)
                print(f"[V6.2 confirm2] {nm:18s}: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
            save_json(run_dir / "native_confirm2/steps.json", vec.counts())
        finally:
            vec.close()

    c2_evs = {nm: read(c2_dir / f"{c2_src[nm]}.json") for nm in cross_plans}
    cross_summary = {
        nm: dict(
            wins=c2_evs[nm]["wins"],
            n=c2_evs[nm]["n"],
            vs_old_none=compare(c2_evs[nm]["outcomes"], c2_evs["old_none"]["outcomes"]),
            vs_new_none=compare(c2_evs[nm]["outcomes"], c2_evs["new_none"]["outcomes"]),
        )
        for nm in cross_plans
    }
    save_json(run_dir / "decisions/p3_cross_confirm2.json", cross_summary)

    # Equal conservative confirmation gate for EVERY branch on `r2_confirm_150`!
    def _gate(base_nm: str, cand_nm: str) -> List[Dict[str, Any]]:
        cmp = compare(c2_evs[cand_nm]["outcomes"], c2_evs[base_nm]["outcomes"])
        return cross_plans[cand_nm] if cmp["net"] > 0 else cross_plans[base_nm]

    final_lwr_rules = _gate("old_none", "old_plus_lwr")
    final_gap_old_rules = _gate("old_none", "old_plus_gap_old")
    final_full_rules = _gate("new_none", "new_plus_gap_new")

    # Freeze ALL final plans BEFORE touching sealed blind panels!
    lock_p = run_dir / "test_lock.json"
    lock_obj = dict(
        backbone_sha=sha(BACKBONE_CKPT),
        p1_reorganized=p1_reorg_changed,
        r2_adopted_lwr=digest(final_lwr_rules) != digest(old_base_rules),
        r2_adopted_gap_old=digest(final_gap_old_rules) != digest(old_base_rules),
        r2_adopted_full=digest(final_full_rules) != digest(new_base_rules),
        plans=dict(
            backbone_base=dict(kind="rules", backbone=str(BACKBONE_CKPT), rules=[]),
            gen_eq_p3=dict(kind="rules", backbone=gen_p3["ckpt"], rules=[]),
            gen_scoped_eq=dict(kind="scoped_gen", backbone=str(BACKBONE_CKPT), gen_ckpt=gen_p3["ckpt"], scoped_cells=["compact_balanced", "spread_balanced"]),
            p1_fixed_ab=dict(kind="rules", backbone=str(BACKBONE_CKPT), rules=old_base_rules),
            p1_fixed_rally_ab=dict(kind="rules", backbone=str(BACKBONE_CKPT), rules=[rule_rally_spread_bal("rally_team_dv", False), rule_ab_balanced()]),
            p1_stat_context=dict(kind="rules", backbone=str(BACKBONE_CKPT), rules=stat_plan["rules"]),
            p1_llm_context=dict(kind="rules", backbone=str(BACKBONE_CKPT), rules=new_base_rules),
            p3_lowest_wr=dict(kind="rules", backbone=str(BACKBONE_CKPT), rules=final_lwr_rules),
            p3_gap_old_tactic=dict(kind="rules", backbone=str(BACKBONE_CKPT), rules=final_gap_old_rules),
            bicoskill_v62_full=dict(kind="rules", backbone=str(BACKBONE_CKPT), rules=final_full_rules),
        ),
        panels=read(run_dir / "protocol.json")["panels"],
    )
    if not lock_p.exists():
        save_json(lock_p, lock_obj)
    lock = read(lock_p)
    lock_sha = sha(lock_p)

    # Deduplicate identical frozen plans so identical configs run once!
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
            if is_ledger:
                d = vec_env.evaluate_panel(panel, runner, column="test_eval")
            else:
                d = vec_env.evaluate_panel(panel, runner, deterministic=True, strict_restart=True)
            assert_paired(d, d)
            return d
        bb = load_v41(Path(spec["backbone"]), CPU)
        needed = {r["skill_id"] for r in spec["rules"]}
        reg = load_skill_registry({k: lib_k2[k] for k in needed}, CPU)
        coord = ContextSkillCoordinatorV62(bb, reg, spec["rules"], vec_env.n_envs, CPU, race="protoss", history_mode="inherit")
        if is_ledger:
            d = vec_env.evaluate_panel(panel, coord, column="test_eval")
        else:
            d = vec_env.evaluate_panel(panel, coord, deterministic=True, strict_restart=True)
        assert_paired(d, d)
        return d

    blind_dir = run_dir / "blind"
    blind_dir.mkdir(exist_ok=True)
    vec5 = LedgerEnv(workers, run_dir / "native_blind_5v5", 17290000)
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
                print(f"[V6.2 {pkey}] {lbl:20s}: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
        save_json(run_dir / "native_blind_5v5/steps.json", vec5.counts())
    finally:
        vec5.close()

    # Zero-shot 6v6
    p6 = validate_panel(read(run_dir / "panels/blind_6v6_150.json"))
    p6out = blind_dir / "blind_6v6_150"
    p6out.mkdir(exist_ok=True)
    w6 = min(12, workers)
    vec6 = SubprocSMACVecEnv(n_envs=w6, race="protoss", regime="in_dist", n_units=6, base_seed=17295000)
    try:
        for lbl in unique_labels:
            fp = p6out / f"{lbl}.json"
            if fp.exists():
                continue
            d = _run_spec(vec6, p6, lock["plans"][lbl], is_ledger=False)
            d["lock_sha256"] = lock_sha
            save_json(fp, d)
            print(f"[V6.2 blind_6v6_150] {lbl:20s}: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
    finally:
        vec6.close()

    return render_report(run_dir, src_map, p0_sum, r2_recs, gen_p3, cross_summary)


def render_report(run_dir: Path, src_map: Dict[str, str], p0_sum, r2_recs, gen_p3, cross_summary) -> Dict[str, Any]:
    lock = read(run_dir / "test_lock.json")
    blind_dir = run_dir / "blind"
    d300 = {k: read(blind_dir / "blind_300" / f"{v}.json") for k, v in src_map.items()}
    for k in d300:
        assert_paired(d300["backbone_base"], d300[k])

    pairs = [
        ("bicoskill_v62_full", "backbone_base"),
        ("bicoskill_v62_full", "p1_fixed_ab"),
        ("bicoskill_v62_full", "p1_fixed_rally_ab"),
        ("bicoskill_v62_full", "p1_stat_context"),
        ("bicoskill_v62_full", "p3_lowest_wr"),
        ("bicoskill_v62_full", "p3_gap_old_tactic"),
        ("bicoskill_v62_full", "gen_eq_p3"),
        ("bicoskill_v62_full", "gen_scoped_eq"),
        ("p1_llm_context", "p1_fixed_ab"),
        ("p1_llm_context", "p1_stat_context"),
    ]
    tests = {f"{a}_vs_{b}": compare(d300[a]["outcomes"], d300[b]["outcomes"]) for a, b in pairs}

    L = ["# BiCoSkill V6.2 (P1 + P2 + P3)：情境条件组合、四类缺口驱动探索与 2×2 交叉验证报告\n"]
    L.append(f"- **运行目录**：`{run_dir}`；**模型**：`{MODEL}`；**父库来源**：`{P0_DIR}`")
    L.append(f"- **因果链核查**：P1 情境重组改变 = `{lock['p1_reorganized']}`；R2 采纳 (`LWR / GAP_OLD / FULL`) = `{lock['r2_adopted_lwr']} / {lock['r2_adopted_gap_old']} / {lock['r2_adopted_full']}`")
    L.append(
        f"- **训练原生步账本**：`P0_rally={p0_sum['trt']['total_native_steps']:,}`，`R2_gap_new={r2_recs['r2_gap_new']['total_native_steps']:,}`，"
        f"`gen_eq_p3={gen_p3['total_steps']:,}`\n"
    )

    L.append("## 1. 2×2 交叉部署验证（全新独立确认集 `v62_r2_confirm_150`）")
    L.append("| 部署组合 | 胜局 | vs `old_none` | vs `new_none` |")
    L.append("|---|---:|---|---|")
    for nm in ("old_none", "old_plus_lwr", "old_plus_gap_old", "old_plus_gap_new", "new_none", "new_plus_gap_old", "new_plus_gap_new"):
        cs = cross_summary[nm]
        L.append(
            f"| `{nm}` | **{cs['wins']}/{cs['n']}** ({cs['wins']/cs['n']*100:.1f}%) | "
            f"`{cs['vs_old_none']['net']:+d}` (p={cs['vs_old_none']['p']:.4g}) | "
            f"`{cs['vs_new_none']['net']:+d}` (p={cs['vs_new_none']['p']:.4g}) |"
        )

    L.append("\n## 2. 封存盲测主表（`blind_300` + `ood_roster_150` + 真 `ood_surrounded_150` + 零样本 `6v6_150`）")
    L.append("| 方法 | 规则数 | `blind_300` (5v5) | `ood_roster_150` | `ood_surrounded_150` | `blind_6v6_150` | 相对裸主干动作变化 |")
    L.append("|---|---:|---|---|---|---|---:|")
    base_eps = d300["backbone_base"]["episodes"]
    order = (
        "backbone_base",
        "gen_eq_p3",
        "gen_scoped_eq",
        "p1_fixed_ab",
        "p1_fixed_rally_ab",
        "p1_stat_context",
        "p1_llm_context",
        "p3_lowest_wr",
        "p3_gap_old_tactic",
        "bicoskill_v62_full",
    )
    for k in order:
        e3 = d300[k]
        lo, hi = wilson_ci(e3["wins"], e3["n"])
        sp = lock["plans"][k]
        nr = len(sp.get("rules", [])) if sp["kind"] == "rules" else 1
        dr = read(blind_dir / "ood_roster_150" / f"{src_map[k]}.json")
        ds = read(blind_dir / "ood_surrounded_150" / f"{src_map[k]}.json")
        d6 = read(blind_dir / "blind_6v6_150" / f"{src_map[k]}.json")
        adiff = sum(a["planner_telemetry"]["actions_sha256"] != b["planner_telemetry"]["actions_sha256"] for a, b in zip(base_eps, e3["episodes"]))
        L.append(
            f"| `{k}` | {nr} | **{e3['wins']}/{e3['n']} ({e3['win_rate']*100:.1f}%)** [{lo*100:.1f}–{hi*100:.1f}%] | "
            f"{dr['wins']}/{dr['n']} ({dr['win_rate']*100:.1f}%) | {ds['wins']}/{ds['n']} ({ds['win_rate']*100:.1f}%) | "
            f"{d6['wins']}/{d6['n']} ({d6['win_rate']*100:.1f}%) | {adiff}/300 |"
        )

    L.append("\n## 3. 严格配对检验（`blind_300`）")
    L.append("| 对比 | 净胜（救回/丢掉） | 差值 (pp) | 95% CI (pp) | 双侧 $p$ |")
    L.append("|---|---:|---:|---|---:|")
    for k, t in tests.items():
        L.append(f"| `{k}` | `{t['net']:+d}` (`+{t['saved']}/−{t['lost']}`) | **{t['pp']:+.2f}** | [{t['paired_ci95_pp'][0]:+.2f}, {t['paired_ci95_pp'][1]:+.2f}] | {t['p']:.5g} |")

    (run_dir / "V62_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    summary = dict(tests=tests, blind_300={k: dict(wins=d300[k]["wins"], n=d300[k]["n"]) for k in d300}, cross_confirm2=cross_summary, source=src_map)
    save_json(run_dir / "v62_results.json", summary)
    print(f"[V6.2 REPORT] Written to {run_dir / 'V62_REPORT.md'}", flush=True)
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
