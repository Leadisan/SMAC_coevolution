"""Stageable BiCoSkill V2 Closed-Loop CLI for live LLM (Gemini) upper-level planning & causal evaluation.

Stages:
  1. init-panels   : Freeze paired SMACv2 panels (dev_200, test_in_dist_200, test_ood_spawn_120,
                     test_ood_roster_120, test_ood_scale_6v6_100) using baselines-compatible schema.
  2. run-round0    : Run LLM-Only, shared LLM-Prior BC (deducted from budget), and S0_base;
                     export card_r0_grounded.json + prompt_bundle_r0 and exit cleanly for Gemini.
  3. run-round     : Ingest Gemini-signed contracts_r{t}.json (high-contrast curricula + free slot),
                     train skills, update QD archive, export strictly equal-length whole-bundle
                     prompt_bundle_r{t}_{grounded,stale}.json (zero empirical leakage in stale), and exit.
  4. eval-planners : Ingest Gemini-signed planner_P{t}_{grounded,stale}.json, verify RFC-6901 JSON
                     pointers, run strict RequestRestartGame 2x2 cross-eval, equal-token Grounded vs
                     Stale, and optional equal-budget baselines (fixed_multi_skill, same_backbone_rl,
                     eureka_prior), enforcing 100% initial_state_hash pairing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

from .config import RACE_META, configure_runtime

configure_runtime()

from .networks import (
    HierarchicalSkillRunner,
    LLMOnlyPolicyRunner,
    RecurrentCTDEActorCritic,
    SinglePolicyRunner,
)
from .ppo_trainer import RewardContractSandbox, collect_and_distill_llm_prior, train_mappo_skill
from .protocol import assert_paired, digest, paired_stats, save_json, validate_panel
from .qd_archive import BehaviorGridArchive
from .upper_planner import (
    _CONTRACT_CATALOG,
    build_p0_default_planner,
    export_llm_prompt_bundle,
    synthesize_exploration_contracts,
    synthesize_grounded_planner,
    synthesize_stale_planner,
    verify_planner_response,
)
from .vec_env import SubprocSMACVecEnv, generate_frozen_panel, load_frozen_panel

VALID_CURRICULA = frozenset({
    "in_dist",
    "pure_reflect",
    "pure_surrounded",
    "pure_with_rare",
    "spread_curriculum",
    "surrounded_curriculum",
    "rare_heavy_curriculum",
    "melee_heavy_curriculum",
    "train_reflect",
    "train_ood_roster",
})

RACE_SEED_OFFSET = {"protoss": 0, "terran": 1_000_000, "zerg": 2_000_000}


def _load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _align_steps(steps: int, n_envs: int) -> int:
    return max(int(n_envs), (int(steps) // int(n_envs)) * int(n_envs))


def init_stage_panels(
    run_dir: Path,
    race: str = "protoss",
    base_seed: int = 700_000,
    dev_n: int = 200,
    test_n: int = 200,
    ood_spawn_n: int = 120,
    ood_roster_n: int = 120,
    ood_scale_n: int = 100,
    ood_scale_units: int = 6,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Generate and validate all frozen paired evaluation panels for a race."""
    if race not in RACE_META:
        raise ValueError(f"Unsupported race: {race}")
    panels_dir = Path(run_dir) / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)
    off = int(base_seed) + RACE_SEED_OFFSET[race]

    specs = [
        ("dev_200", "in_dist", dev_n, off + 0, 5, "main", "development"),
        ("test_in_dist_200", "in_dist", test_n, off + 10_000, 5, "main", "main_test"),
        ("test_ood_spawn_120", "ood_spawn_surrounded", ood_spawn_n, off + 20_000, 5, "generalization", "ood_spawn"),
        ("test_ood_roster_120", "ood_roster", ood_roster_n, off + 30_000, 5, "generalization", "ood_roster"),
        (
            f"test_ood_scale_{ood_scale_units}v{ood_scale_units}_{ood_scale_n}",
            "in_dist",
            ood_scale_n,
            off + 40_000,
            ood_scale_units,
            "generalization",
            f"ood_scale_{ood_scale_units}v{ood_scale_units}",
        ),
    ]
    manifest: Dict[str, Any] = {
        "schema": "bicoskill_stage_panels_v2",
        "race": race,
        "base_seed": int(base_seed),
        "panels": {},
    }
    seen_case_ids = set()
    for name, regime, count, seed, n_units, study, suite in specs:
        p = panels_dir / f"{name}.json"
        panel = generate_frozen_panel(
            p,
            race=race,
            regime=regime,
            n_episodes=count,
            seed=seed,
            n_units=n_units,
            overwrite=overwrite,
            study=study,
            suite=suite,
        )
        validate_panel(panel)
        for c in panel["cases"]:
            if c["case_id"] in seen_case_ids:
                raise ValueError(f"Duplicate case_id across frozen panels: {c['case_id']}")
            seen_case_ids.add(c["case_id"])
        manifest["panels"][name] = {
            "path": str(p),
            "regime": regime,
            "study": study,
            "suite": suite,
            "n_units": int(n_units),
            "n_episodes": int(count),
            "seed": int(seed),
            "sha256": panel["sha256"],
        }
    save_json(panels_dir / "manifest.json", manifest)
    return manifest


def validate_contracts_spec(
    contracts_spec: Dict[str, Any],
    valid_parent_ids: List[str],
    require_free_slot: bool = False,
) -> Dict[str, Any]:
    """Validate an upper-level contracts JSON (from Gemini or default synthesizer) before RL training."""
    errors: List[str] = []
    if not isinstance(contracts_spec, dict) or not isinstance(contracts_spec.get("contracts"), list):
        return dict(ok=False, errors=["contracts_spec must contain a list under 'contracts'"])
    contracts = contracts_spec["contracts"]
    if not contracts:
        errors.append("contracts list cannot be empty")
    seen_ids = set()
    has_free = False
    for idx, c in enumerate(contracts):
        cid = c.get("contract_id")
        if not cid or cid in seen_ids:
            errors.append(f"contracts[{idx}] missing or duplicate contract_id {cid!r}")
        seen_ids.add(cid)
        curr = c.get("curriculum", "in_dist")
        if curr not in VALID_CURRICULA:
            errors.append(f"contracts[{idx}] invalid curriculum {curr!r}")
        parent = c.get("parent_skill_id")
        if parent is not None and parent not in valid_parent_ids:
            errors.append(f"contracts[{idx}] unknown parent_skill_id {parent!r} not in {valid_parent_ids}")
        expr = c.get("reward_expr")
        if expr:
            try:
                RewardContractSandbox(expr)
            except Exception as e:
                errors.append(f"contracts[{idx}] invalid reward_expr: {e}")
        if c.get("is_free_exploration", False):
            has_free = True
            if expr:
                errors.append(f"contracts[{idx}] free exploration slot must not specify reward_expr")
    if require_free_slot and len(contracts) >= 2 and not has_free:
        errors.append("Multi-slot contract round must include at least one unconstrained free-exploration slot")
    return dict(ok=(len(errors) == 0), errors=errors, n_contracts=len(contracts), has_free_slot=has_free)


def build_fixed_multi_skill_contracts(
    base_skill_id: str = "S0_base",
    n_slots: int = 3,
) -> Dict[str, Any]:
    """Claim C5 ablation: pre-committed Round-0 multi-skill contracts with ZERO empirical feedback."""
    order = ["spread_cohesion", "surrounded_breakout", "rare_splash_control", "free_unconstrained"]
    contracts = []
    for idx in range(int(n_slots)):
        key = order[idx % len(order)]
        c = dict(_CONTRACT_CATALOG[key])
        c["contract_id"] = f"C_fixed_{idx + 1}_{key}"
        c["parent_skill_id"] = base_skill_id
        c["round_target"] = 1
        c["diagnosis_evidence"] = "Pre-committed fixed guidance prior to seeing any Round-0 empirical capability card."
        contracts.append(c)
    return dict(
        mode="fixed_multi_skill_no_feedback",
        contracts=contracts,
    )


def _rebuild_archive_from_state(state: Dict[str, Any]) -> BehaviorGridArchive:
    archive = BehaviorGridArchive((5, 5))
    for sid, rec in sorted(state.get("skills", {}).items()):
        ev = _load_json(Path(rec["dev_eval_path"]))
        archive.add_skill(
            skill_id=sid,
            eval_result=ev,
            ckpt_path=rec["ckpt_path"],
            train_meta=rec["train_meta"],
            round_added=int(rec["round_added"]),
        )
    return archive


def _eval_panel_cached(
    vec: SubprocSMACVecEnv,
    panel: Dict[str, Any],
    runner: Any,
    out_path: Path,
    label: str,
    strict_restart: bool = True,
) -> Dict[str, Any]:
    if out_path.exists():
        cached = _load_json(out_path)
        if (
            cached.get("panel_sha256") == panel.get("sha256")
            and cached.get("n") == panel.get("n_episodes")
            and cached.get("episodes")
            and bool(cached["episodes"][0].get("strict_restart", False)) == bool(strict_restart)
        ):
            print(f"[CACHE] {label}: {cached['wins']}/{cached['n']} ({cached['win_rate']*100:.1f}%)", flush=True)
            return cached
    t0 = time.time()
    res = vec.evaluate_panel(panel, runner, deterministic=True, strict_restart=strict_restart)
    save_json(out_path, res)
    print(
        f"[EVAL] {label}: {res['wins']}/{res['n']} ({res['win_rate']*100:.1f}%, "
        f"CI {res['ci95'][0]*100:.1f}-{res['ci95'][1]*100:.1f}%) "
        f"ret={res['mean_return']:.2f} bd={res['bd_mean']} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return res


def stage_run_round0(
    run_dir: Path,
    race: str,
    total_budget: int,
    s0_steps: Optional[int],
    demo_episodes: int,
    n_envs: int,
    seed: int,
    arch: str,
    device_str: str,
) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    manifest_path = run_dir / "panels" / "manifest.json"
    if not manifest_path.exists():
        init_stage_panels(run_dir, race=race)
    manifest = _load_json(manifest_path)
    dev_panel = load_frozen_panel(Path(manifest["panels"]["dev_200"]["path"]))
    test_panel = load_frozen_panel(Path(manifest["panels"]["test_in_dist_200"]["path"]))
    validate_panel(dev_panel)
    validate_panel(test_panel)

    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    eval_dir = run_dir / "evals"
    cards_dir = run_dir / "cards"
    bundles_dir = run_dir / "prompt_bundles"

    vec = SubprocSMACVecEnv(n_envs=n_envs, race=race, regime="in_dist", n_units=5, base_seed=seed * 100)
    try:
        # 1. LLM-Only (0 RL steps)
        llm_runner = LLMOnlyPolicyRunner(race=race, n_agents=vec.n_agents)
        llm_dev = _eval_panel_cached(vec, dev_panel, llm_runner, eval_dir / "dev_200__llm_only.json", "LLM-Only/dev_200")
        llm_test = _eval_panel_cached(vec, test_panel, llm_runner, eval_dir / "test_in_dist_200__llm_only.json", "LLM-Only/test_in_dist_200")

        # 2. Shared LLM-Prior BC (all demo steps strictly deducted from total_budget)
        bc_info = collect_and_distill_llm_prior(
            vec,
            run_dir / "shared_llm_prior_bc",
            n_demo_episodes=demo_episodes,
            regime="in_dist",
            seed=seed + 50,
            device=device,
            arch=arch,
            bc_epochs=120,
            bc_lr=2e-3,
            bc_temperature=1.5,
            patience=10,
        )
        demo_steps = int(bc_info["env_steps_used"])
        bc_ckpt = Path(bc_info["ckpt_path"])
        m_bc, _ = RecurrentCTDEActorCritic.load(bc_ckpt, device)
        bc_dev = _eval_panel_cached(vec, dev_panel, SinglePolicyRunner(m_bc, n_envs, device), eval_dir / "dev_200__llm_prior_bc.json", "LLM-Prior-BC/dev_200")
        bc_test = _eval_panel_cached(vec, test_panel, SinglePolicyRunner(m_bc, n_envs, device), eval_dir / "test_in_dist_200__llm_prior_bc.json", "LLM-Prior-BC/test_in_dist_200")

        # 3. Round-0 Base Skill S0_base
        req_s0 = s0_steps if s0_steps is not None else max(40_000, int(round(total_budget * 0.40)) - demo_steps)
        b_s0 = _align_steps(req_s0, n_envs)
        s0_dir = run_dir / "bicoskill" / "S0_base"
        s0_ckpt = s0_dir / "model_final.pt"
        s0_log = s0_dir / "train_log.json"
        if s0_ckpt.exists() and s0_log.exists():
            log = _load_json(s0_log)
            s0_tr = dict(ckpt_path=str(s0_ckpt), meta=log["meta"], history=log["history"])
        else:
            s0_tr = train_mappo_skill(
                vec_env=vec,
                save_dir=s0_dir,
                skill_name="S0_base",
                total_env_steps=b_s0,
                regime="in_dist",
                seed=seed + 2000,
                device=device,
                init_ckpt=bc_ckpt,
                lr=3e-4,
                lr_end=3e-5,
                clip_eps=0.15,
                entropy_coef=0.02,
                warmup_critic_updates=4,
                save_every_updates=25,
                log_interval_updates=20,
                contract_meta={"contract_id": "base_r0", "intended_role": "generalist_base", "target_regime": "all"},
                arch=arch,
            )

        m_s0, _ = RecurrentCTDEActorCritic.load(Path(s0_tr["ckpt_path"]), device)
        s0_dev = _eval_panel_cached(vec, dev_panel, SinglePolicyRunner(m_s0, n_envs, device), eval_dir / "dev_200__S0_base.json", "S0_base/dev_200")
        p0 = build_p0_default_planner("S0_base")
        save_json(cards_dir / "planner_P0.json", p0)
        p0_dev = _eval_panel_cached(
            vec, dev_panel, HierarchicalSkillRunner({"S0_base": m_s0}, p0, race, n_envs, device),
            eval_dir / "dev_200__r0_p0_k0.json", "(P0,K0)/dev_200",
        )
        p0_test = _eval_panel_cached(
            vec, test_panel, HierarchicalSkillRunner({"S0_base": m_s0}, p0, race, n_envs, device),
            eval_dir / "test_in_dist_200__r0_p0_k0.json", "(P0,K0)/test_in_dist_200",
        )
    finally:
        vec.close()

    state: Dict[str, Any] = {
        "schema": "bicoskill_coev_state_v2",
        "race": race,
        "arch": arch,
        "seed": int(seed),
        "total_budget": int(total_budget),
        "demo_steps": demo_steps,
        "bicoskill_steps_used": demo_steps + int(s0_tr["meta"]["env_steps_trained"]),
        "bc_ckpt": str(bc_ckpt),
        "bc_info": bc_info,
        "rounds_completed": [0],
        "used_contract_ids": [],
        "skills": {
            "S0_base": {
                "round_added": 0,
                "ckpt_path": s0_tr["ckpt_path"],
                "dev_eval_path": str(eval_dir / "dev_200__S0_base.json"),
                "train_meta": s0_tr["meta"],
            }
        },
        "evals": {
            "llm_only": {"dev": str(eval_dir / "dev_200__llm_only.json"), "test": str(eval_dir / "test_in_dist_200__llm_only.json")},
            "llm_prior_bc": {"dev": str(eval_dir / "dev_200__llm_prior_bc.json"), "test": str(eval_dir / "test_in_dist_200__llm_prior_bc.json")},
            "r0_p0_k0": {"dev": str(eval_dir / "dev_200__r0_p0_k0.json"), "test": str(eval_dir / "test_in_dist_200__r0_p0_k0.json")},
        },
        "cards": {},
        "prompt_bundles": {},
        "planners": {"P0": str(cards_dir / "planner_P0.json")},
    }

    archive = _rebuild_archive_from_state(state)
    card_r0 = archive.build_grounded_capability_card(round_id=0, current_planner_eval=p0_dev)
    card_r0_s = archive.build_stale_capability_card(round_id=0, target_char_len=card_r0["char_len"])
    save_json(cards_dir / "card_r0_grounded.json", card_r0)
    save_json(cards_dir / "card_r0_stale.json", card_r0_s)
    bundle_paths = export_llm_prompt_bundle(bundles_dir, "round0", card_r0, card_r0_s, ["S0_base"])
    default_r1 = synthesize_exploration_contracts(card_r0, round_next=1, n_slots=2, used_contract_ids=[], reserve_free_slot=True)
    save_json(cards_dir / "default_round1_contracts.json", default_r1)

    state["cards"]["round0_grounded"] = str(cards_dir / "card_r0_grounded.json")
    state["prompt_bundles"]["round0"] = bundle_paths
    state["qd_round0"] = archive.compute_qd_metrics()
    save_json(run_dir / "coev_state.json", state)

    print(
        f"[ROUND 0 COMPLETE] LLM-Only dev={llm_dev['wins']}/{llm_dev['n']} test={llm_test['wins']}/{llm_test['n']} | "
        f"BC dev={bc_dev['wins']}/{bc_dev['n']} test={bc_test['wins']}/{bc_test['n']} | "
        f"S0(P0,K0) dev={p0_dev['wins']}/{p0_dev['n']} test={p0_test['wins']}/{p0_test['n']} | "
        f"Steps used={state['bicoskill_steps_used']:,}/{total_budget:,}. "
        f"Ready for Gemini to read {cards_dir / 'card_r0_grounded.json'} and sign Round-1 contracts.",
        flush=True,
    )
    return state


def stage_run_round(
    run_dir: Path,
    round_id: int,
    contracts_json: Path,
    steps_per_skill: int,
    n_envs: int,
    seed: int,
    arch: str,
    device_str: str,
    entropy_coef: float = 0.025,
    lr: float = 3e-4,
    lr_end: float = 3e-5,
    anneal_end_frac: float = 0.75,
) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    state = _load_json(run_dir / "coev_state.json")
    manifest = _load_json(run_dir / "panels" / "manifest.json")
    dev_panel = load_frozen_panel(Path(manifest["panels"]["dev_200"]["path"]))
    validate_panel(dev_panel)

    contracts_spec = _load_json(contracts_json)
    valid_parents = sorted(state["skills"].keys())
    cver = validate_contracts_spec(contracts_spec, valid_parents, require_free_slot=False)
    if not cver["ok"]:
        raise ValueError(f"Invalid contracts JSON ({contracts_json}): {cver['errors']}")

    race = state["race"]
    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    eval_dir = run_dir / "evals"
    cards_dir = run_dir / "cards"
    bundles_dir = run_dir / "prompt_bundles"

    vec = SubprocSMACVecEnv(n_envs=n_envs, race=race, regime="in_dist", n_units=5, base_seed=seed * 100 + round_id * 1000)
    try:
        for idx, c in enumerate(contracts_spec["contracts"]):
            skill_id = c.get("skill_id") or (
                f"S_r{round_id}_free_{idx + 1}" if c.get("is_free_exploration") else f"S_r{round_id}_{c['contract_id']}"
            )
            step_budget = _align_steps(int(c.get("env_steps", steps_per_skill)), n_envs)
            parent_id = c.get("parent_skill_id", "S0_base")
            parent_ckpt = Path(state["skills"][parent_id]["ckpt_path"])
            s_dir = run_dir / "bicoskill" / skill_id
            s_ckpt = s_dir / "model_final.pt"
            s_log = s_dir / "train_log.json"
            if s_ckpt.exists() and s_log.exists():
                log = _load_json(s_log)
                tr = dict(ckpt_path=str(s_ckpt), meta=log["meta"], history=log["history"])
            else:
                tr = train_mappo_skill(
                    vec_env=vec,
                    save_dir=s_dir,
                    skill_name=skill_id,
                    total_env_steps=step_budget,
                    regime=c.get("curriculum", "in_dist"),
                    seed=seed + round_id * 1000 + idx * 17,
                    device=device,
                    init_ckpt=parent_ckpt,
                    reward_expr=c.get("reward_expr"),
                    anneal_end_frac=float(c.get("anneal_end_frac", anneal_end_frac)),
                    lr=float(c.get("lr", lr)),
                    lr_end=float(c.get("lr_end", lr_end)),
                    clip_eps=0.15,
                    entropy_coef=float(c.get("entropy_coef", entropy_coef)),
                    save_every_updates=25,
                    log_interval_updates=20,
                    contract_meta=c,
                    arch=arch,
                )
            model, _ = RecurrentCTDEActorCritic.load(Path(tr["ckpt_path"]), device)
            ev_path = eval_dir / f"dev_200__{skill_id}.json"
            _eval_panel_cached(vec, dev_panel, SinglePolicyRunner(model, n_envs, device), ev_path, f"{skill_id}/dev_200")
            state["skills"][skill_id] = {
                "round_added": int(round_id),
                "ckpt_path": tr["ckpt_path"],
                "dev_eval_path": str(ev_path),
                "train_meta": tr["meta"],
            }
            state["bicoskill_steps_used"] = int(state["bicoskill_steps_used"]) + int(tr["meta"]["env_steps_trained"])
            if not c.get("is_free_exploration") and c["contract_id"] not in state["used_contract_ids"]:
                state["used_contract_ids"].append(c["contract_id"])
    finally:
        vec.close()

    archive = _rebuild_archive_from_state(state)
    card_g = archive.build_grounded_capability_card(round_id=round_id)
    card_s = archive.build_stale_capability_card(round_id=round_id, target_char_len=card_g["char_len"])
    g_path = cards_dir / f"card_r{round_id}_grounded.json"
    s_path = cards_dir / f"card_r{round_id}_stale.json"
    save_json(g_path, card_g)
    save_json(s_path, card_s)

    valid_sids = sorted(state["skills"].keys())
    bundle_info = export_llm_prompt_bundle(bundles_dir, f"round{round_id}", card_g, card_s, valid_sids)
    # Also save fallback default planners & next-round contracts for reference
    save_json(cards_dir / f"default_planner_P{round_id}_grounded.json", synthesize_grounded_planner(card_g, planner_id=f"P{round_id}_grounded"))
    save_json(cards_dir / f"default_planner_P{round_id}_stale.json", synthesize_stale_planner(card_s, planner_id=f"P{round_id}_stale"))

    if round_id not in state["rounds_completed"]:
        state["rounds_completed"].append(int(round_id))
    state["cards"][f"round{round_id}_grounded"] = str(g_path)
    state["cards"][f"round{round_id}_stale"] = str(s_path)
    state["prompt_bundles"][f"round{round_id}"] = bundle_info
    state[f"qd_round{round_id}"] = archive.compute_qd_metrics()
    save_json(run_dir / "coev_state.json", state)

    print(
        f"[ROUND {round_id} COMPLETE] Archive={len(valid_sids)} skills, QD={state[f'qd_round{round_id}']['qd_score']:.3f}, "
        f"cells={state[f'qd_round{round_id}']['n_occupied_cells']}/25, "
        f"bundle_parity={bundle_info['char_ratio']:.4f} ({bundle_info['grounded_chars']} vs {bundle_info['stale_chars']} chars). "
        f"Ready for Gemini to read {bundle_info['grounded']} & {bundle_info['stale']} and sign planners.",
        flush=True,
    )
    return state


def verify_and_summarize_causal_eval(
    ev_p0_k0: Dict[str, Any],
    ev_p0_kt: Dict[str, Any],
    ev_ptg_k0: Dict[str, Any],
    ev_ptg_kt: Dict[str, Any],
    ev_pts_kt: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute strictly paired 2x2 causal cross-evaluation and equal-token Grounded vs Stale stats."""
    for other in (ev_p0_kt, ev_ptg_k0, ev_ptg_kt, ev_pts_kt):
        assert_paired(ev_p0_k0, other)

    r00 = ev_p0_k0["win_rate"]
    r01 = ev_p0_kt["win_rate"]
    r10 = ev_ptg_k0["win_rate"]
    r11 = ev_ptg_kt["win_rate"]
    interaction = round((r11 - r01) - (r10 - r00), 4)

    return {
        "win_rates": {
            "P0_K0": r00,
            "P0_Kt": r01,
            "Pt_grounded_K0": r10,
            "Pt_grounded_Kt": r11,
            "Pt_stale_Kt": ev_pts_kt["win_rate"],
        },
        "skill_effect_under_P0": paired_stats(ev_p0_k0, ev_p0_kt),
        "skill_effect_under_Pt": paired_stats(ev_ptg_k0, ev_ptg_kt),
        "planner_effect_on_K0": paired_stats(ev_p0_k0, ev_ptg_k0),
        "planner_effect_on_Kt": paired_stats(ev_p0_kt, ev_ptg_kt),
        "total_coevolution_effect": paired_stats(ev_p0_k0, ev_ptg_kt),
        "upward_grounded_vs_stale_on_Kt": paired_stats(ev_pts_kt, ev_ptg_kt),
        "interaction_term": interaction,
    }


def stage_eval_planners(
    run_dir: Path,
    round_id: int,
    planner_grounded_path: Path,
    planner_stale_path: Path,
    n_envs: int,
    device_str: str,
    run_baselines: bool = False,
    include_ood: bool = False,
) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    state = _load_json(run_dir / "coev_state.json")
    manifest = _load_json(run_dir / "panels" / "manifest.json")
    race = state["race"]
    arch = state["arch"]
    seed = int(state["seed"])
    valid_sids = sorted(state["skills"].keys())

    card_g = _load_json(Path(state["cards"][f"round{round_id}_grounded"]))
    bundle_s = _load_json(Path(state["prompt_bundles"][f"round{round_id}"]["stale"]))
    card_s = bundle_s["capability_card"]

    p_g = _load_json(planner_grounded_path)
    p_s = _load_json(planner_stale_path)
    ver_g = verify_planner_response(p_g, card_g, valid_sids, require_empirical_evidence=True)
    ver_s = verify_planner_response(p_s, card_s, valid_sids, require_empirical_evidence=True)
    if not ver_g["ok"]:
        raise ValueError(f"Grounded planner failed RFC-6901 verification: {ver_g['errors']}")
    if not ver_s["ok"]:
        raise ValueError(f"Stale planner failed RFC-6901 verification: {ver_s['errors']}")

    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    eval_dir = run_dir / "evals"

    kt_models = {}
    for sid, rec in state["skills"].items():
        m, _ = RecurrentCTDEActorCritic.load(Path(rec["ckpt_path"]), device)
        kt_models[sid] = m
    k0_models = {"S0_base": kt_models["S0_base"]}

    # Best single skill in K_t on dev_200 for P0(K_t)
    archive = _rebuild_archive_from_state(state)
    best_single = max(sorted(archive.skills.keys()), key=lambda s: archive.skills[s]["quality"])
    p0_kt = build_p0_default_planner(best_single)

    panel_keys = ["dev_200", "test_in_dist_200"]
    if include_ood:
        panel_keys.extend(["test_ood_spawn_120", "test_ood_roster_120"])
    panels = {pk: load_frozen_panel(Path(manifest["panels"][pk]["path"])) for pk in panel_keys}

    vec = SubprocSMACVecEnv(n_envs=n_envs, race=race, regime="in_dist", n_units=5, base_seed=seed * 100 + 9999)
    eval_results: Dict[str, Dict[str, Any]] = {pk: {} for pk in panel_keys}
    try:
        for pk, panel in panels.items():
            eval_results[pk]["P0_K0"] = _eval_panel_cached(
                vec, panel, HierarchicalSkillRunner(k0_models, build_p0_default_planner("S0_base"), race, n_envs, device),
                eval_dir / f"{pk}__r{round_id}_P0_K0.json", f"(P0,K0)/{pk}",
            )
            eval_results[pk]["P0_Kt"] = _eval_panel_cached(
                vec, panel, HierarchicalSkillRunner(kt_models, p0_kt, race, n_envs, device),
                eval_dir / f"{pk}__r{round_id}_P0_Kt.json", f"(P0={best_single},K{round_id})/{pk}",
            )
            eval_results[pk]["Pt_grounded_K0"] = _eval_panel_cached(
                vec, panel, HierarchicalSkillRunner(k0_models, p_g, race, n_envs, device),
                eval_dir / f"{pk}__r{round_id}_Ptg_K0.json", f"(P{round_id}g,K0)/{pk}",
            )
            eval_results[pk]["Pt_grounded_Kt"] = _eval_panel_cached(
                vec, panel, HierarchicalSkillRunner(kt_models, p_g, race, n_envs, device),
                eval_dir / f"{pk}__r{round_id}_Ptg_Kt.json", f"(P{round_id}g,K{round_id})/{pk}",
            )
            eval_results[pk]["Pt_stale_Kt"] = _eval_panel_cached(
                vec, panel, HierarchicalSkillRunner(kt_models, p_s, race, n_envs, device),
                eval_dir / f"{pk}__r{round_id}_Pts_Kt.json", f"(P{round_id}s,K{round_id})/{pk}",
            )

        # Optional equal-budget ablations: Fixed-Guidance Multi-Skill (C5), Eureka-Prior, Same-Backbone RL
        if run_baselines:
            total_b = _align_steps(int(state["bicoskill_steps_used"]), n_envs)
            demo_steps = int(state["demo_steps"])
            bc_ckpt = Path(state["bc_ckpt"])
            s0_ckpt = Path(state["skills"]["S0_base"]["ckpt_path"])
            s0_steps = int(state["skills"]["S0_base"]["train_meta"]["env_steps_trained"])
            rem_steps = max(n_envs, total_b - demo_steps - s0_steps)
            n_extra = max(1, len(valid_sids) - 1)
            fixed_contracts = build_fixed_multi_skill_contracts("S0_base", n_slots=n_extra)
            per_slot = _align_steps(rem_steps // n_extra, n_envs)
            fixed_models = {"S0_base": kt_models["S0_base"]}
            fixed_intents = {"S0_base": {"round_added": 0, "intended_regime": "all"}}
            for i, fc in enumerate(fixed_contracts["contracts"]):
                fsid = f"F{i + 1}_{fc['contract_id']}"
                fdir = run_dir / "baselines" / "fixed_multi_skill" / fsid
                fckpt = fdir / "model_final.pt"
                if not fckpt.exists():
                    train_mappo_skill(
                        vec_env=vec,
                        save_dir=fdir,
                        skill_name=fsid,
                        total_env_steps=per_slot,
                        regime=fc["curriculum"],
                        seed=seed + 7000 + i * 19,
                        device=device,
                        init_ckpt=s0_ckpt,
                        reward_expr=fc["reward_expr"],
                        lr=3e-4,
                        lr_end=3e-5,
                        clip_eps=0.15,
                        entropy_coef=0.025,
                        contract_meta=fc,
                        arch=arch,
                    )
                fm, _ = RecurrentCTDEActorCritic.load(fckpt, device)
                fixed_models[fsid] = fm
                fixed_intents[fsid] = {"round_added": 1, "intended_regime": fc.get("target_regime", "all")}
            fixed_card = {"round_id": 1, "base_skill_id": "S0_base", "skill_declared_intents": fixed_intents}
            p_fixed = synthesize_stale_planner(fixed_card, planner_id="P_fixed_multi_skill")
            for pk, panel in panels.items():
                eval_results[pk]["fixed_multi_skill"] = _eval_panel_cached(
                    vec, panel, HierarchicalSkillRunner(fixed_models, p_fixed, race, n_envs, device),
                    eval_dir / f"{pk}__fixed_multi_skill.json", f"Fixed-Multi-Skill/{pk}",
                )

            # Same-Backbone RL (zero LLM prior, exact same total_b)
            sb_dir = run_dir / "baselines" / "same_backbone_rl"
            sb_ckpt = sb_dir / "model_final.pt"
            if not sb_ckpt.exists():
                train_mappo_skill(
                    vec_env=vec,
                    save_dir=sb_dir,
                    skill_name="same_backbone_rl",
                    total_env_steps=total_b,
                    regime="in_dist",
                    seed=seed,
                    device=device,
                    lr=5e-4,
                    lr_end=5e-5,
                    clip_eps=0.2,
                    entropy_coef=0.02,
                    arch=arch,
                )
            sb_m, _ = RecurrentCTDEActorCritic.load(sb_ckpt, device)
            for pk, panel in panels.items():
                eval_results[pk]["same_backbone_rl"] = _eval_panel_cached(
                    vec, panel, SinglePolicyRunner(sb_m, n_envs, device),
                    eval_dir / f"{pk}__same_backbone_rl.json", f"Same-Backbone-RL/{pk}",
                )

            # Eureka-Prior One-Way (same BC init + single policy RL)
            eu_steps = _align_steps(max(n_envs, total_b - demo_steps), n_envs)
            eu_dir = run_dir / "baselines" / "eureka_prior"
            eu_ckpt = eu_dir / "model_final.pt"
            if not eu_ckpt.exists():
                train_mappo_skill(
                    vec_env=vec,
                    save_dir=eu_dir,
                    skill_name="eureka_prior",
                    total_env_steps=eu_steps,
                    regime="in_dist",
                    seed=seed + 1000,
                    device=device,
                    init_ckpt=bc_ckpt,
                    reward_expr="(0.04 * focus_concentration * in_contact) - (0.04 * multi_ally_drop) - (0.03 * wasted_move_when_shootable)",
                    lr=3e-4,
                    lr_end=3e-5,
                    clip_eps=0.15,
                    entropy_coef=0.02,
                    warmup_critic_updates=4,
                    arch=arch,
                )
            eu_m, _ = RecurrentCTDEActorCritic.load(eu_ckpt, device)
            for pk, panel in panels.items():
                eval_results[pk]["eureka_prior"] = _eval_panel_cached(
                    vec, panel, SinglePolicyRunner(eu_m, n_envs, device),
                    eval_dir / f"{pk}__eureka_prior.json", f"Eureka-Prior/{pk}",
                )
    finally:
        vec.close()

    causal = {}
    for pk in panel_keys:
        c = verify_and_summarize_causal_eval(
            eval_results[pk]["P0_K0"],
            eval_results[pk]["P0_Kt"],
            eval_results[pk]["Pt_grounded_K0"],
            eval_results[pk]["Pt_grounded_Kt"],
            eval_results[pk]["Pt_stale_Kt"],
        )
        if run_baselines:
            c["vs_fixed_multi_skill"] = paired_stats(eval_results[pk]["fixed_multi_skill"], eval_results[pk]["Pt_grounded_Kt"])
            c["vs_same_backbone_rl"] = paired_stats(eval_results[pk]["same_backbone_rl"], eval_results[pk]["Pt_grounded_Kt"])
            c["vs_eureka_prior"] = paired_stats(eval_results[pk]["eureka_prior"], eval_results[pk]["Pt_grounded_Kt"])
            c["baseline_win_rates"] = {
                "fixed_multi_skill": eval_results[pk]["fixed_multi_skill"]["win_rate"],
                "same_backbone_rl": eval_results[pk]["same_backbone_rl"]["win_rate"],
                "eureka_prior": eval_results[pk]["eureka_prior"]["win_rate"],
            }
        causal[pk] = c

    out = {
        "round_id": int(round_id),
        "race": race,
        "arch": arch,
        "bicoskill_steps_used": int(state["bicoskill_steps_used"]),
        "planner_grounded_verification": ver_g,
        "planner_stale_verification": ver_s,
        "causal_summary": causal,
    }
    save_json(eval_dir / f"round{round_id}_causal_summary.json", out)
    print(json.dumps(causal["test_in_dist_200"]["win_rates"], indent=2), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Stageable BiCoSkill V2 CLI for live Gemini upper-level co-evolution")
    sub = ap.add_subparsers(dest="stage", required=True)

    p_init = sub.add_parser("init-panels")
    p_init.add_argument("--run-dir", type=Path, required=True)
    p_init.add_argument("--race", choices=["protoss", "terran", "zerg"], default="protoss")
    p_init.add_argument("--base-seed", type=int, default=700_000)
    p_init.add_argument("--dev-n", type=int, default=200)
    p_init.add_argument("--test-n", type=int, default=200)
    p_init.add_argument("--ood-spawn-n", type=int, default=120)
    p_init.add_argument("--ood-roster-n", type=int, default=120)
    p_init.add_argument("--ood-scale-n", type=int, default=100)
    p_init.add_argument("--ood-scale-units", type=int, default=6)
    p_init.add_argument("--overwrite", action="store_true")

    p_r0 = sub.add_parser("run-round0")
    p_r0.add_argument("--run-dir", type=Path, required=True)
    p_r0.add_argument("--race", choices=["protoss", "terran", "zerg"], default="protoss")
    p_r0.add_argument("--total-budget", type=int, default=400_000)
    p_r0.add_argument("--s0-steps", type=int, default=None)
    p_r0.add_argument("--demo-episodes", type=int, default=250)
    p_r0.add_argument("--n-envs", type=int, default=12)
    p_r0.add_argument("--seed", type=int, default=101)
    p_r0.add_argument("--arch", choices=["entity", "flat"], default="entity")
    p_r0.add_argument("--device", default="cuda")

    p_rt = sub.add_parser("run-round")
    p_rt.add_argument("--run-dir", type=Path, required=True)
    p_rt.add_argument("--round", type=int, required=True)
    p_rt.add_argument("--contracts-json", type=Path, required=True)
    p_rt.add_argument("--steps-per-skill", type=int, default=80_000)
    p_rt.add_argument("--n-envs", type=int, default=12)
    p_rt.add_argument("--seed", type=int, default=101)
    p_rt.add_argument("--arch", choices=["entity", "flat"], default="entity")
    p_rt.add_argument("--device", default="cuda")
    p_rt.add_argument("--entropy-coef", type=float, default=0.025)
    p_rt.add_argument("--lr", type=float, default=3e-4)
    p_rt.add_argument("--lr-end", type=float, default=3e-5)
    p_rt.add_argument("--anneal-end-frac", type=float, default=0.75)

    p_ev = sub.add_parser("eval-planners")
    p_ev.add_argument("--run-dir", type=Path, required=True)
    p_ev.add_argument("--round", type=int, required=True)
    p_ev.add_argument("--planner-grounded", type=Path, required=True)
    p_ev.add_argument("--planner-stale", type=Path, required=True)
    p_ev.add_argument("--n-envs", type=int, default=12)
    p_ev.add_argument("--device", default="cuda")
    p_ev.add_argument("--run-baselines", action="store_true")
    p_ev.add_argument("--include-ood", action="store_true")

    args = ap.parse_args()
    if args.stage == "init-panels":
        m = init_stage_panels(
            args.run_dir,
            race=args.race,
            base_seed=args.base_seed,
            dev_n=args.dev_n,
            test_n=args.test_n,
            ood_spawn_n=args.ood_spawn_n,
            ood_roster_n=args.ood_roster_n,
            ood_scale_n=args.ood_scale_n,
            ood_scale_units=args.ood_scale_units,
            overwrite=args.overwrite,
        )
        print(json.dumps(m, indent=2), flush=True)
    elif args.stage == "run-round0":
        stage_run_round0(
            args.run_dir,
            race=args.race,
            total_budget=args.total_budget,
            s0_steps=args.s0_steps,
            demo_episodes=args.demo_episodes,
            n_envs=args.n_envs,
            seed=args.seed,
            arch=args.arch,
            device_str=args.device,
        )
    elif args.stage == "run-round":
        stage_run_round(
            args.run_dir,
            round_id=args.round,
            contracts_json=args.contracts_json,
            steps_per_skill=args.steps_per_skill,
            n_envs=args.n_envs,
            seed=args.seed,
            arch=args.arch,
            device_str=args.device,
            entropy_coef=args.entropy_coef,
            lr=args.lr,
            lr_end=args.lr_end,
            anneal_end_frac=args.anneal_end_frac,
        )
    elif args.stage == "eval-planners":
        stage_eval_planners(
            args.run_dir,
            round_id=args.round,
            planner_grounded_path=args.planner_grounded,
            planner_stale_path=args.planner_stale,
            n_envs=args.n_envs,
            device_str=args.device,
            run_baselines=args.run_baselines,
            include_ood=args.include_ood,
        )


if __name__ == "__main__":
    main()
