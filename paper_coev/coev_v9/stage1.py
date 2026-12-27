"""V9 independent common skill training and disjoint evaluation manifests."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from jsonschema import Draft202012Validator

from paper_coev.coev_v41.networks_v41 import load_v41_model, train_v41_ppo
from paper_coev.coev_v5 import llm_driver
from paper_coev.coev_v5.protocol_v5 import Exclusions, FROZEN, sha
from paper_coev.coev_v52.run_v52_coev_main import V52AlignedCombatEnv
from paper_coev.coev_v52b.stats import compare, holm
from paper_coev.coev_v53.study_v53 import build_fresh_panel, plan_none, wilson_ci
from paper_coev.coev_v71.run_v71_1m import DisjointPortLedgerEnv, _next_ledger_dir
from paper_coev.coev_v9.policy_v9 import load_v9_policy
from paper_coev.coev_v9.primitives_v9 import (
    BASE_NEURAL_SKILLS_V9,
    GOAL_MODES_V9,
    PRIMITIVE_SKILLS_V9,
    ROLES_V9,
)
from paper_coev.coev_v9.scheduler_v9 import (
    GROUP_SELECTORS_V9,
    PHASES_V9,
    TeamSkillSchedulerV9,
    atomic_micro_train_program_v9,
    default_neural_kbase_program_v9,
    default_primitive_program_v9,
    pure_focus_primitive_program_v9,
    sanitize_program_v9,
    tactical_program_v9_schema,
)
from paper_coev.coev_v9.skill_tasks_v9 import (
    ARCHETYPES_V9,
    PARTNER_GROUPS_V9,
    autonomous_qd_task_v9,
    build_skill_capability_card_v9,
    diagnose_tactical_program_v9,
    insert_trial_rule_into_program_v9,
    skill_task_v9_schema,
    statistical_tactical_selector_v9,
    task_to_trial_rule_v9,
    validate_skill_task_v9,
)
from paper_coev.coev_v9.trainer_v9 import (
    collect_primitive_demos_and_bc_v9,
    train_multi_skill_ppo_v9,
)
from paper_coev.config import ROOT
from paper_coev.protocol import assert_paired, digest, save_json, validate_panel
from paper_coev.vec_env import SubprocSMACVecEnv

RUNS = ROOT / "paper_coev/runs"
INIT_D0_JSON = RUNS / "bicoskill_v52_main_s1400/init_P0_D0.json"
DIR = RUNS / "bicoskill_v9_1m_s2100"
MODEL = "gpt-6.3-astra"
CPU = torch.device("cpu")

# Exact 1,000,000-step Pure Skill Budget (0 monolithic backbone steps!)
STAGE1_BC_DEMO = 20_000
STAGE1A_ATOMIC = 180_000          # 20K + 180K = 200,000 single-agent atomic skills
STAGE1B_COOP = 250_000            # 250,000 multi-agent cooperative skills -> 450,000 K_base!
N_ROUNDS = 3
ROUND_EXPLORE_STEPS = (48_000, 48_000, 48_000)   # Sum = 144,000 (144K new skill exploration)
ROUND_HANDOVER_STEPS = (135_336, 135_336, 135_328)     # Sum = 406,000 (406K joint handover adaptation)
# Grand total RL steps = 450,000 + 144,000 + 406,000 = 1,000,000 EXACT!

BASE_ARCHETYPES: Dict[str, str] = {
    "sk_regroup_form": "regroup_and_form",
    "sk_focus_fire": "focus_burst",
    "sk_kite_cooldown": "cooldown_kite_tempo",
    "sk_antisplash_spread": "antisplash_spread",
    "sk_frontline_screen": "frontline_screen_division",
    "sk_peel_cover": "peel_and_cover_retreat",
}


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def read(p: Path) -> Any:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def eval_v9_program(
    vec,
    panel: Dict[str, Any],
    program: Dict[str, Any],
    skill_to_slot: Dict[str, int],
    policy_ckpt: Optional[Path],
    *,
    column: str = "dev_eval",
    device: torch.device = CPU,
    is_ledger: bool = True,
) -> Dict[str, Any]:
    pol = load_v9_policy(policy_ckpt, device)[0].eval() if policy_ckpt is not None else None
    sched = TeamSkillSchedulerV9(program, skill_to_slot, pol, vec.n_envs, device, race="protoss")
    d = vec.evaluate_panel(panel, sched, column=column) if is_ledger else vec.evaluate_panel(panel, sched, deterministic=True, strict_restart=True)
    assert_paired(d, d)
    require(d["panel_sha256"] == panel["sha256"] and len(d["episodes"]) == panel["n_episodes"], "panel mismatch")
    # Strict Zero-Backbone Audit Invariant!
    for ep in d["episodes"]:
        tel = ep.get("planner_telemetry", {})
        require(sum(tel["skill_step_counts"].values()) == tel["total_alive_agent_steps"], "incomplete coverage")
        require(set(tel["skill_step_counts"]) <= (set(skill_to_slot) if policy_ckpt is not None else set(PRIMITIVE_SKILLS_V9)), "unmapped skill")
        require(int(tel.get("backbone_agent_steps", -1)) == 0, "Non-zero monolithic backbone steps detected!")
        require(int(tel.get("total_alive_agent_steps", 0)) > 0, "Zero skill steps recorded!")
    return d


def prepare(run_dir: Path = DIR, execute: bool = True) -> Dict[str, Any]:
    for f, h in FROZEN.items():
        require(sha(f) == h, f"frozen file drifted: {f}")
    if execute and (run_dir / "protocol.json").exists():
        return read(run_dir / "protocol.json")
    ex = Exclusions.historical()
    panels = {
        "p0_audit_48": build_fresh_panel(ex, "v9_p0_audit_48", 21000000, 48, regime="in_dist", n_units=5),
        "dev_explore_150": build_fresh_panel(ex, "v9_dev_explore_150", 21010000, 150, regime="in_dist", n_units=5),
        "dev_confirm_150": build_fresh_panel(ex, "v9_dev_confirm_150", 21020000, 150, regime="in_dist", n_units=5),
        "final_confirm_150": build_fresh_panel(ex, "v9_final_confirm_150", 21030000, 150, regime="in_dist", n_units=5),
        "blind_300": build_fresh_panel(ex, "v9_blind_test_300", 21050000, 300, regime="in_dist", n_units=5),
        "ood_roster_150": build_fresh_panel(ex, "v9_ood_roster_150", 21060000, 150, regime="ood_roster", n_units=5),
        "ood_surrounded_150": build_fresh_panel(ex, "v9_ood_surrounded_150", 21070000, 150, regime="ood_spawn_surrounded", n_units=5),
        "blind_6v6_150": build_fresh_panel(ex, "v9_blind_6v6_150", 21080000, 150, regime="in_dist", n_units=6),
    }
    proto = dict(
        name="BiCoSkill_V9_1M_PureSkillComposed_CoEvolution",
        monolithic_combat_backbone=False,
        model=MODEL, reasoning_effort="high",provider="codex", no_model_fallback=True,
        primary_contrast="bicoskill_v9_full vs decoupled paired blind_300, two-sided exact McNemar",
        same_initial_library=True, admission="dev only; blind panels never used in prompts",
        design="3 guided tasks + 3 replans vs autonomous exploration followed by 3 tactical analyses + 3 replans; audit actual tokens",
        stage1_workers=8, historical_inventory=ex.files,
        budget_breakdown=dict(
            stage1_bc_demo=STAGE1_BC_DEMO,
            stage1a_atomic_skills=STAGE1A_ATOMIC,
            stage1b_coop_skills=STAGE1B_COOP,
            stage2_new_skill_exploration=sum(ROUND_EXPLORE_STEPS),
            stage2_joint_handover_adaptation=sum(ROUND_HANDOVER_STEPS),
            total_env_steps_including_bc=STAGE1_BC_DEMO + STAGE1A_ATOMIC + STAGE1B_COOP + sum(ROUND_EXPLORE_STEPS) + sum(ROUND_HANDOVER_STEPS),
        ),
        history_excluded_count=len(ex.files),
        panels={k: p["sha256"] for k, p in panels.items()},
    )
    print("V9 1M preflight OK:", {k: (p["n_episodes"], p["sha256"][:12]) for k, p in panels.items()}, flush=True)
    if execute:
        run_dir.mkdir(parents=True, exist_ok=True)
        save_json(run_dir / "protocol.json", proto)
        for k, p in panels.items():
            save_json(run_dir / "panels" / f"{k}.json", p)
    return proto


def run_stage1_kbase(device: torch.device, workers: int, port_offset: int, run_dir: Path) -> Dict[str, Any]:
    """Stage 0 (Primitives Floor + P0 Multi-Group Audit) + Stage 1 (450K Shared K_base: 200K atomic + 250K coop)."""
    require(workers == 8, "V9 fixed worker count")
    prepare(run_dir, execute=True)
    st_p = run_dir / "stage1_kbase/state.json"
    if st_p.exists():
        print("[V9 STAGE 1] Already complete, loading cached state.", flush=True)
        return read(st_p)

    p_aud = validate_panel(read(run_dir / "panels/p0_audit_48.json"))
    p_exp = validate_panel(read(run_dir / "panels/dev_explore_150.json"))
    p_conf = validate_panel(read(run_dir / "panels/dev_confirm_150.json"))

    # 1. Primitive 0-RL Floor Evaluation (zero neural policy!)
    prim_dir = run_dir / "stage1_kbase/primitives_eval"
    prim_dir.mkdir(parents=True, exist_ok=True)
    prim_progs = {
        "prim_single_focus": pure_focus_primitive_program_v9(),
        "prim_default": default_primitive_program_v9(),
    }
    miss_p = [(pk, pnl, nm) for pk, pnl in (("exp", p_exp), ("conf", p_conf)) for nm in prim_progs if not (prim_dir / f"{pk}_{nm}.json").exists()]
    if miss_p:
        vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, "s1_prim_eval"), 21001000, port_slot_offset=port_offset)
        try:
            for pk, pnl, nm in miss_p:
                d = eval_v9_program(vec, pnl, prim_progs[nm], {}, None, column="dev_eval", device=device)
                save_json(prim_dir / f"{pk}_{nm}.json", d)
                par_m = sum(e["planner_telemetry"]["parallel_group_rate"] for e in d["episodes"]) / d["n"]
                print(f"[V9 PRIM 0-RL {pk}] {nm:18s}: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%, par={par_m*100:.1f}%)", flush=True)
        finally:
            vec.close()

    # 2. Stage 1A-i: 20,000 Primitive Demo Steps + Matched BC Init (`v9_bc_init.pt` & `gen_bc_init.pt`)
    bc_dir = run_dir / "stage1_kbase/bc_init"
    bc_rec_p = bc_dir / "bc_receipt.json"
    if bc_rec_p.exists():
        bc_rec = read(bc_rec_p)
    else:
        vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, "s1_bc_demo"), 21002000, port_slot_offset=port_offset)
        try:
            bc_rec = collect_primitive_demos_and_bc_v9(vec, bc_dir, demo_steps=STAGE1_BC_DEMO, seed=21002011, device=device)
            bc_rec["ledger"] = vec.counts()
            save_json(bc_rec_p, bc_rec)
        finally:
            vec.close()

    skill_to_slot = {sid: i for i, sid in enumerate(BASE_NEURAL_SKILLS_V9)}
    base_prog = default_neural_kbase_program_v9()

    # 3. Stage 1A-ii: 180,000 Base Single-Agent Micro Skills (matched BC program, 100% alive agents train!)
    s1a_dir = run_dir / "stage1_kbase/s1a_atomic"
    s1a_rec_p = s1a_dir / "receipt.json"
    if s1a_rec_p.exists():
        s1a_rec = read(s1a_rec_p)
    else:
        vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, "s1a_atomic"), 21003000, port_slot_offset=port_offset)
        try:
            s1a_rec = train_multi_skill_ppo_v9(
                vec,
                Path(bc_rec["v9_bc_ckpt"]),
                atomic_micro_train_program_v9(),
                skill_to_slot,
                list(BASE_NEURAL_SKILLS_V9[:4]),
                BASE_ARCHETYPES,
                s1a_dir,
                "v9_s1a_atomic",
                freeze_shared=False,
                total_env_steps=STAGE1A_ATOMIC,
                rollout_len=128,
                chunk_len=16,
                ppo_epochs=5,
                warmup_critic_updates=6,
                actor_lr=1.8e-4,
                actor_lr_end=7.0e-5,
                critic_lr=5.0e-4,
                critic_lr_end=1.8e-4,
                entropy_coef_start=0.0040,
                entropy_coef_end=0.0018,
                kl_coef_start=0.0,
                kl_coef_end=0.0,
                shaping_scale=0.04,
                seed=21003011,
                device=device,
            )
            s1a_rec["ledger"] = vec.counts()
            save_json(s1a_rec_p, s1a_rec)
        finally:
            vec.close()

    # 4. Stage 1B: 250,000 Multi-Agent Cooperative Skills (all 6 skills cooperating LIVE in parallel!)
    s1b_dir = run_dir / "stage1_kbase/s1b_coop"
    s1b_rec_p = s1b_dir / "receipt.json"
    if s1b_rec_p.exists():
        s1b_rec = read(s1b_rec_p)
    else:
        vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, "s1b_coop"), 21004000, port_slot_offset=port_offset)
        try:
            s1b_rec = train_multi_skill_ppo_v9(
                vec,
                Path(s1a_rec["ckpt"]),
                base_prog,
                skill_to_slot,
                list(BASE_NEURAL_SKILLS_V9),
                BASE_ARCHETYPES,
                s1b_dir,
                "v9_s1b_coop",
                freeze_shared=False,
                total_env_steps=STAGE1B_COOP,
                rollout_len=128,
                chunk_len=16,
                ppo_epochs=5,
                warmup_critic_updates=2,
                actor_lr=1.2e-4,
                actor_lr_end=3.5e-5,
                critic_lr=3.5e-4,
                critic_lr_end=1.0e-4,
                entropy_coef_start=0.0020,
                entropy_coef_end=0.0005,
                kl_coef_start=0.0,
                kl_coef_end=0.0,
                shaping_scale=0.06,
                seed=21004011,
                device=device,
            )
            s1b_rec["ledger"] = vec.counts()
            save_json(s1b_rec_p, s1b_rec)
        finally:
            vec.close()

    kbase_ckpt = Path(s1b_rec["ckpt"])
    kbase_steps = int(bc_rec["demo_steps"] + s1a_rec["total_native_steps"] + s1b_rec["total_native_steps"])

    require(kbase_steps == 450000, "inexact K_base budget")
    # 5. P0 Audit Gate: Verify 100% skill coverage, 0 backbone steps, repeatable invocations > 1, & parallel multi-group execution > 0!
    aud_p = run_dir / "stage1_kbase/p0_audit.json"
    if not aud_p.exists():
        vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, "s1_p0_audit"), 21005000, port_slot_offset=port_offset)
        try:
            e_aud = eval_v9_program(vec, p_aud, base_prog, skill_to_slot, kbase_ckpt, column="dev_eval", device=device)
        finally:
            vec.close()
        par_rate = sum(e["planner_telemetry"]["parallel_group_rate"] for e in e_aud["episodes"]) / e_aud["n"]
        max_reinv = max(max(e["planner_telemetry"]["skill_invocation_counts"].values()) for e in e_aud["episodes"])
        zero_bb = all(e["planner_telemetry"]["backbone_agent_steps"] == 0 for e in e_aud["episodes"])
        print(
            f"[V9 P0 AUDIT] wins={e_aud['wins']}/48 ({e_aud['win_rate']*100:.1f}%) | "
            f"zero_backbone={zero_bb} | parallel_group_rate={par_rate*100:.1f}% | max_reinvocations={max_reinv}",
            flush=True,
        )
        require(zero_bb and par_rate > 0.15 and max_reinv >= 2, "P0 multi-group repeatable audit failed!")
        save_json(aud_p, dict(wins=e_aud["wins"], n=e_aud["n"], zero_backbone=zero_bb, parallel_group_rate=round(par_rate, 4), max_reinvocations=int(max_reinv)))

    # 6. Evaluate `K_base` default program + leave-one-out / single-skill diagnostics on dev_explore_150 & dev_confirm_150
    kb_dir = run_dir / "stage1_kbase/kbase_eval"
    kb_dir.mkdir(parents=True, exist_ok=True)
    kb_exp_p = kb_dir / "exp_kbase_default.json"
    kb_conf_p = kb_dir / "conf_kbase_default.json"
    kb_focus_p = kb_dir / "exp_kbase_focus_only.json"
    if not all(p.exists() for p in (kb_exp_p, kb_conf_p, kb_focus_p)):
        focus_only_prog = dict(
            plan_name="kbase_single_focus",
            rationale="Single-skill neural focus baseline for capability comparison.",
            min_dwell_steps=3,
            default_fallback=dict(skill_id="sk_focus_fire", role="primary", goal_mode="weakest_enemy"),
            tactical_rules=[
                dict(
                    rule_id="r_all",
                    when=dict(
                        opening_cells=["compact_balanced", "compact_melee", "spread_balanced", "spread_melee"],
                        phase="any",
                        min_live_spread=0.0,
                        max_live_spread=40.0,
                        require_pressured_ranged=False,
                        hp_thresh=0.65,
                        threat_dist=0.58,
                        require_enemy_splash_or_clump=False,
                        require_low_hp_enemy=False,
                        require_isolated_ally=False,
                        min_alive_allies=1,
                        max_alive_allies=6,
                    ),
                    assignments=[dict(group="remaining_allies", skill_id="sk_focus_fire", role="primary", goal_mode="weakest_enemy")],
                )
            ],
        )
        vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, "s1_kbase_eval"), 21006000, port_slot_offset=port_offset)
        try:
            if not kb_exp_p.exists():
                save_json(kb_exp_p, eval_v9_program(vec, p_exp, base_prog, skill_to_slot, kbase_ckpt, column="dev_eval", device=device))
            if not kb_conf_p.exists():
                save_json(kb_conf_p, eval_v9_program(vec, p_conf, base_prog, skill_to_slot, kbase_ckpt, column="dev_eval", device=device))
            if not kb_focus_p.exists():
                save_json(kb_focus_p, eval_v9_program(vec, p_exp, focus_only_prog, skill_to_slot, kbase_ckpt, column="dev_eval", device=device))
        finally:
            vec.close()

    kb_exp, kb_conf, kb_foc = read(kb_exp_p), read(kb_conf_p), read(kb_focus_p)
    print(
        f"[V9 STAGE 1 COMPLETE] K_base steps={kbase_steps:,} | focus_only_exp={kb_foc['wins']}/150 | "
        f"multi_group_exp={kb_exp['wins']}/150 | multi_group_conf={kb_conf['wins']}/150",
        flush=True,
    )

    kbase_meta = {
        sid: dict(slot=skill_to_slot[sid], archetype=BASE_ARCHETYPES[sid], source="K_base_450K")
        for sid in BASE_NEURAL_SKILLS_V9
    }
    state = dict(
        kbase_steps=kbase_steps,
        bc_rec=bc_rec,
        s1a_rec=s1a_rec,
        s1b_rec=s1b_rec,
        kbase_ckpt=str(kbase_ckpt),
        kbase_sha=sha(kbase_ckpt),
        gen_bc_ckpt=bc_rec["gen_bc_ckpt"],
        skill_to_slot=skill_to_slot,
        kbase_meta=kbase_meta,
        kbase_default_program=base_prog,
        eval_paths=dict(
            prim_focus_exp=str(prim_dir / "exp_prim_single_focus.json"),
            prim_focus_conf=str(prim_dir / "conf_prim_single_focus.json"),
            prim_default_exp=str(prim_dir / "exp_prim_default.json"),
            prim_default_conf=str(prim_dir / "conf_prim_default.json"),
            kbase_exp=str(kb_exp_p),
            kbase_conf=str(kb_conf_p),
            kbase_focus_exp=str(kb_focus_p),
        ),
    )
    save_json(st_p, state)
    return state



if __name__=="__main__":
    import sys
    torch.set_num_threads(1)
    if sys.argv[1]=="prepare":
        prepare()
    elif sys.argv[1]=="train":
        require(torch.cuda.is_available(), "CUDA required")
        run_stage1_kbase(torch.device("cuda:3"),8,80,DIR)
    else:
        raise ValueError(sys.argv)
