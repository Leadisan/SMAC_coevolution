"""BiCoSkill V8 (1.0M Steps, 4-GPU Parallel): Pure Skill-Composed Co-Evolution (Zero Monolithic Combat Backbone!).

Core Architecture & Scientific Contributions:
  1. ZERO Monolithic Combat Backbone:
       - 100.0% of alive agent-steps across EVERY episode are executed by explicit skills in library `K`
         via the unified skill-conditioned policy `a_i = pi_theta(o_i, h_i, z_i, r_i, g_i)` (or 0-RL primitives).
       - 100.0% of the `1,000,000` RL step budget goes into skills & multi-skill handovers:
           * `200K` Single-Agent Atomic Micro Skills (`20K` local-obs primitive BC + `180K` atomic PPO)
           * `250K` Multi-Agent Cooperative Skills (`sk_frontline_screen` + `sk_peel_cover` cooperating LIVE)
           * `350K` New Skill Exploration (`3 x 116.7K`, frozen shared perception + old adapters -> 0.0% forgetting!)
           * `200K` Joint Multi-Skill Composition & Handover Adaptation (`3 x 66.7K` LIVE under `TacticalProgramV8`!)
  2. True Multi-Group Parallel, Repeatable, Dynamic-Switching Upper Planning (`TacticalProgramV8`):
       - Disjoint subgroups execute DIFFERENT skills simultaneously on the same timestep (`parallel_group_rate > 0`).
       - NO one-shot limit: skills dynamically trigger, yield, and RE-TRIGGER throughout the battle!
  3. Fair 4-Group Core Ablation + External End-to-End MARL (`GEN-EQ 1.0M` from identical 20K primitive BC):
       - ① `Planning-Only (Primitives, 0 RL)` & ①b `Planning-Only (Frozen K_base, 450K)`
       - ② `Exploration-Only` (`1.0M` autonomous library + non-LLM statistical tactical selector, 0 LLM calls)
       - ③ `Decoupled` (EXACT SAME `1.0M` autonomous library + 3 `gemini-4-neon-high` planning calls at end)
       - ④ `BiCoSkill V8 Full` (`1.0M` bidirectional co-evolution: 3 rounds of LLM downward demand ->
           zero-forgetting skill RL -> joint multi-skill handover -> fresh cards -> `4-Neon-High` replanning!)
"""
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
from paper_coev.coev_v8.policy_v8 import load_v8_policy
from paper_coev.coev_v8.primitives_v8 import (
    BASE_NEURAL_SKILLS_V8,
    GOAL_MODES_V8,
    PRIMITIVE_SKILLS_V8,
    ROLES_V8,
)
from paper_coev.coev_v8.scheduler_v8 import (
    GROUP_SELECTORS_V8,
    PHASES_V8,
    TeamSkillSchedulerV8,
    atomic_micro_train_program_v8,
    default_neural_kbase_program_v8,
    default_primitive_program_v8,
    pure_focus_primitive_program_v8,
    sanitize_program_v8,
    tactical_program_v8_schema,
)
from paper_coev.coev_v8.skill_tasks_v8 import (
    ARCHETYPES_V8,
    PARTNER_GROUPS_V8,
    autonomous_qd_task_v8,
    build_skill_capability_card_v8,
    diagnose_tactical_program_v8,
    insert_trial_rule_into_program_v8,
    skill_task_v8_schema,
    statistical_tactical_selector_v8,
    task_to_trial_rule_v8,
    validate_skill_task_v8,
)
from paper_coev.coev_v8.trainer_v8 import (
    collect_primitive_demos_and_bc_v8,
    train_multi_skill_ppo_v8,
)
from paper_coev.config import ROOT
from paper_coev.protocol import assert_paired, digest, save_json, validate_panel
from paper_coev.vec_env import SubprocSMACVecEnv

RUNS = ROOT / "paper_coev/runs"
INIT_D0_JSON = RUNS / "bicoskill_v52_main_s1400/init_P0_D0.json"
DIR = RUNS / "bicoskill_v8_1m_s2000"
MODEL = "gemini-4-neon-high"
CPU = torch.device("cpu")

# Exact 1,000,000-step Pure Skill Budget (0 monolithic backbone steps!)
STAGE1_BC_DEMO = 20_000
STAGE1A_ATOMIC = 180_000          # 20K + 180K = 200,000 single-agent atomic skills
STAGE1B_COOP = 250_000            # 250,000 multi-agent cooperative skills -> 450,000 K_base!
N_ROUNDS = 3
ROUND_EXPLORE_STEPS = (116_664, 116_664, 116_664)   # Sum = 349,992 (~350K new skill exploration)
ROUND_HANDOVER_STEPS = (66_672, 66_672, 66_664)     # Sum = 200,008 (~200K joint handover adaptation)
# Grand total RL steps = 450,000 + 349,992 + 200,008 = 1,000,000 EXACT!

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


def ask_llm_v8(name: str, prompt: str, schema: Dict[str, Any], run_dir: Path = DIR) -> Dict[str, Any]:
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
            print(f"[V8 LLM RETRY {name} #{retry+1}/4] {last_err}", flush=True)
            time.sleep(5)
    raise RuntimeError(f"LLM call `{name}` failed after 4 attempts: {last_err}")


def ask_llm_task_v8(
    name: str, prompt: str, existing_neural_skills: Sequence[str], run_dir: Path = DIR
) -> Dict[str, Any]:
    schema = skill_task_v8_schema(existing_neural_skills)
    folder = run_dir / "calls" / name
    acc = folder / "accepted.json"
    h = digest([prompt, schema, MODEL, "v8_task_gate"])
    if acc.exists():
        rec = read(acc)
        require(rec["input"] == h, f"changed task prompt on resume: {name}")
        validate_skill_task_v8(rec["answer"], existing_neural_skills)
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
            print(f"[V8 TASK TRANSIENT RETRY {name} #{retry+1}/4] {last_err}", flush=True)
            time.sleep(5)
            continue
        try:
            validate_skill_task_v8(ans, existing_neural_skills)
            save_json(acc, dict(input=h, model=MODEL, answer=ans, attempt=out.name, retries=retry))
            return ans
        except Exception as exc:
            last_err = str(exc)
            save_json(out / "semantic_rejection.json", dict(error=last_err, answer=ans))
            print(f"[V8 TASK SEMANTIC RETRY {name} #{retry+1}/4] {last_err}", flush=True)
            cur_prompt = (
                prompt
                + f"\n\nPREVIOUS OUTPUT FAILED EXECUTABLE SEMANTIC VALIDATION: {last_err}\n"
                "Fix the incompatible trigger_hints / target_group / partner_group fields cleanly."
            )
    raise RuntimeError(f"LLM skill task `{name}` failed after 4 attempts: {last_err}")


def eval_v8_program(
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
    pol = load_v8_policy(policy_ckpt, device)[0].eval() if policy_ckpt is not None else None
    sched = TeamSkillSchedulerV8(program, skill_to_slot, pol, vec.n_envs, device, race="protoss")
    d = vec.evaluate_panel(panel, sched, column=column) if is_ledger else vec.evaluate_panel(panel, sched, deterministic=True, strict_restart=True)
    assert_paired(d, d)
    require(d["panel_sha256"] == panel["sha256"] and len(d["episodes"]) == panel["n_episodes"], "panel mismatch")
    # Strict Zero-Backbone Audit Invariant!
    for ep in d["episodes"]:
        tel = ep.get("planner_telemetry", {})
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
        "p0_audit_48": build_fresh_panel(ex, "v8_p0_audit_48", 20000000, 48, regime="in_dist", n_units=5),
        "dev_explore_150": build_fresh_panel(ex, "v8_dev_explore_150", 20010000, 150, regime="in_dist", n_units=5),
        "dev_confirm_150": build_fresh_panel(ex, "v8_dev_confirm_150", 20020000, 150, regime="in_dist", n_units=5),
        "final_confirm_150": build_fresh_panel(ex, "v8_final_confirm_150", 20030000, 150, regime="in_dist", n_units=5),
        "blind_300": build_fresh_panel(ex, "v8_blind_test_300", 20050000, 300, regime="in_dist", n_units=5),
        "ood_roster_150": build_fresh_panel(ex, "v8_ood_roster_150", 20060000, 150, regime="ood_roster", n_units=5),
        "ood_surrounded_150": build_fresh_panel(ex, "v8_ood_surrounded_150", 20070000, 150, regime="ood_spawn_surrounded", n_units=5),
        "blind_6v6_150": build_fresh_panel(ex, "v8_blind_6v6_150", 20080000, 150, regime="in_dist", n_units=6),
    }
    proto = dict(
        name="BiCoSkill_V8_1M_PureSkillComposed_CoEvolution",
        monolithic_combat_backbone=False,
        model=MODEL,
        budget_breakdown=dict(
            stage1_bc_demo=STAGE1_BC_DEMO,
            stage1a_atomic_skills=STAGE1A_ATOMIC,
            stage1b_coop_skills=STAGE1B_COOP,
            stage2_new_skill_exploration=sum(ROUND_EXPLORE_STEPS),
            stage2_joint_handover_adaptation=sum(ROUND_HANDOVER_STEPS),
            total_rl_steps=STAGE1_BC_DEMO + STAGE1A_ATOMIC + STAGE1B_COOP + sum(ROUND_EXPLORE_STEPS) + sum(ROUND_HANDOVER_STEPS),
        ),
        history_excluded_count=len(ex.files),
        panels={k: p["sha256"] for k, p in panels.items()},
    )
    print("V8 1M preflight OK:", {k: (p["n_episodes"], p["sha256"][:12]) for k, p in panels.items()}, flush=True)
    if execute:
        run_dir.mkdir(parents=True, exist_ok=True)
        save_json(run_dir / "protocol.json", proto)
        for k, p in panels.items():
            save_json(run_dir / "panels" / f"{k}.json", p)
    return proto


def llm_propose_skill_task_v8(
    call_name: str,
    cur_prog: Dict[str, Any],
    cur_exp: Dict[str, Any],
    lib_exp: Dict[str, Dict[str, Any]],
    cards: Dict[str, Dict[str, Any]],
    skill_meta: Dict[str, Dict[str, Any]],
    run_dir: Path,
) -> Dict[str, Any]:
    diag = diagnose_tactical_program_v8("active_current", cur_exp, lib_exp)
    save_json(run_dir / f"decisions/diag_{call_name}.json", diag)
    existing_neural = sorted(skill_meta.keys())
    prompt = (
        "You are the upper-level tactical strategist in BiCoSkill V8 (SMACv2 Protoss 5v5, ZERO monolithic combat backbone!).\n"
        "The ENTIRE battle is executed 100% by composing learned multi-agent skills across simultaneous unit groups and phases.\n"
        "Your job is to inspect `active_diagnosis` and `skill_capability_cards`, identify the HIGHEST-VALUE missing multi-agent\n"
        "micro or cooperative capability (Type C common failures), and propose ONE new executable `SkillTaskSpecV8` for lower-level RL!\n"
        "High-value tactical skill directions to consider (inspired by SMACv2 cooperative micro):\n"
        "  - Dispersed partner synchronized engagement & isolated-ally rescue (`isolated_ally_rescue`)\n"
        "  - Zealot vs Stalker positional front/back division & opening screen (`frontline_screen_division`)\n"
        "  - Weapon-cooldown kiting movement & re-engagement timing (`cooldown_kite_tempo`)\n"
        "  - Anti-splash ranged spacing & high-threat/Colossus focus burst (`antisplash_spread` / `focus_burst`)\n"
        "  - Teammate cover for wounded/pressured ranged retreat (`peel_and_cover_retreat`)\n"
        "  - Low-HP enemy pursuit while wounded/remaining allies hold formation (`pursuit_and_hold`)\n"
        "  - Dispersed squad regrouping toward ranged anchor into sustained firing line (`regroup_and_form`)\n"
        "STRICT SEMANTIC RULES:\n"
        "  - `target_group='pressured_ranged'` or `partner_group` containing `pressured` REQUIRES `require_pressured_ranged=true`.\n"
        "  - `target_group='isolated_ally'` or `partner_group='nearest_ally_to_isolated'` REQUIRES `require_isolated_ally=true`.\n"
        "  - `partner_group` MUST differ from `target_group`.\n"
        "  - `skill_name` must be lowercase snake_case (`^[a-z][a-z0-9_]*$`), unique, and distinct from existing skills.\n"
        "Output JSON only. No tools, files, commands, or web.\n"
        + json.dumps(
            dict(
                round_tag=call_name,
                current_tactical_program=cur_prog,
                existing_neural_skills=skill_meta,
                active_diagnosis=diag,
                skill_capability_cards=cards,
            ),
            sort_keys=True,
        )
    )
    ans = ask_llm_task_v8(f"demand_{call_name}", prompt, existing_neural, run_dir=run_dir)
    save_json(run_dir / f"decisions/demand_{call_name}.json", ans)
    print(
        f"[V8 DEMAND {call_name}] ({ans['behavior_archetype']}, cells={ans['target_cells']}, "
        f"phase={ans['active_phase']}, grp={ans['target_group']}+{ans['partner_group']}) name={ans['skill_name']}",
        flush=True,
    )
    return ans


def llm_replan_program_v8(
    call_name: str,
    cur_prog: Dict[str, Any],
    cur_exp: Dict[str, Any],
    cur_conf: Dict[str, Any],
    available_skills: Dict[str, Dict[str, Any]],
    skill_to_slot: Dict[str, int],
    policy_ckpt: Optional[Path],
    lib_exp: Dict[str, Dict[str, Any]],
    cards: Dict[str, Dict[str, Any]],
    p_exp: Dict[str, Any],
    p_conf: Dict[str, Any],
    workers: int,
    port_offset: int,
    run_dir: Path,
    seed: int,
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """`gemini-4-neon-high` multi-group repeatable tactical program optimization + `dev_confirm_150` gate."""
    diag = diagnose_tactical_program_v8("active_current", cur_exp, lib_exp)
    save_json(run_dir / f"decisions/replan_diag_{call_name}.json", diag)
    schema = tactical_program_v8_schema(list(available_skills.keys()))
    prompt = (
        "You are the upper-level tactical commander in BiCoSkill V8 (SMACv2 Protoss 5v5, ZERO monolithic combat backbone!).\n"
        "You govern WHAT skills run, WHO executes them (disjoint parallel groups!), WHEN they switch/repeat, and WHERE (`goal_mode`)!\n"
        "You are given ONLY `dev_explore_150` evidence:\n"
        "  1. `active_diagnosis`: per-cell wins/losses, battle anatomy (`first_death_step`, `engage_spread`, `focus_conc`,\n"
        "     `multi_drop`), skill step shares, mean repeatable invocations per episode, parallel group rate, and cross-plan table.\n"
        "  2. `skill_capability_cards`: freshly measured per-skill cards on the CURRENT policy showing paired saved/lost\n"
        "     in each cell (`compact_balanced`, `compact_melee`, `spread_balanced`, `spread_melee`) and `action_changed_episodes`.\n"
        "Propose 3 distinct, parsimonious `TacticalProgramV8` compositions to evaluate live on `dev_confirm_150`:\n"
        "  - Use multi-group parallel assignments (e.g. `pressured_ranged` peels while `nearest_melee_to_pressured` screens and\n"
        "    `remaining_allies` focus-fire; or `all_melee` screens while `all_ranged` kites/anti-splash spreads!).\n"
        "  - Skills are REPEATABLE: tune `phase`, `min_live_spread`, `hp_thresh`, `threat_dist`, `require_isolated_ally`,\n"
        "    `require_enemy_splash_or_clump`, `require_low_hp_enemy`, and `min_dwell_steps` cleanly.\n"
        "  - Deploy newly discovered skills strictly on cells/phases where their card shows positive net gain (and keep strong base skills elsewhere!).\n"
        "Output JSON only. No tools, files, commands, or web.\n"
        + json.dumps(
            dict(
                current_tactical_program=cur_prog,
                available_skills=available_skills,
                active_diagnosis=diag,
                skill_capability_cards=cards,
            ),
            sort_keys=True,
        )
    )
    ans = ask_llm_v8(f"replan_{call_name}", prompt, schema, run_dir=run_dir)
    save_json(run_dir / f"decisions/replan_{call_name}.json", ans)

    ev_dir = run_dir / f"replan_evals/{call_name}"
    ev_dir.mkdir(parents=True, exist_ok=True)
    cands = [(f"cand_{i}", sanitize_program_v8(cp)) for i, cp in enumerate(ans["candidate_programs"])]

    missing = [
        (pk, pnl, nm, pr)
        for pk, pnl in (("exp", p_exp), ("conf", p_conf))
        for nm, pr in cands
        if not (ev_dir / f"{pk}_{nm}.json").exists()
    ]
    if missing:
        vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, f"replan_{call_name}"), seed, port_slot_offset=port_offset)
        try:
            for pk, pnl, nm, pr in missing:
                d = eval_v8_program(vec, pnl, pr, skill_to_slot, policy_ckpt, column="dev_eval", device=device)
                save_json(ev_dir / f"{pk}_{nm}.json", d)
                par_m = float(sum(e["planner_telemetry"]["parallel_group_rate"] for e in d["episodes"]) / d["n"])
                print(
                    f"[V8 replan {call_name} {pk}] {nm} ({pr['plan_name']}, {len(pr['tactical_rules'])} rules, par={par_m*100:.1f}%): {d['wins']}/{d['n']}",
                    flush=True,
                )
        finally:
            vec.close()

    best_prog, best_exp, best_conf = cur_prog, cur_exp, cur_conf
    best_net = 0
    cand_rows = {}
    for nm, pr in cands:
        ec = read(ev_dir / f"conf_{nm}.json")
        ee = read(ev_dir / f"exp_{nm}.json")
        assert_paired(cur_conf, ec)
        cmp_c = compare(ec["outcomes"], cur_conf["outcomes"])
        cand_rows[nm] = dict(plan_name=pr["plan_name"], n_rules=len(pr["tactical_rules"]), exp_wins=ee["wins"], conf_wins=ec["wins"], conf_vs_inc=cmp_c)
        if cmp_c["net"] > best_net:
            best_net = int(cmp_c["net"])
            best_prog, best_exp, best_conf = pr, ee, ec

    rec = dict(call_name=call_name, adopted_new=(best_net > 0), best_conf_net=best_net, selected_program=best_prog, candidates=cand_rows)
    save_json(run_dir / f"decisions/confirm_{call_name}.json", rec)
    print(f"[V8 CONFIRM {call_name}] adopted={rec['adopted_new']} (net={best_net:+d}) -> {best_prog['plan_name']} ({best_conf['wins']}/150)", flush=True)
    return best_prog, best_exp, best_conf, rec


# =====================================================================
# MODULAR 4-GPU STAGES
# =====================================================================

def run_stage1_kbase(device: torch.device, workers: int, port_offset: int, run_dir: Path) -> Dict[str, Any]:
    """Stage 0 (Primitives Floor + P0 Multi-Group Audit) + Stage 1 (450K Shared K_base: 200K atomic + 250K coop)."""
    prepare(run_dir, execute=True)
    st_p = run_dir / "stage1_kbase/state.json"
    if st_p.exists():
        print("[V8 STAGE 1] Already complete, loading cached state.", flush=True)
        return read(st_p)

    p_aud = validate_panel(read(run_dir / "panels/p0_audit_48.json"))
    p_exp = validate_panel(read(run_dir / "panels/dev_explore_150.json"))
    p_conf = validate_panel(read(run_dir / "panels/dev_confirm_150.json"))

    # 1. Primitive 0-RL Floor Evaluation (zero neural policy!)
    prim_dir = run_dir / "stage1_kbase/primitives_eval"
    prim_dir.mkdir(parents=True, exist_ok=True)
    prim_progs = {
        "prim_single_focus": pure_focus_primitive_program_v8(),
        "prim_default": default_primitive_program_v8(),
    }
    miss_p = [(pk, pnl, nm) for pk, pnl in (("exp", p_exp), ("conf", p_conf)) for nm in prim_progs if not (prim_dir / f"{pk}_{nm}.json").exists()]
    if miss_p:
        vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, "s1_prim_eval"), 20001000, port_slot_offset=port_offset)
        try:
            for pk, pnl, nm in miss_p:
                d = eval_v8_program(vec, pnl, prim_progs[nm], {}, None, column="dev_eval", device=device)
                save_json(prim_dir / f"{pk}_{nm}.json", d)
                par_m = sum(e["planner_telemetry"]["parallel_group_rate"] for e in d["episodes"]) / d["n"]
                print(f"[V8 PRIM 0-RL {pk}] {nm:18s}: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%, par={par_m*100:.1f}%)", flush=True)
        finally:
            vec.close()

    # 2. Stage 1A-i: 20,000 Primitive Demo Steps + Matched BC Init (`v8_bc_init.pt` & `gen_bc_init.pt`)
    bc_dir = run_dir / "stage1_kbase/bc_init"
    bc_rec_p = bc_dir / "bc_receipt.json"
    if bc_rec_p.exists():
        bc_rec = read(bc_rec_p)
    else:
        vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, "s1_bc_demo"), 20002000, port_slot_offset=port_offset)
        try:
            bc_rec = collect_primitive_demos_and_bc_v8(vec, bc_dir, demo_steps=STAGE1_BC_DEMO, seed=20002011, device=device)
            bc_rec["ledger"] = vec.counts()
            save_json(bc_rec_p, bc_rec)
        finally:
            vec.close()

    skill_to_slot = {sid: i for i, sid in enumerate(BASE_NEURAL_SKILLS_V8)}
    base_prog = default_neural_kbase_program_v8()

    # 3. Stage 1A-ii: 180,000 Base Single-Agent Micro Skills (matched BC program, 100% alive agents train!)
    s1a_dir = run_dir / "stage1_kbase/s1a_atomic"
    s1a_rec_p = s1a_dir / "receipt.json"
    if s1a_rec_p.exists():
        s1a_rec = read(s1a_rec_p)
    else:
        vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, "s1a_atomic"), 20003000, port_slot_offset=port_offset)
        try:
            s1a_rec = train_multi_skill_ppo_v8(
                vec,
                Path(bc_rec["v8_bc_ckpt"]),
                base_prog,
                skill_to_slot,
                list(BASE_NEURAL_SKILLS_V8),
                BASE_ARCHETYPES,
                s1a_dir,
                "v8_s1a_atomic",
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
                seed=20003011,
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
        vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, "s1b_coop"), 20004000, port_slot_offset=port_offset)
        try:
            s1b_rec = train_multi_skill_ppo_v8(
                vec,
                Path(s1a_rec["ckpt"]),
                base_prog,
                skill_to_slot,
                list(BASE_NEURAL_SKILLS_V8),
                BASE_ARCHETYPES,
                s1b_dir,
                "v8_s1b_coop",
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
                seed=20004011,
                device=device,
            )
            s1b_rec["ledger"] = vec.counts()
            save_json(s1b_rec_p, s1b_rec)
        finally:
            vec.close()

    kbase_ckpt = Path(s1b_rec["ckpt"])
    kbase_steps = int(bc_rec["demo_steps"] + s1a_rec["total_native_steps"] + s1b_rec["total_native_steps"])

    # 5. P0 Audit Gate: Verify 100% skill coverage, 0 backbone steps, repeatable invocations > 1, & parallel multi-group execution > 0!
    aud_p = run_dir / "stage1_kbase/p0_audit.json"
    if not aud_p.exists():
        vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, "s1_p0_audit"), 20005000, port_slot_offset=port_offset)
        try:
            e_aud = eval_v8_program(vec, p_aud, base_prog, skill_to_slot, kbase_ckpt, column="dev_eval", device=device)
        finally:
            vec.close()
        par_rate = sum(e["planner_telemetry"]["parallel_group_rate"] for e in e_aud["episodes"]) / e_aud["n"]
        max_reinv = max(max(e["planner_telemetry"]["skill_invocation_counts"].values()) for e in e_aud["episodes"])
        zero_bb = all(e["planner_telemetry"]["backbone_agent_steps"] == 0 for e in e_aud["episodes"])
        print(
            f"[V8 P0 AUDIT] wins={e_aud['wins']}/48 ({e_aud['win_rate']*100:.1f}%) | "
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
        vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, "s1_kbase_eval"), 20006000, port_slot_offset=port_offset)
        try:
            if not kb_exp_p.exists():
                save_json(kb_exp_p, eval_v8_program(vec, p_exp, base_prog, skill_to_slot, kbase_ckpt, column="dev_eval", device=device))
            if not kb_conf_p.exists():
                save_json(kb_conf_p, eval_v8_program(vec, p_conf, base_prog, skill_to_slot, kbase_ckpt, column="dev_eval", device=device))
            if not kb_focus_p.exists():
                save_json(kb_focus_p, eval_v8_program(vec, p_exp, focus_only_prog, skill_to_slot, kbase_ckpt, column="dev_eval", device=device))
        finally:
            vec.close()

    kb_exp, kb_conf, kb_foc = read(kb_exp_p), read(kb_conf_p), read(kb_focus_p)
    print(
        f"[V8 STAGE 1 COMPLETE] K_base steps={kbase_steps:,} | focus_only_exp={kb_foc['wins']}/150 | "
        f"multi_group_exp={kb_exp['wins']}/150 | multi_group_conf={kb_conf['wins']}/150",
        flush=True,
    )

    kbase_meta = {
        sid: dict(slot=skill_to_slot[sid], archetype=BASE_ARCHETYPES[sid], source="K_base_450K")
        for sid in BASE_NEURAL_SKILLS_V8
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


def run_track_planonly(device: torch.device, workers: int, port_offset: int, run_dir: Path) -> Dict[str, Any]:
    """Track on cuda:2: ① Planning-Only (0-RL Primitives) AND ①b Planning-Only (Frozen 450K K_base)."""
    s1 = read(run_dir / "stage1_kbase/state.json")
    p_exp = validate_panel(read(run_dir / "panels/dev_explore_150.json"))
    p_conf = validate_panel(read(run_dir / "panels/dev_confirm_150.json"))

    # ①a: Pure 0-RL Primitives (3 rounds of 4-Neon-High tactical program planning!)
    prim_avail = {sid: dict(type="primitive_0rl") for sid in PRIMITIVE_SKILLS_V8}
    po_prim_prog = default_primitive_program_v8()
    po_prim_exp = read(Path(s1["eval_paths"]["prim_default_exp"]))
    po_prim_conf = read(Path(s1["eval_paths"]["prim_default_conf"]))
    po_prim_lib = {"prim_single_focus": read(Path(s1["eval_paths"]["prim_focus_exp"])), "prim_default": po_prim_exp}
    po_prim_cards = {
        "prim_multi_group_vs_single_focus": build_skill_capability_card_v8(
            po_prim_lib["prim_single_focus"], po_prim_exp, "prim_kite_cooldown", "cooldown_kite_tempo",
            policy_sha="primitive_0rl", reference_name="prim_single_focus", probe_description="default_multi_group_primitives"
        )
    }
    for it in range(1, N_ROUNDS + 1):
        po_prim_prog, po_prim_exp, po_prim_conf, _ = llm_replan_program_v8(
            f"planonly_prim_r{it}", po_prim_prog, po_prim_exp, po_prim_conf, prim_avail, {}, None,
            po_prim_lib, po_prim_cards, p_exp, p_conf, workers, port_offset, run_dir, 20100000 + it * 1000, device
        )
        po_prim_lib[f"po_prim_r{it}"] = po_prim_exp

    # ①b: Frozen 450K K_base (0 extra RL steps, 3 rounds of 4-Neon-High tactical program planning!)
    kbase_ckpt = Path(s1["kbase_ckpt"])
    po_kb_prog = s1["kbase_default_program"]
    po_kb_exp = read(Path(s1["eval_paths"]["kbase_exp"]))
    po_kb_conf = read(Path(s1["eval_paths"]["kbase_conf"]))
    po_kb_lib = {"kbase_focus_only": read(Path(s1["eval_paths"]["kbase_focus_exp"])), "kbase_default": po_kb_exp}
    po_kb_cards = {
        "kbase_multi_group_vs_focus_only": build_skill_capability_card_v8(
            po_kb_lib["kbase_focus_only"], po_kb_exp, "sk_kite_cooldown", "cooldown_kite_tempo",
            policy_sha=s1["kbase_sha"], reference_name="kbase_focus_only", probe_description="kbase_multi_group_default"
        )
    }
    for it in range(1, N_ROUNDS + 1):
        po_kb_prog, po_kb_exp, po_kb_conf, _ = llm_replan_program_v8(
            f"planonly_kbase_r{it}", po_kb_prog, po_kb_exp, po_kb_conf, s1["kbase_meta"], s1["skill_to_slot"], kbase_ckpt,
            po_kb_lib, po_kb_cards, p_exp, p_conf, workers, port_offset, run_dir, 20150000 + it * 1000, device
        )
        po_kb_lib[f"po_kbase_r{it}"] = po_kb_exp

    out = dict(
        planning_only_prim_program=po_prim_prog,
        planning_only_prim_conf_wins=int(po_prim_conf["wins"]),
        planning_only_kbase_program=po_kb_prog,
        planning_only_kbase_conf_wins=int(po_kb_conf["wins"]),
    )
    save_json(run_dir / "track_planonly/state.json", out)
    print(f"[V8 TRACK PLAN-ONLY DONE] Prim={po_prim_conf['wins']}/150 | K_base={po_kb_conf['wins']}/150", flush=True)
    return out


def run_track_gen(device: torch.device, workers: int, port_offset: int, run_dir: Path) -> Dict[str, Any]:
    """Track on cuda:3: External End-to-End Monolithic PPO `GEN-EQ (1.0M)` from exact same 20K primitive BC!"""
    bc_rec = read(run_dir / "stage1_kbase/bc_init/bc_receipt.json")
    gen_bc = Path(bc_rec["gen_bc_ckpt"])
    demo_steps = int(bc_rec["demo_steps"])
    ppo_target = 1_000_000 - demo_steps  # 980,000 exact!
    out_dir = run_dir / "track_gen/gen_eq_1m"
    rec_p = out_dir / "receipt.json"
    if rec_p.exists():
        rec = read(rec_p)
    else:
        unit = 128 * workers
        steps_al = max(2 * unit, int(round(ppo_target / unit)) * unit)
        seg1_steps = (steps_al // (2 * unit)) * unit
        seg2_steps = steps_al - seg1_steps
        d0 = read(INIT_D0_JSON)["contract"]

        seg1_dir = out_dir / "seg1"
        seg1_p = seg1_dir / "receipt.json"
        if seg1_p.exists():
            seg1_rec = read(seg1_p)
        else:
            vec1 = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, "gen_s1"), 20500000, port_slot_offset=port_offset)
            try:
                env1 = V52AlignedCombatEnv(vec1, plan_none(), d0, None, device)
                train_v41_ppo(
                    env1, seg1_dir, "v8_gen_eq_s1", total_env_steps=seg1_steps, regime="in_dist", seed=20500041, device=device,
                    init_ckpt=gen_bc, ref_ckpt=gen_bc, override_logit_scale=1.0, kl_coef_start=0.005, kl_end_frac=0.12,
                    entropy_coef_start=0.0040, entropy_coef_end=0.0012, actor_lr=1.8e-4, actor_lr_end=6.0e-5,
                    critic_lr=5.0e-4, critic_lr_end=1.6e-4, clip_eps=0.14, target_kl=0.025, rollout_len=128, chunk_len=16,
                    ppo_epochs=5, num_mini_batch=2, warmup_critic_updates=6, log_interval_updates=24,
                )
                l1 = vec1.counts()
                seg1_rec = dict(ckpt=str(seg1_dir / "model_final.pt"), ledger=l1, steps=int(sum(l1.values())))
                save_json(seg1_p, seg1_rec)
            finally:
                vec1.close()

        seg2_dir = out_dir / "seg2"
        seg2_p = seg2_dir / "receipt.json"
        if seg2_p.exists():
            seg2_rec = read(seg2_p)
        else:
            vec2 = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, "gen_s2"), 20550000, port_slot_offset=port_offset)
            try:
                env2 = V52AlignedCombatEnv(vec2, plan_none(), d0, None, device)
                train_v41_ppo(
                    env2, seg2_dir, "v8_gen_eq_s2", total_env_steps=seg2_steps, regime="in_dist", seed=20550041, device=device,
                    init_ckpt=Path(seg1_rec["ckpt"]), ref_ckpt=gen_bc, override_logit_scale=1.0, kl_coef_start=0.0, kl_end_frac=0.01,
                    entropy_coef_start=0.0010, entropy_coef_end=0.0003, actor_lr=6.0e-5, actor_lr_end=2.0e-5,
                    critic_lr=1.6e-4, critic_lr_end=6.0e-5, clip_eps=0.12, target_kl=0.018, rollout_len=128, chunk_len=16,
                    ppo_epochs=5, num_mini_batch=2, warmup_critic_updates=1, log_interval_updates=32,
                )
                l2 = vec2.counts()
                seg2_rec = dict(ckpt=str(seg2_dir / "model_final.pt"), ledger=l2, steps=int(sum(l2.values())))
                save_json(seg2_p, seg2_rec)
            finally:
                vec2.close()

        final_ckpt = Path(seg2_rec["ckpt"])
        rec = dict(
            ckpt=str(final_ckpt),
            final_sha=sha(final_ckpt),
            demo_steps=demo_steps,
            ppo_steps=int(seg1_rec["steps"] + seg2_rec["steps"]),
            total_steps=int(demo_steps + seg1_rec["steps"] + seg2_rec["steps"]),
            segments=[seg1_rec, seg2_rec],
        )
        save_json(rec_p, rec)
    save_json(run_dir / "track_gen/state.json", rec)
    print(f"[V8 TRACK GEN-EQ DONE] total_steps={rec['total_steps']:,}", flush=True)
    return rec


def run_track_auto(device: torch.device, workers: int, port_offset: int, run_dir: Path) -> Dict[str, Any]:
    """Track on cuda:1: ② Exploration-Only & ③ Decoupled (SHARED 1.0M autonomous skill library!)."""
    s1 = read(run_dir / "stage1_kbase/state.json")
    p_exp = validate_panel(read(run_dir / "panels/dev_explore_150.json"))
    p_conf = validate_panel(read(run_dir / "panels/dev_confirm_150.json"))

    skill_to_slot = dict(s1["skill_to_slot"])
    skill_meta = dict(s1["kbase_meta"])
    archetypes = dict(BASE_ARCHETYPES)
    cur_ckpt = Path(s1["kbase_ckpt"])
    cur_prog = sanitize_program_v8(s1["kbase_default_program"])
    cur_exp = read(Path(s1["eval_paths"]["kbase_exp"]))
    cur_conf = read(Path(s1["eval_paths"]["kbase_conf"]))
    auto_lib_exp = {"kbase_default": cur_exp}
    discovered_tasks: Dict[str, Dict[str, Any]] = {}
    stage2_steps = 0
    round_logs = []

    for r in range(1, N_ROUNDS + 1):
        task = autonomous_qd_task_v8(r, cur_exp, list(skill_to_slot.keys()))
        sid = f"sk_{task['skill_name']}"[:40]
        slot = len(skill_to_slot)
        skill_to_slot[sid] = slot
        archetypes[sid] = str(task["behavior_archetype"])
        skill_meta[sid] = dict(slot=slot, archetype=task["behavior_archetype"], source=f"auto_r{r}", task=task)
        discovered_tasks[sid] = task
        save_json(run_dir / f"decisions/auto_task_r{r}.json", task)

        trial_prog = insert_trial_rule_into_program_v8(cur_prog, sid, task, plan_name=f"auto_trial_r{r}")

        # Step A: 116.7K Zero-Forgetting New Skill Exploration (frozen shared perception + old adapters!)
        ex_dir = run_dir / f"track_auto/r{r}_explore"
        ex_p = ex_dir / "receipt.json"
        if ex_p.exists():
            ex_rec = read(ex_p)
        else:
            vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, f"auto_ex_r{r}"), 20200000 + r * 10000, port_slot_offset=port_offset)
            try:
                ex_rec = train_multi_skill_ppo_v8(
                    vec, cur_ckpt, trial_prog, skill_to_slot, [sid], archetypes, ex_dir, f"auto_r{r}_ex",
                    freeze_shared=True, warm_copy_from=(task["parent_skill_id"], sid),
                    weights_by_skill={sid: task["reward_weights"]}, target_cells=task["target_cells"], focused_frac=0.60,
                    total_env_steps=ROUND_EXPLORE_STEPS[r - 1], rollout_len=96, chunk_len=16, ppo_epochs=5, num_mini_batch=4, warmup_critic_updates=2,
                    actor_lr=2.5e-4, actor_lr_end=5.0e-5, critic_lr=6.0e-4, critic_lr_end=1.5e-4, entropy_coef_start=0.0040, entropy_coef_end=0.0010,
                    kl_coef_start=0.0, kl_coef_end=0.0, shaping_scale=0.12,
                    seed=20200031 + r * 10000, device=device,
                )
                ex_rec["ledger"] = vec.counts()
                save_json(ex_p, ex_rec)
            finally:
                vec.close()
        stage2_steps += int(ex_rec["total_native_steps"])
        cur_ckpt = Path(ex_rec["ckpt"])

        # Step B: 66.7K Joint Multi-Skill Composition & Handover Adaptation LIVE under `trial_prog`!
        ho_dir = run_dir / f"track_auto/r{r}_handover"
        ho_p = ho_dir / "receipt.json"
        if ho_p.exists():
            ho_rec = read(ho_p)
        else:
            vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, f"auto_ho_r{r}"), 20250000 + r * 10000, port_slot_offset=port_offset)
            try:
                ho_rec = train_multi_skill_ppo_v8(
                    vec, cur_ckpt, trial_prog, skill_to_slot, list(skill_to_slot.keys()), archetypes, ho_dir, f"auto_r{r}_ho",
                    freeze_shared=False, weights_by_skill={sid: task["reward_weights"]}, target_cells=task["target_cells"], focused_frac=0.35,
                    total_env_steps=ROUND_HANDOVER_STEPS[r - 1], rollout_len=96, chunk_len=16, ppo_epochs=5, num_mini_batch=4, warmup_critic_updates=1,
                    actor_lr=1.6e-4, actor_lr_end=4.0e-5, critic_lr=4.5e-4, critic_lr_end=1.0e-4, entropy_coef_start=0.0030, entropy_coef_end=0.0006,
                    kl_coef_start=0.0, kl_coef_end=0.0, shaping_scale=0.04,
                    seed=20250031 + r * 10000, device=device,
                )
                ho_rec["ledger"] = vec.counts()
                save_json(ho_p, ho_rec)
            finally:
                vec.close()
        stage2_steps += int(ho_rec["total_native_steps"])
        cur_ckpt = Path(ho_rec["ckpt"])

        # Non-LLM round evaluation (base program vs trial program)
        ev_dir = run_dir / f"track_auto/r{r}_eval"
        ev_dir.mkdir(parents=True, exist_ok=True)
        b_exp_p, b_conf_p = ev_dir / "base_exp.json", ev_dir / "base_conf.json"
        t_exp_p, t_conf_p = ev_dir / "trial_exp.json", ev_dir / "trial_conf.json"
        if not all(p.exists() for p in (b_exp_p, b_conf_p, t_exp_p, t_conf_p)):
            vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, f"auto_ev_r{r}"), 20260000 + r * 100, port_slot_offset=port_offset)
            try:
                if not b_exp_p.exists():
                    save_json(b_exp_p, eval_v8_program(vec, p_exp, cur_prog, skill_to_slot, cur_ckpt, column="dev_eval", device=device))
                if not b_conf_p.exists():
                    save_json(b_conf_p, eval_v8_program(vec, p_conf, cur_prog, skill_to_slot, cur_ckpt, column="dev_eval", device=device))
                if not t_exp_p.exists():
                    save_json(t_exp_p, eval_v8_program(vec, p_exp, trial_prog, skill_to_slot, cur_ckpt, column="dev_eval", device=device))
                if not t_conf_p.exists():
                    save_json(t_conf_p, eval_v8_program(vec, p_conf, trial_prog, skill_to_slot, cur_ckpt, column="dev_eval", device=device))
            finally:
                vec.close()
        b_exp, b_conf = read(b_exp_p), read(b_conf_p)
        t_exp, t_conf = read(t_exp_p), read(t_conf_p)
        if compare(t_conf["outcomes"], b_conf["outcomes"])["net"] >= 0:
            cur_prog, cur_exp, cur_conf = trial_prog, t_exp, t_conf
        else:
            cur_exp, cur_conf = b_exp, b_conf
        auto_lib_exp[f"auto_r{r}_base"] = b_exp
        auto_lib_exp[f"auto_r{r}_trial"] = t_exp
        round_logs.append(
            dict(
                round=r, skill_id=sid, explore_steps=ex_rec["total_native_steps"], explore_actor_updates=ex_rec["actor_updates"],
                frozen_drift=ex_rec["max_frozen_skill_drift"], handover_steps=ho_rec["total_native_steps"],
                base_conf_wins=b_conf["wins"], trial_conf_wins=t_conf["wins"],
            )
        )
        print(f"[V8 AUTO R{r}] cum_s2={stage2_steps:,} | base_conf={b_conf['wins']}/150 trial_conf={t_conf['wins']}/150", flush=True)

    # Fresh provenance-stamped single-skill probes on FINAL `cur_ckpt` (`1.0M` autonomous policy!)
    final_dir = run_dir / "track_auto/final_fresh"
    final_dir.mkdir(parents=True, exist_ok=True)
    base_prog_clean = sanitize_program_v8(s1["kbase_default_program"])
    fb_exp_p, fb_conf_p = final_dir / "base_exp.json", final_dir / "base_conf.json"
    probe_paths = {sid: final_dir / f"probe_{sid}_exp.json" for sid in discovered_tasks}
    if not (fb_exp_p.exists() and fb_conf_p.exists() and all(p.exists() for p in probe_paths.values())):
        vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, "auto_final_fresh"), 20290000, port_slot_offset=port_offset)
        try:
            if not fb_exp_p.exists():
                save_json(fb_exp_p, eval_v8_program(vec, p_exp, base_prog_clean, skill_to_slot, cur_ckpt, column="dev_eval", device=device))
            if not fb_conf_p.exists():
                save_json(fb_conf_p, eval_v8_program(vec, p_conf, base_prog_clean, skill_to_slot, cur_ckpt, column="dev_eval", device=device))
            for sid, pp in probe_paths.items():
                if not pp.exists():
                    tp = insert_trial_rule_into_program_v8(base_prog_clean, sid, discovered_tasks[sid])
                    save_json(pp, eval_v8_program(vec, p_exp, tp, skill_to_slot, cur_ckpt, column="dev_eval", device=device))
        finally:
            vec.close()

    fb_exp, fb_conf = read(fb_exp_p), read(fb_conf_p)
    final_sha = sha(cur_ckpt)
    auto_fresh_cards: Dict[str, Dict[str, Any]] = {}
    probe_entries: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    auto_lib_final = {"auto_final_base": fb_exp}
    for sid, pp in probe_paths.items():
        ev_s = read(pp)
        auto_lib_final[f"probe_{sid}"] = ev_s
        probe_entries[sid] = (ev_s, task_to_trial_rule_v8(sid, discovered_tasks[sid]))
        auto_fresh_cards[sid] = build_skill_capability_card_v8(
            fb_exp, ev_s, sid, archetypes[sid], policy_sha=final_sha, reference_name="auto_final_base", probe_description=f"insert_{sid}"
        )

    # GROUP ②: Exploration-Only (non-LLM statistical tactical selector gated on dev_confirm_150)
    stat_prog = statistical_tactical_selector_v8(base_prog_clean, fb_exp, probe_entries, min_cell_net=2)
    stat_conf_p = final_dir / "expl_only_stat_conf.json"
    if not stat_conf_p.exists():
        vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, "expl_stat_conf"), 20292000, port_slot_offset=port_offset)
        try:
            save_json(stat_conf_p, eval_v8_program(vec, p_conf, stat_prog, skill_to_slot, cur_ckpt, column="dev_eval", device=device))
        finally:
            vec.close()
    stat_conf_ev = read(stat_conf_p)
    if compare(stat_conf_ev["outcomes"], fb_conf["outcomes"])["net"] >= 0:
        expl_prog, expl_conf_wins = stat_prog, int(stat_conf_ev["wins"])
    else:
        expl_prog, expl_conf_wins = base_prog_clean, int(fb_conf["wins"])

    # GROUP ③: Decoupled (EXACT SAME `1.0M` autonomous policy + `3` iterative `4-Neon-High` tactical planning calls!)
    dec_prog, dec_exp, dec_conf = base_prog_clean, fb_exp, fb_conf
    dec_lib = dict(auto_lib_final)
    for it in range(1, N_ROUNDS + 1):
        dec_prog, dec_exp, dec_conf, _ = llm_replan_program_v8(
            f"decoupled_r{it}", dec_prog, dec_exp, dec_conf, skill_meta, skill_to_slot, cur_ckpt,
            dec_lib, auto_fresh_cards, p_exp, p_conf, workers, port_offset, run_dir, 20300000 + it * 1000, device
        )
        dec_lib[f"dec_r{it}"] = dec_exp

    total_rl = int(s1["kbase_steps"]) + stage2_steps
    out = dict(
        total_rl_steps=total_rl,
        stage2_steps=stage2_steps,
        final_ckpt=str(cur_ckpt),
        final_sha=final_sha,
        skill_to_slot=skill_to_slot,
        skill_meta=skill_meta,
        round_logs=round_logs,
        exploration_only_program=expl_prog,
        exploration_only_conf_wins=expl_conf_wins,
        decoupled_program=dec_prog,
        decoupled_conf_wins=int(dec_conf["wins"]),
        auto_fresh_cards=auto_fresh_cards,
    )
    save_json(run_dir / "track_auto/state.json", out)
    print(f"[V8 TRACK AUTO DONE] total_rl={total_rl:,} | Expl-Only={expl_conf_wins}/150 | Decoupled={dec_conf['wins']}/150", flush=True)
    return out


def run_track_coev(device: torch.device, workers: int, port_offset: int, run_dir: Path) -> Dict[str, Any]:
    """Track on cuda:0: Group ④ BiCoSkill V8 Full Bidirectional Pure-Skill Co-Evolution (1.0M exact steps!)."""
    s1 = read(run_dir / "stage1_kbase/state.json")
    p_exp = validate_panel(read(run_dir / "panels/dev_explore_150.json"))
    p_conf = validate_panel(read(run_dir / "panels/dev_confirm_150.json"))

    skill_to_slot = dict(s1["skill_to_slot"])
    skill_meta = dict(s1["kbase_meta"])
    archetypes = dict(BASE_ARCHETYPES)
    cur_ckpt = Path(s1["kbase_ckpt"])
    cur_prog = sanitize_program_v8(s1["kbase_default_program"])
    cur_exp = read(Path(s1["eval_paths"]["kbase_exp"]))
    cur_conf = read(Path(s1["eval_paths"]["kbase_conf"]))
    coev_lib_exp = {"kbase_focus_only": read(Path(s1["eval_paths"]["kbase_focus_exp"])), "kbase_default": cur_exp}
    coev_cards: Dict[str, Dict[str, Any]] = {}
    discovered_tasks: Dict[str, Dict[str, Any]] = {}
    stage2_steps = 0
    round_logs = []

    for r in range(1, N_ROUNDS + 1):
        # 1. `gemini-4-neon-high` Downward Demand: diagnose active `TacticalProgramV8` -> propose `SkillTaskSpecV8`!
        task = llm_propose_skill_task_v8(f"coev_r{r}", cur_prog, cur_exp, coev_lib_exp, coev_cards, skill_meta, run_dir)
        sid = f"sk_r{r}_{task['skill_name']}"[:40]
        slot = len(skill_to_slot)
        skill_to_slot[sid] = slot
        archetypes[sid] = str(task["behavior_archetype"])
        skill_meta[sid] = dict(slot=slot, archetype=task["behavior_archetype"], source=f"coev_r{r}", task=task)
        discovered_tasks[sid] = task

        trial_prog = insert_trial_rule_into_program_v8(cur_prog, sid, task, plan_name=f"coev_trial_r{r}")

        # 2. Step A: 116.7K Zero-Forgetting New Skill Exploration (frozen shared perception + old adapters!)
        ex_dir = run_dir / f"track_coev/r{r}_explore"
        ex_p = ex_dir / "receipt.json"
        if ex_p.exists():
            ex_rec = read(ex_p)
        else:
            vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, f"coev_ex_r{r}"), 20400000 + r * 10000, port_slot_offset=port_offset)
            try:
                ex_rec = train_multi_skill_ppo_v8(
                    vec, cur_ckpt, trial_prog, skill_to_slot, [sid], archetypes, ex_dir, f"coev_r{r}_ex",
                    freeze_shared=True, warm_copy_from=(task["parent_skill_id"], sid),
                    weights_by_skill={sid: task["reward_weights"]}, target_cells=task["target_cells"], focused_frac=0.60,
                    total_env_steps=ROUND_EXPLORE_STEPS[r - 1], rollout_len=96, chunk_len=16, ppo_epochs=5, num_mini_batch=4, warmup_critic_updates=2,
                    actor_lr=2.5e-4, actor_lr_end=5.0e-5, critic_lr=6.0e-4, critic_lr_end=1.5e-4, entropy_coef_start=0.0040, entropy_coef_end=0.0010,
                    kl_coef_start=0.0, kl_coef_end=0.0, shaping_scale=0.12,
                    seed=20400031 + r * 10000, device=device,
                )
                ex_rec["ledger"] = vec.counts()
                save_json(ex_p, ex_rec)
            finally:
                vec.close()
        stage2_steps += int(ex_rec["total_native_steps"])
        cur_ckpt = Path(ex_rec["ckpt"])

        # 3. Step B: 66.7K Joint Multi-Skill Composition & Handover Adaptation LIVE under `trial_prog`!
        ho_dir = run_dir / f"track_coev/r{r}_handover"
        ho_p = ho_dir / "receipt.json"
        if ho_p.exists():
            ho_rec = read(ho_p)
        else:
            vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, f"coev_ho_r{r}"), 20450000 + r * 10000, port_slot_offset=port_offset)
            try:
                ho_rec = train_multi_skill_ppo_v8(
                    vec, cur_ckpt, trial_prog, skill_to_slot, list(skill_to_slot.keys()), archetypes, ho_dir, f"coev_r{r}_ho",
                    freeze_shared=False, weights_by_skill={sid: task["reward_weights"]}, target_cells=task["target_cells"], focused_frac=0.35,
                    total_env_steps=ROUND_HANDOVER_STEPS[r - 1], rollout_len=96, chunk_len=16, ppo_epochs=5, num_mini_batch=4, warmup_critic_updates=1,
                    actor_lr=1.6e-4, actor_lr_end=4.0e-5, critic_lr=4.5e-4, critic_lr_end=1.0e-4, entropy_coef_start=0.0030, entropy_coef_end=0.0006,
                    kl_coef_start=0.0, kl_coef_end=0.0, shaping_scale=0.04,
                    seed=20450031 + r * 10000, device=device,
                )
                ho_rec["ledger"] = vec.counts()
                save_json(ho_p, ho_rec)
            finally:
                vec.close()
        stage2_steps += int(ho_rec["total_native_steps"])
        cur_ckpt = Path(ho_rec["ckpt"])

        # 4. Fresh Provenance-Stamped Re-Evaluation of current program + ALL discovered skills on UPDATED `cur_ckpt`!
        fr_dir = run_dir / f"track_coev/r{r}_fresh"
        fr_dir.mkdir(parents=True, exist_ok=True)
        cb_exp_p, cb_conf_p = fr_dir / "cur_prog_exp.json", fr_dir / "cur_prog_conf.json"
        tr_exp_p, tr_conf_p = fr_dir / "trial_prog_exp.json", fr_dir / "trial_prog_conf.json"
        single_p = {dsid: fr_dir / f"probe_{dsid}_exp.json" for dsid in discovered_tasks}
        need_any = any(not p.exists() for p in (cb_exp_p, cb_conf_p, tr_exp_p, tr_conf_p, *single_p.values()))
        if need_any:
            vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, f"coev_fr_r{r}"), 20460000 + r * 100, port_slot_offset=port_offset)
            try:
                if not cb_exp_p.exists():
                    save_json(cb_exp_p, eval_v8_program(vec, p_exp, cur_prog, skill_to_slot, cur_ckpt, column="dev_eval", device=device))
                if not cb_conf_p.exists():
                    save_json(cb_conf_p, eval_v8_program(vec, p_conf, cur_prog, skill_to_slot, cur_ckpt, column="dev_eval", device=device))
                if not tr_exp_p.exists():
                    save_json(tr_exp_p, eval_v8_program(vec, p_exp, trial_prog, skill_to_slot, cur_ckpt, column="dev_eval", device=device))
                if not tr_conf_p.exists():
                    save_json(tr_conf_p, eval_v8_program(vec, p_conf, trial_prog, skill_to_slot, cur_ckpt, column="dev_eval", device=device))
                for dsid, pp in single_p.items():
                    if not pp.exists():
                        tp_d = insert_trial_rule_into_program_v8(cur_prog, dsid, discovered_tasks[dsid])
                        save_json(pp, eval_v8_program(vec, p_exp, tp_d, skill_to_slot, cur_ckpt, column="dev_eval", device=device))
            finally:
                vec.close()

        cb_exp, cb_conf = read(cb_exp_p), read(cb_conf_p)
        tr_exp, tr_conf = read(tr_exp_p), read(tr_conf_p)
        cur_sha = sha(cur_ckpt)

        # Always keep the best confirmed program on the UPDATED policy as baseline entering replanning!
        if compare(tr_conf["outcomes"], cb_conf["outcomes"])["net"] > 0:
            cur_prog, cur_exp, cur_conf = trial_prog, tr_exp, tr_conf
            ref_name = f"r{r}_trial_prog"
        else:
            cur_exp, cur_conf = cb_exp, cb_conf
            ref_name = f"r{r}_cur_prog"

        coev_lib_exp = {f"r{r}_cur_prog": cb_exp, f"r{r}_trial_prog": tr_exp}
        coev_cards = {}
        for dsid, pp in single_p.items():
            ev_d = read(pp)
            coev_lib_exp[f"r{r}_probe_{dsid}"] = ev_d
            coev_cards[dsid] = build_skill_capability_card_v8(
                cb_exp, ev_d, dsid, archetypes[dsid], policy_sha=cur_sha, reference_name=f"r{r}_cur_prog", probe_description=f"insert_{dsid}"
            )

        # 5. Mandatory Post-Adaptation `gemini-4-neon-high` Multi-Group Tactical Program Replanning!
        cur_prog, cur_exp, cur_conf, rep_rec = llm_replan_program_v8(
            f"coev_r{r}", cur_prog, cur_exp, cur_conf, skill_meta, skill_to_slot, cur_ckpt,
            coev_lib_exp, coev_cards, p_exp, p_conf, workers, port_offset, run_dir, 20470000 + r * 1000, device
        )
        coev_lib_exp[f"coev_replan_r{r}"] = cur_exp
        round_logs.append(
            dict(
                round=r, skill_id=sid, archetype=task["behavior_archetype"], target_cells=task["target_cells"],
                explore_steps=ex_rec["total_native_steps"], explore_actor_updates=ex_rec["actor_updates"],
                frozen_drift=ex_rec["max_frozen_skill_drift"], handover_steps=ho_rec["total_native_steps"],
                cur_prog_conf=cb_conf["wins"], trial_prog_conf=tr_conf["wins"],
                replan_adopted=rep_rec["adopted_new"], active_conf_wins=cur_conf["wins"],
                active_plan_name=cur_prog["plan_name"], active_n_rules=len(cur_prog["tactical_rules"]),
            )
        )
        print(
            f"[V8 BICOSKILL R{r}] cum_s2={stage2_steps:,} | cur={cb_conf['wins']}/150 trial={tr_conf['wins']}/150 "
            f"-> active={cur_conf['wins']}/150 ({cur_prog['plan_name']})",
            flush=True,
        )

    total_rl = int(s1["kbase_steps"]) + stage2_steps
    out = dict(
        total_rl_steps=total_rl,
        stage2_steps=stage2_steps,
        final_ckpt=str(cur_ckpt),
        final_sha=sha(cur_ckpt),
        skill_to_slot=skill_to_slot,
        skill_meta=skill_meta,
        coev_program=cur_prog,
        coev_conf_wins=int(cur_conf["wins"]),
        coev_fresh_cards_r3=coev_cards,
        round_logs=round_logs,
    )
    save_json(run_dir / "track_coev/state.json", out)
    print(f"[V8 TRACK COEV DONE] total_rl={total_rl:,} | Full={cur_conf['wins']}/150 ({cur_prog['plan_name']})", flush=True)
    return out


def build_test_lock_v8(run_dir: Path) -> Dict[str, Any]:
    lock_p = run_dir / "test_lock.json"
    if lock_p.exists():
        print(f"[V8 LOCK] Using existing lock: {lock_p}", flush=True)
        return read(lock_p)

    s1 = read(run_dir / "stage1_kbase/state.json")
    t_po = read(run_dir / "track_planonly/state.json")
    t_au = read(run_dir / "track_auto/state.json")
    t_co = read(run_dir / "track_coev/state.json")
    t_ge = read(run_dir / "track_gen/state.json")

    plans = dict(
        prim_single_focus=dict(kind="v8", policy_ckpt=None, skill_to_slot={}, program=pure_focus_primitive_program_v8()),
        planning_only_prim=dict(kind="v8", policy_ckpt=None, skill_to_slot={}, program=t_po["planning_only_prim_program"]),
        kbase_default=dict(kind="v8", policy_ckpt=s1["kbase_ckpt"], skill_to_slot=s1["skill_to_slot"], program=s1["kbase_default_program"]),
        planning_only_kbase=dict(kind="v8", policy_ckpt=s1["kbase_ckpt"], skill_to_slot=s1["skill_to_slot"], program=t_po["planning_only_kbase_program"]),
        exploration_only=dict(kind="v8", policy_ckpt=t_au["final_ckpt"], skill_to_slot=t_au["skill_to_slot"], program=t_au["exploration_only_program"]),
        decoupled_default_prog=dict(kind="v8", policy_ckpt=t_au["final_ckpt"], skill_to_slot=t_au["skill_to_slot"], program=s1["kbase_default_program"]),
        decoupled=dict(kind="v8", policy_ckpt=t_au["final_ckpt"], skill_to_slot=t_au["skill_to_slot"], program=t_au["decoupled_program"]),
        bicoskill_v8_default_prog=dict(kind="v8", policy_ckpt=t_co["final_ckpt"], skill_to_slot=t_co["skill_to_slot"], program=s1["kbase_default_program"]),
        bicoskill_v8_full=dict(kind="v8", policy_ckpt=t_co["final_ckpt"], skill_to_slot=t_co["skill_to_slot"], program=t_co["coev_program"]),
        gen_eq_1m=dict(kind="v41_gen", policy_ckpt=t_ge["ckpt"]),
    )
    seen: Dict[str, str] = {}
    src_map: Dict[str, str] = {}
    for k in sorted(plans.keys()):
        sg = digest(plans[k])
        src_map[k] = seen.setdefault(sg, k)

    lock_obj = dict(
        model=MODEL,
        monolithic_combat_backbone=False,
        rl_budgets=dict(
            planning_only_prim=0,
            kbase_450k=int(s1["kbase_steps"]),
            exploration_and_decoupled=int(t_au["total_rl_steps"]),
            bicoskill_v8=int(t_co["total_rl_steps"]),
            gen_eq_1m=int(t_ge["total_steps"]),
        ),
        plans=plans,
        src_map=src_map,
        unique_labels=sorted(set(src_map.values())),
        panels=read(run_dir / "protocol.json")["panels"],
    )
    save_json(lock_p, lock_obj)
    print(f"[V8 LOCK] Frozen {len(plans)} plans ({len(lock_obj['unique_labels'])} unique) -> {lock_p}", flush=True)
    return lock_obj


def run_eval_panel_v8(panel_key: str, device: torch.device, workers: int, port_offset: int, run_dir: Path) -> None:
    lock_p = run_dir / "test_lock.json"
    lock = read(lock_p)
    lock_sha = sha(lock_p)
    panel = validate_panel(read(run_dir / "panels" / f"{panel_key}.json"))
    pout = run_dir / "blind" / panel_key
    pout.mkdir(parents=True, exist_ok=True)
    todo = [lbl for lbl in lock["unique_labels"] if not (pout / f"{lbl}.json").exists()]
    if not todo:
        print(f"[V8 EVAL {panel_key}] Already complete.", flush=True)
        return

    is_6v6 = panel_key == "blind_6v6_150"
    seed_map = {"final_confirm_150": 20610000, "blind_300": 20620000, "ood_roster_150": 20630000, "ood_surrounded_150": 20640000, "blind_6v6_150": 20650000}
    base_seed = seed_map.get(panel_key, 20690000)

    if is_6v6:
        vec = SubprocSMACVecEnv(n_envs=workers, race="protoss", regime="in_dist", n_units=6, base_seed=base_seed)
    else:
        vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(run_dir, f"eval_{panel_key}"), base_seed, port_slot_offset=port_offset)

    try:
        for lbl in todo:
            spec = lock["plans"][lbl]
            if spec["kind"] == "v41_gen":
                from paper_coev.coev_v71.coordinator_v71 import ContextSkillCoordinatorV71

                bb = load_v41_model(Path(spec["policy_ckpt"]), device)[0].eval()
                coord = ContextSkillCoordinatorV71(bb, {}, [], vec.n_envs, device, race="protoss", history_mode="inherit")
                d = vec.evaluate_panel(panel, coord, column="test_eval") if not is_6v6 else vec.evaluate_panel(panel, coord, deterministic=True, strict_restart=True)
                assert_paired(d, d)
            else:
                ckpt = Path(spec["policy_ckpt"]) if spec["policy_ckpt"] else None
                d = eval_v8_program(vec, panel, spec["program"], spec["skill_to_slot"], ckpt, column="test_eval", device=device, is_ledger=not is_6v6)
            d["lock_sha256"] = lock_sha
            save_json(pout / f"{lbl}.json", d)
            print(f"[V8 {panel_key}] {lbl:26s}: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
    finally:
        vec.close()


def render_report_v8(run_dir: Path) -> Dict[str, Any]:
    lock = read(run_dir / "test_lock.json")
    src_map = lock["src_map"]
    blind_dir = run_dir / "blind"
    t_co = read(run_dir / "track_coev/state.json")
    t_au = read(run_dir / "track_auto/state.json")

    panels = ("final_confirm_150", "blind_300", "ood_roster_150", "ood_surrounded_150", "blind_6v6_150")
    data = {pk: {k: read(blind_dir / pk / f"{v}.json") for k, v in src_map.items()} for pk in panels}
    for pk in panels:
        for k in data[pk]:
            assert_paired(data[pk]["prim_single_focus"], data[pk][k])

    d300 = data["blind_300"]
    df150 = data["final_confirm_150"]

    core_pairs = [
        ("bicoskill_v8_full", "decoupled"),
        ("decoupled", "planning_only_kbase"),
        ("decoupled", "exploration_only"),
        ("bicoskill_v8_full", "planning_only_kbase"),
        ("bicoskill_v8_full", "exploration_only"),
        ("bicoskill_v8_full", "bicoskill_v8_default_prog"),
        ("bicoskill_v8_full", "planning_only_prim"),
        ("planning_only_prim", "prim_single_focus"),
        ("bicoskill_v8_full", "gen_eq_1m"),
    ]
    tests_300 = {f"{a}_vs_{b}": compare(d300[a]["outcomes"], d300[b]["outcomes"]) for a, b in core_pairs}
    holm5 = holm(
        {
            k: tests_300[k]["p"]
            for k in (
                "bicoskill_v8_full_vs_decoupled",
                "decoupled_vs_planning_only_kbase",
                "decoupled_vs_exploration_only",
                "bicoskill_v8_full_vs_planning_only_kbase",
                "bicoskill_v8_full_vs_exploration_only",
            )
        }
    )

    def _tel_stats(ev: Dict[str, Any]) -> Tuple[float, float, int]:
        eps = ev["episodes"]
        par = sum(e.get("planner_telemetry", {}).get("parallel_group_rate", 0.0) for e in eps) / len(eps)
        inv = sum(sum(e.get("planner_telemetry", {}).get("skill_invocation_counts", {}).values()) for e in eps) / len(eps)
        bb = sum(e.get("planner_telemetry", {}).get("backbone_agent_steps", 0) for e in eps)
        return par, inv, bb

    b = lock["rl_budgets"]
    L = ["# BiCoSkill V8（1.0M 步纯技能组合上下层协同演化，零通用主干）封存五面板盲测报告\n"]
    L.append(f"- **运行目录**：`{run_dir}`；**顶层模型**：`{MODEL}`；**底层架构**：统一技能条件策略 $\\pi_\\theta(o_i, h_i, z_i, r_i, g_i)$，**通用战斗主干步数 = 0**")
    L.append(
        f"- **严格 RL 原生步账本**：`Planning-Only (Primitives)=0`，`K_base={b['kbase_450k']:,}`（200K 单体 + 250K 协同），"
        f"`Exploration-Only / Decoupled={b['exploration_and_decoupled']:,}`，`BiCoSkill_V8={b['bicoskill_v8']:,}`，`GEN-EQ_1M={b['gen_eq_1m']:,}`\n"
    )

    L.append("## 1. 封存五面板主表（全部通过严格配对 `assert_paired`）")
    L.append("| 方法 | 并行分组占比 | 局均技能切换 | `final_confirm_150` | `blind_300` (5v5) | `ood_roster_150` | `ood_surrounded_150` | `blind_6v6_150` |")
    L.append("|---|---:|---:|---|---|---|---|---|")
    order = (
        "prim_single_focus",
        "planning_only_prim",
        "kbase_default",
        "planning_only_kbase",
        "exploration_only",
        "decoupled_default_prog",
        "decoupled",
        "bicoskill_v8_default_prog",
        "bicoskill_v8_full",
        "gen_eq_1m",
    )
    for k in order:
        e3, ef = d300[k], df150[k]
        lo, hi = wilson_ci(e3["wins"], e3["n"])
        par, inv, _bb = _tel_stats(e3) if lock["plans"][k]["kind"] == "v8" else (0.0, 0.0, 0)
        dr, ds, d6 = data["ood_roster_150"][k], data["ood_surrounded_150"][k], data["blind_6v6_150"][k]
        L.append(
            f"| `{k}` | {par*100:.1f}% | {inv:.1f} | {ef['wins']}/{ef['n']} ({ef['win_rate']*100:.1f}%) | "
            f"**{e3['wins']}/{e3['n']} ({e3['win_rate']*100:.1f}%)** [{lo*100:.1f}–{hi*100:.1f}%] | "
            f"{dr['wins']}/{dr['n']} ({dr['win_rate']*100:.1f}%) | {ds['wins']}/{ds['n']} ({ds['win_rate']*100:.1f}%) | "
            f"{d6['wins']}/{d6['n']} ({d6['win_rate']*100:.1f}%) |"
        )

    L.append("\n## 2. 核心消融配对检验（`blind_300`，双侧精确 McNemar + 50K Bootstrap CI）")
    L.append("| 对比 | 净胜（救回/丢掉） | 差值 (pp) | 95% CI (pp) | 双侧 $p$ | Holm-5 $p$ |")
    L.append("|---|---:|---:|---|---:|---:|")
    for k, t in tests_300.items():
        hp = f"{holm5[k]:.5g}" if k in holm5 else "—"
        L.append(f"| `{k}` | `{t['net']:+d}` (`+{t['saved']}/−{t['lost']}`) | **{t['pp']:+.2f}** | [{t['paired_ci95_pp'][0]:+.2f}, {t['paired_ci95_pp'][1]:+.2f}] | {t['p']:.5g} | {hp} |")

    L.append("\n## 3. BiCoSkill V8（④）三轮纯技能协同演化账本")
    L.append("| 轮次 | LLM 提出新技能（行为原语） | 探索步 / 策略更新 | 旧技能漂移 | 联合交接适应步 | 重排后 `dev_confirm_150` |")
    L.append("|---:|---|---:|---:|---:|---|")
    for r in t_co["round_logs"]:
        L.append(
            f"| R{r['round']} | `{r['skill_id']}` ({r['archetype']}, `{r['target_cells']}`) | "
            f"{r['explore_steps']:,} / {r['explore_actor_updates']} | `{r['frozen_drift']:.1e}` | "
            f"{r['handover_steps']:,} | **{r['active_conf_wins']}/150** (`{r['active_plan_name']}`, {r['active_n_rules']} 规则) |"
        )

    L.append("\n## 4. Exploration-Only / Decoupled（②/③）三轮自主技能账本")
    L.append("| 轮次 | 自主探索技能 | 探索步 / 策略更新 | 旧技能漂移 | 联合交接适应步 | 试运行 `dev_confirm_150` |")
    L.append("|---:|---|---:|---:|---:|---:|")
    for r in t_au["round_logs"]:
        L.append(
            f"| R{r['round']} | `{r['skill_id']}` | {r['explore_steps']:,} / {r['explore_actor_updates']} | "
            f"`{r['frozen_drift']:.1e}` | {r['handover_steps']:,} | {r['trial_conf_wins']}/150 |"
        )

    (run_dir / "V8_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    summary = dict(
        rl_budgets=b,
        tests_blind_300=tests_300,
        holm5=holm5,
        blind_300={k: dict(wins=d300[k]["wins"], n=d300[k]["n"]) for k in d300},
        final_confirm_150={k: dict(wins=df150[k]["wins"], n=df150[k]["n"]) for k in df150},
        source=src_map,
    )
    save_json(run_dir / "v8_results.json", summary)
    print(f"[V8 REPORT] Written to {run_dir / 'V8_REPORT.md'}", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "stage",
        choices=["preflight", "stage1_kbase", "track_planonly", "track_gen", "track_auto", "track_coev", "lock", "eval_panel", "report"],
    )
    ap.add_argument("--workers", type=int, default=12)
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
    elif args.stage == "stage1_kbase":
        run_stage1_kbase(dev, args.workers, args.port_offset, rdir)
    elif args.stage == "track_planonly":
        run_track_planonly(dev, args.workers, args.port_offset, rdir)
    elif args.stage == "track_gen":
        run_track_gen(dev, args.workers, args.port_offset, rdir)
    elif args.stage == "track_auto":
        run_track_auto(dev, args.workers, args.port_offset, rdir)
    elif args.stage == "track_coev":
        run_track_coev(dev, args.workers, args.port_offset, rdir)
    elif args.stage == "lock":
        build_test_lock_v8(rdir)
    elif args.stage == "eval_panel":
        run_eval_panel_v8(args.panel, dev, args.workers, args.port_offset, rdir)
    elif args.stage == "report":
        render_report_v8(rdir)
