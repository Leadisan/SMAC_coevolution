"""BiCoSkill V15 Full Multi-GPU Experiment Runner (`600,000` Exact Native RL Steps).

Proves BOTH high absolute SMACv2 win rate AND the 4 bidirectional co-evolution emergence mechanisms:
  - M1: Reachability / 4-Stage Funnel Unlocking (`K0 -> K1 -> K2 -> K3` across `F1 -> F2 -> F3 -> F4`)
  - M2: Non-Myopic Dual-Archive Skill Incubation (`K_active` U `K_incubate` vs `BiCoSkill-Myopic`)
  - M3: Dynamic Supermodular Partner-Dependent Skill Value (`2x2` same-weights factorial & hard co-activation)
  - M4: Structured Progress Signal from Failed Episodes + Grounded vs Shuffled Card Intervention

Six Fair Comparison Arms (identical `180K` reactive `K0` / `20K` reactive BC prior, `600,000` exact native RL steps):
  ① `planning_only`    : Frozen `180K` reactive `K0` + `0` extra RL + 3 rounds `gemini-4-neon-high` orchestration
  ② `exploration_only` : `600K` RL autonomous skill exploration + non-LLM statistical selector (`0` LLM calls)
  ③ `decoupled`        : `600K` RL open-loop 3-skill curriculum proposed once at `K0` + final 3-round LLM orchestration
  ④ `bicoskill_myopic` : `600K` RL closed-loop `gemini-4-neon-high` w/o incubation & w/o failed-episode funnel (greedy WR gate)
  ⑤ `bicoskill_v15`    : `600K` RL full closed-loop `gemini-4-neon-high` w/ failed-episode funnel + dual-archive incubation
  ⑥ `gen_eq_600k`      : `600K` RL monolithic `EntityTransformerV41ActorCritic` PPO from identical `20K` reactive BC
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from jsonschema import Draft202012Validator

from paper_coev.coev_v15.features_v15 import K0_NEURAL_SKILLS_V15
from paper_coev.coev_v15.funnel_and_archive_v15 import (
    DualSkillArchiveV15,
    analyze_stage_funnel_and_frontiers_v15,
    autonomous_curriculum_task_v15,
    build_counterfactual_skill_card_v15,
    build_practice_program_v15,
    compute_2x2_supermodular_synergy_v15,
    insert_rule_into_program_v15,
    myopic_winrate_only_card_v15,
    skill_task_v15_schema,
    statistical_selector_v15,
    task_to_trial_rule_v15,
    validate_skill_task_and_coactivation_v15,
)
from paper_coev.coev_v15.policy_v15 import load_v15_policy
from paper_coev.coev_v15.scheduler_v15 import (
    TeamSkillSchedulerV15,
    default_k0_primitive_program_v15,
    default_k0_program_v15,
    sanitize_program_v15,
    tactical_program_v15_schema,
)
from paper_coev.coev_v15.trainer_v15 import (
    build_k0_reactive_base_v15,
    train_skill_dual_phase_v15,
)
from paper_coev.coev_v41.networks_v41 import load_v41_model, train_v41_ppo
from paper_coev.coev_v5 import llm_driver
from paper_coev.coev_v5.protocol_v5 import Exclusions, FROZEN, sha
from paper_coev.coev_v52.run_v52_coev_main import V52AlignedCombatEnv
from paper_coev.coev_v52b.stats import compare, holm
from paper_coev.coev_v53.study_v53 import build_fresh_panel, candidates_generic, plan_none, wilson_ci
from paper_coev.coev_v71.coordinator_v71 import ContextSkillCoordinatorV71
from paper_coev.coev_v71.run_v71_1m import DisjointPortLedgerEnv, _next_ledger_dir
from paper_coev.config import ROOT
from paper_coev.protocol import assert_paired, digest, save_json, validate_panel
from paper_coev.vec_env import SubprocSMACVecEnv

RUNS = ROOT / "paper_coev/runs"
STUDY_ROOT = RUNS / "bicoskill_v15"
INIT_D0_JSON = RUNS / "bicoskill_v52_main_s1400/init_P0_D0.json"
MODEL = "gemini-4-neon-high"

K0_DEMO_STEPS = 20_000
K0_PPO_STEPS = 160_000
K0_TOTAL_STEPS = K0_DEMO_STEPS + K0_PPO_STEPS  # 180,000 exact!
N_ROUNDS = 3
PHASE_A_STEPS = 56_000
PHASE_B_STEPS = 84_000
ROUND_STEPS = PHASE_A_STEPS + PHASE_B_STEPS    # 140,000 exact!
GEN_PPO_STEPS = 580_000                        # 20,000 + 580,000 = 600,000 exact!
TOTAL_RL_STEPS = K0_TOTAL_STEPS + N_ROUNDS * ROUND_STEPS  # 600,000 exact!

BLIND_PANELS: Tuple[str, ...] = (
    "blind_in_dist_300",
    "blind_hard_dispersed_150",
    "blind_ood_roster_150",
    "blind_ood_surrounded_150",
    "blind_zeroshot_6v6_150",
)


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def read(p: Path) -> Any:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def seed_dir(seed: int, root: Path = STUDY_ROOT) -> Path:
    return root / f"seed_{int(seed)}"


def load_panel_v15(name: str, root: Path = STUDY_ROOT) -> Dict[str, Any]:
    proto = read(root / "protocol.json")
    p = validate_panel(read(root / "panels" / f"{name}.json"))
    require(p["sha256"] == proto["panels"][name], f"Panel hash drifted: {name}")
    return p


def build_hard_dispersed_panel(exclusions: Exclusions, name: str, seed: int, n: int = 150) -> Dict[str, Any]:
    """Build 100%-disjoint dispersed (`geometry == 'reflect'`, pairwise spread >= 11) 5v5 benchmark panel!"""
    cases: List[Dict[str, Any]] = []
    for c in candidates_generic(name, seed, 120 * n, regime="in_dist", n_units=5):
        if c["geometry"] != "reflect" or exclusions.contains(c):
            continue
        exclusions.add(c)
        cases.append(dict(c, ep_idx=len(cases)))
        if len(cases) == n:
            break
    require(len(cases) == n, f"Cannot fill dispersed panel {name}: got {len(cases)}/{n}")
    return validate_panel(
        dict(
            schema="paired-smacv2-panels-v1",
            study="bicoskill_v15",
            suite=name,
            race="protoss",
            regime="in_dist",
            n_units=5,
            seed=seed,
            n_episodes=n,
            cases=cases,
            sha256=digest(cases),
        )
    )


def preflight_v15(root: Path = STUDY_ROOT) -> Dict[str, Any]:
    for f, h in FROZEN.items():
        require(sha(f) == h, f"Frozen file drifted: {f}")
    proto_p = root / "protocol.json"
    if proto_p.exists():
        proto = read(proto_p)
        print("[V15 PREFLIGHT] Existing protocol verified:", proto["panels"], flush=True)
        return proto

    ex = Exclusions.historical()
    panels = {
        "dev_explore_120": build_fresh_panel(ex, "v15_dev_explore_120", 151000000, 120, regime="in_dist", n_units=5),
        "dev_confirm_120": build_fresh_panel(ex, "v15_dev_confirm_120", 151100000, 120, regime="in_dist", n_units=5),
        "blind_in_dist_300": build_fresh_panel(ex, "v15_blind_in_dist_300", 151200000, 300, regime="in_dist", n_units=5),
        "blind_hard_dispersed_150": build_hard_dispersed_panel(ex, "v15_blind_hard_dispersed_150", 151300000, 150),
        "blind_ood_roster_150": build_fresh_panel(ex, "v15_blind_ood_roster_150", 151400000, 150, regime="ood_roster", n_units=5),
        "blind_ood_surrounded_150": build_fresh_panel(ex, "v15_blind_ood_surrounded_150", 151500000, 150, regime="ood_spawn_surrounded", n_units=5),
        "blind_zeroshot_6v6_150": build_fresh_panel(ex, "v15_blind_zeroshot_6v6_150", 151600000, 150, regime="in_dist", n_units=6),
    }
    for k, p in panels.items():
        p["study"] = "bicoskill_v15"
    proto = dict(
        study="BiCoSkill_V15_Bidirectional_Funnel_Incubation_CoEvolution",
        model=MODEL,
        budgets=dict(
            k0_demo_steps=K0_DEMO_STEPS,
            k0_ppo_steps=K0_PPO_STEPS,
            k0_total_steps=K0_TOTAL_STEPS,
            n_rounds=N_ROUNDS,
            phase_a_specialist_steps=PHASE_A_STEPS,
            phase_b_coadapt_steps=PHASE_B_STEPS,
            round_steps=ROUND_STEPS,
            total_rl_steps=TOTAL_RL_STEPS,
        ),
        history_excluded_files=len(ex.files),
        panels={k: p["sha256"] for k, p in panels.items()},
    )
    root.mkdir(parents=True, exist_ok=True)
    for k, p in panels.items():
        save_json(root / "panels" / f"{k}.json", p)
    save_json(proto_p, proto)
    print("[V15 PREFLIGHT OK]", {k: (p["n_episodes"], p["sha256"][:12]) for k, p in panels.items()}, flush=True)
    return proto


def eval_v15_program(
    vec: Any,
    panel: Dict[str, Any],
    program: Dict[str, Any],
    skill_to_slot: Dict[str, int],
    policy_ckpt: Optional[Path],
    *,
    column: str = "dev_eval",
    device: torch.device = torch.device("cpu"),
    is_ledger: bool = True,
    record_step_digest: bool = True,
) -> Dict[str, Any]:
    pol = load_v15_policy(policy_ckpt, device)[0].eval() if policy_ckpt is not None else None
    sched = TeamSkillSchedulerV15(
        program,
        skill_to_slot,
        pol,
        vec.n_envs,
        device,
        race="protoss",
        record_step_digest=record_step_digest,
    )
    d = (
        vec.evaluate_panel(panel, sched, column=column)
        if is_ledger
        else vec.evaluate_panel(panel, sched, deterministic=True, strict_restart=True)
    )
    assert_paired(d, d)
    require(d["panel_sha256"] == panel["sha256"] and len(d["episodes"]) == panel["n_episodes"], "Panel mismatch")
    for ep in d["episodes"]:
        tel = ep.get("planner_telemetry", {})
        require(int(tel.get("backbone_agent_steps", -1)) == 0, "Non-zero monolithic backbone steps!")
        require(int(tel.get("total_alive_agent_steps", 0)) > 0, "Zero skill steps recorded!")
    return d


def ask_llm_v15(name: str, prompt: str, schema: Dict[str, Any], sdir: Path) -> Dict[str, Any]:
    folder = sdir / "calls" / name
    acc = folder / "accepted.json"
    h = digest([prompt, schema, MODEL])
    if acc.exists():
        rec = read(acc)
        require(rec["input"] == h, f"Prompt changed on resume: {name}")
        Draft202012Validator(schema).validate(rec["answer"])
        return rec["answer"]

    folder.mkdir(parents=True, exist_ok=True)
    last_err = ""
    for retry in range(4):
        out = folder / f"attempt_{len(list(folder.glob('attempt_*'))):02d}"
        try:
            ans = llm_driver.request(prompt, schema, out, provider="agy", model=MODEL, timeout=420)
            Draft202012Validator(schema).validate(ans)
            save_json(acc, dict(input=h, model=MODEL, answer=ans, attempt=out.name, retries=retry))
            return ans
        except Exception as exc:
            last_err = str(exc)
            save_json(out / "transient_error.json", dict(error=last_err, retry=retry))
            print(f"[V15 LLM RETRY {name} #{retry+1}/4] {last_err}", flush=True)
            time.sleep(4)
    raise RuntimeError(f"LLM call `{name}` failed after 4 attempts: {last_err}")


def ask_llm_skill_task_v15(
    name: str,
    prompt: str,
    existing_skill_ids: Sequence[str],
    explore_eval: Optional[Dict[str, Any]],
    incubated_rules: Optional[Dict[str, Tuple[Dict[str, Any], int]]],
    sdir: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    schema = skill_task_v15_schema(existing_skill_ids)
    folder = sdir / "calls" / name
    acc = folder / "accepted.json"
    h = digest([prompt, schema, MODEL, "v15_coact_gate"])
    if acc.exists():
        rec = read(acc)
        require(rec["input"] == h, f"Task prompt changed on resume: {name}")
        co_stats = validate_skill_task_and_coactivation_v15(
            rec["answer"], existing_skill_ids, explore_eval=explore_eval, incubated_rules=incubated_rules
        )
        return rec["answer"], co_stats

    folder.mkdir(parents=True, exist_ok=True)
    cur_prompt = prompt
    last_err = ""
    for retry in range(5):
        out = folder / f"attempt_{len(list(folder.glob('attempt_*'))):02d}"
        try:
            ans = llm_driver.request(cur_prompt, schema, out, provider="agy", model=MODEL, timeout=420)
        except Exception as exc:
            last_err = str(exc)
            save_json(out / "transient_error.json", dict(error=last_err, retry=retry))
            print(f"[V15 TASK TRANSIENT RETRY {name} #{retry+1}/5] {last_err}", flush=True)
            time.sleep(4)
            continue
        try:
            co_stats = validate_skill_task_and_coactivation_v15(
                ans, existing_skill_ids, explore_eval=explore_eval, incubated_rules=incubated_rules
            )
            save_json(acc, dict(input=h, model=MODEL, answer=ans, coactivation=co_stats, attempt=out.name, retries=retry))
            return ans, co_stats
        except Exception as exc:
            last_err = str(exc)
            save_json(out / "semantic_or_coact_rejection.json", dict(error=last_err, answer=ans))
            print(f"[V15 TASK GATE RETRY {name} #{retry+1}/5] {last_err}", flush=True)
            cur_prompt = (
                prompt
                + f"\n\nPREVIOUS PROPOSAL FAILED EXECUTABLE / CO-ACTIVATION GATE: {last_err}\n"
                "Fix the trigger thresholds, target_cells, or partner_skill_id/partner_group so the skill fires >=14% "
                "on target cells and co-occurs >=25% with any chosen partner_skill_id!"
            )
    raise RuntimeError(f"LLM skill task `{name}` failed after 5 attempts: {last_err}")


def strip_digests_for_prompt(diag: Dict[str, Any]) -> Dict[str, Any]:
    return json.loads(json.dumps(diag))


def llm_propose_skill_v15(
    call_name: str,
    cur_prog: Dict[str, Any],
    cur_exp: Dict[str, Any],
    archive: DualSkillArchiveV15,
    cards: Dict[str, Any],
    sdir: Path,
    *,
    myopic_mode: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    full_diag = analyze_stage_funnel_and_frontiers_v15(cur_exp)
    save_json(sdir / f"decisions/diag_{call_name}.json", full_diag)
    existing = archive.available_for_planning()

    if myopic_mode:
        evidence_payload = dict(
            wins=full_diag["wins"],
            n=full_diag["n"],
            win_rate=full_diag["win_rate"],
            cell_win_rates={
                c: full_diag["by_opening_cell"][c]["all"]["F4_win"] for c in full_diag["by_opening_cell"]
            },
            prior_skill_cards={k: myopic_winrate_only_card_v15(v) for k, v in cards.items()},
        )
        mode_note = (
            "MYOPIC WIN-RATE-ONLY MODE: Propose ONE new skill task targeting the lowest win-rate scenarios. "
            "Set `partner_skill_id` to an existing skill or `'none'`."
        )
    else:
        evidence_payload = dict(
            funnel_diagnosis=strip_digests_for_prompt(full_diag),
            dual_skill_archive=archive.summary_for_llm(),
            counterfactual_skill_cards=cards,
        )
        mode_note = (
            "BIDIRECTIONAL EMERGENCE & DUAL-ARCHIVE INCUBATION MODE:\n"
            "  1. Inspect `overall_funnel` AND `failed_episodes_funnel` (`F1 Cohesive Contact -> F2 Sync Multi-Shooter Volley "
            "-> F3 Mid-Fight Positive Trade -> F4 Win`) plus `stage_transition_gaps`.\n"
            "  2. If `incubated_skills_awaiting_partner` is NON-EMPTY, examine its `post_handover_diagnosis`! Propose the "
            "complementary partner/successor skill (setting `partner_skill_id` to that incubated skill and matching its "
            "`target_cells` so they co-activate >=25% and unlock supermodular team wins!).\n"
            "  3. Otherwise, unlock the earliest starving stage bottleneck:\n"
            "       - Low `F1_cohesive_contact` on dispersed cells (`spread_balanced`, `spread_melee_heavy`) -> "
            "`regroup_and_form` or `isolated_ally_rescue` in `pre_contact` (`max_rule_steps_per_ep` ~ 14..18, `ranged_anchor` / `team_centroid`).\n"
            "       - High `F1` but drop at `F2` or `F3` -> `synchronized_focus_burst` (`shared_focus_enemy`, `require_sync_volley_ready=true` or `first_contact`/`mid_battle`) "
            "or `peel_and_cover_retreat` (`pressured_unit` retreats on `safe_retreat_vec` while `nearest_healthy_ally_to_pressured` / `nearest_melee_to_pressured` intercepts on `pressured_ally_cover`, `max_rule_steps_per_ep` ~ 10..14!).\n"
            "       - Late losses / splash -> `antisplash_flank_spread` or `endgame_pursuit_and_hold`."
        )

    prompt = (
        "You are the upper-level evolutionary strategist in BiCoSkill V15 (SMACv2 Protoss 5v5, 100% skill-composed, ZERO monolithic backbone).\n"
        + mode_note
        + "\nSTRICT EXECUTABLE RULES:\n"
        "  - `target_group` or `partner_group` containing `pressured` REQUIRES `trigger.pressured_mode != 'none'`.\n"
        "  - `target_group` or `partner_group` containing `isolated` REQUIRES `trigger.require_isolated_ally = true`.\n"
        "  - `partner_group` MUST differ from `target_group`.\n"
        "  - `trigger` MUST fire on >=14% of target-cell episodes, and if `partner_skill_id != 'none'`, co-occur >=25%!\n"
        "Output JSON only. No tools, files, commands, or web.\n"
        + json.dumps(
            dict(
                call_name=call_name,
                current_tactical_program=cur_prog,
                available_skills=existing,
                evidence=evidence_payload,
            ),
            sort_keys=True,
        )
    )
    inc_rules = None if myopic_mode else archive.incubated_rules
    ans, co_stats = ask_llm_skill_task_v15(
        f"demand_{call_name}", prompt, existing, explore_eval=cur_exp, incubated_rules=inc_rules, sdir=sdir
    )
    save_json(sdir / f"decisions/demand_{call_name}.json", dict(task=ans, coactivation=co_stats))
    print(
        f"[V15 DEMAND {call_name}] skill={ans['skill_name']} arch={ans['behavior_archetype']} "
        f"partner={ans['partner_skill_id']} cells={ans['target_cells']} trig={co_stats['trigger_ep_rate']*100:.1f}% "
        f"co={co_stats['partner_cooccurrence_rate']*100:.1f}%",
        flush=True,
    )
    return ans, co_stats


def llm_replan_program_v15(
    call_name: str,
    cur_prog: Dict[str, Any],
    cur_exp: Dict[str, Any],
    cur_conf: Dict[str, Any],
    available_skill_ids: Sequence[str],
    skill_to_slot: Dict[str, int],
    policy_ckpt: Path,
    cards_for_llm: Dict[str, Any],
    archive_summary: Dict[str, Any],
    extra_probes: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]],
    p_exp: Dict[str, Any],
    p_conf: Dict[str, Any],
    workers: int,
    port_offset: int,
    device: torch.device,
    sdir: Path,
    *,
    strict_myopic_improvement: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Ask `gemini-4-neon-high` for up to 3 multi-group `TacticalProgramV15` candidates, evaluate on explore & confirm!"""
    diag = analyze_stage_funnel_and_frontiers_v15(cur_exp)
    probe_summaries = {
        lbl: dict(
            wins=int(ev["wins"]),
            win_rate=round(int(ev["wins"]) / max(1, int(ev["n"])), 4),
            funnel=(None if strict_myopic_improvement else analyze_stage_funnel_and_frontiers_v15(ev)["overall_funnel"]),
            program=prog,
        )
        for lbl, (prog, ev) in extra_probes.items()
    }
    schema = tactical_program_v15_schema(available_skill_ids)
    prompt = (
        "You are the upper-level multi-agent tactical orchestrator in BiCoSkill V15 (SMACv2 Protoss 5v5, ZERO monolithic backbone).\n"
        "Every alive unit on every step is controlled by an explicit skill from `available_skills`.\n"
        "Synthesize 1 to 3 candidate `TacticalProgramV15` multi-group tactical programs that maximize team win rate by:\n"
        "  1. Deploying prerequisite skills (e.g. pre-contact rendezvous / isolated rescue) ONLY within bounded `max_rule_steps_per_ep` (~12..18 steps) and dispersed `min_live_spread` so they hand over cleanly upon contact!\n"
        "  2. Coordinating parallel disjoint groups during combat (e.g. `pressured_unit` peeling while `nearest_healthy_ally_to_pressured` / `nearest_melee_to_pressured` covers, or synchronized focus volleys when `require_sync_volley_ready` / `require_low_hp_enemy`).\n"
        "  3. Combining newly trained skills WITH any incubated partner skills when `probe_evaluations` or `skill_cards` show complementary synergy!\n"
        "Output JSON only. No tools, files, commands, or web.\n"
        + json.dumps(
            dict(
                call_name=call_name,
                available_skills=sorted(set(available_skill_ids)),
                archive_summary=archive_summary,
                current_program=cur_prog,
                current_explore_wins=int(cur_exp["wins"]),
                current_explore_n=int(cur_exp["n"]),
                current_diagnosis=(
                    dict(wins=diag["wins"], n=diag["n"], win_rate=diag["win_rate"])
                    if strict_myopic_improvement
                    else diag
                ),
                skill_cards=cards_for_llm,
                probe_evaluations=probe_summaries,
            ),
            sort_keys=True,
        )
    )
    ans = ask_llm_v15(f"replan_{call_name}", prompt, schema, sdir=sdir)
    cands: List[Tuple[str, Dict[str, Any]]] = [
        (f"llm_cand_{i}", sanitize_program_v15(cp)) for i, cp in enumerate(ans["candidate_programs"])
    ]
    for lbl, (p_pr, _ev) in extra_probes.items():
        cands.append((f"probe_{lbl}", sanitize_program_v15(p_pr)))

    ev_dir = sdir / "evals" / f"replan_{call_name}"
    ev_dir.mkdir(parents=True, exist_ok=True)

    exp_map: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    need_exp = [
        (lbl, pr)
        for lbl, pr in cands
        if not (lbl.startswith("probe_") and lbl[6:] in extra_probes) and not (ev_dir / f"{lbl}_exp.json").exists()
    ]
    if need_exp:
        vec = DisjointPortLedgerEnv(
            workers, _next_ledger_dir(sdir, f"rp_exp_{call_name}"), 152000000 + abs(hash(call_name)) % 50000, port_slot_offset=port_offset
        )
        try:
            for lbl, pr in need_exp:
                d = eval_v15_program(vec, p_exp, pr, skill_to_slot, policy_ckpt, column="dev_eval", device=device)
                save_json(ev_dir / f"{lbl}_exp.json", d)
        finally:
            vec.close()

    for lbl, pr in cands:
        if lbl.startswith("probe_") and lbl[6:] in extra_probes:
            exp_map[lbl] = (pr, extra_probes[lbl[6:]][1])
        else:
            exp_map[lbl] = (pr, read(ev_dir / f"{lbl}_exp.json"))

    # Confirm top-2 explore candidates on `dev_confirm_120`!
    ranked = sorted(exp_map.items(), key=lambda kv: int(kv[1][1]["wins"]), reverse=True)[:2]
    need_conf = [(lbl, pr) for lbl, (pr, _e) in ranked if not (ev_dir / f"{lbl}_conf.json").exists()]
    if need_conf:
        vec = DisjointPortLedgerEnv(
            workers, _next_ledger_dir(sdir, f"rp_cnf_{call_name}"), 152100000 + abs(hash(call_name)) % 50000, port_slot_offset=port_offset
        )
        try:
            for lbl, pr in need_conf:
                d = eval_v15_program(vec, p_conf, pr, skill_to_slot, policy_ckpt, column="dev_eval", device=device)
                save_json(ev_dir / f"{lbl}_conf.json", d)
        finally:
            vec.close()

    best_lbl = "keep_current"
    best_prog, best_exp, best_conf = cur_prog, cur_exp, cur_conf
    best_score = (int(cur_conf["wins"]), int(cur_exp["wins"]))

    cand_records = []
    for lbl, (pr, d_exp) in ranked:
        d_conf = read(ev_dir / f"{lbl}_conf.json")
        cand_records.append(dict(label=lbl, plan_name=pr["plan_name"], exp_wins=int(d_exp["wins"]), conf_wins=int(d_conf["wins"])))
        if strict_myopic_improvement:
            if int(d_conf["wins"]) > best_score[0]:
                best_lbl, best_prog, best_exp, best_conf = lbl, pr, d_exp, d_conf
                best_score = (int(d_conf["wins"]), int(d_exp["wins"]))
        else:
            # Accept if confirm improves OR confirm ties/within 1 win while explore+confirm combined strictly improves!
            comb_cur = best_score[0] + best_score[1]
            comb_new = int(d_conf["wins"]) + int(d_exp["wins"])
            if int(d_conf["wins"]) > best_score[0] or (int(d_conf["wins"]) >= best_score[0] - 1 and comb_new > comb_cur + 1):
                best_lbl, best_prog, best_exp, best_conf = lbl, pr, d_exp, d_conf
                best_score = (int(d_conf["wins"]), int(d_exp["wins"]))

    rec = dict(
        call_name=call_name,
        selected=best_lbl,
        selected_plan_name=best_prog["plan_name"],
        exp_wins=int(best_exp["wins"]),
        conf_wins=int(best_conf["wins"]),
        candidates=cand_records,
    )
    save_json(sdir / f"decisions/replan_{call_name}.json", rec)
    print(
        f"[V15 REPLAN {call_name}] selected={best_lbl} ({best_prog['plan_name']}) "
        f"exp={best_exp['wins']}/120 conf={best_conf['wins']}/120",
        flush=True,
    )
    return best_prog, best_exp, best_conf, rec


def cmd_build_k0(seed: int, device: torch.device, workers: int, port_offset: int, root: Path = STUDY_ROOT) -> Dict[str, Any]:
    preflight_v15(root)
    sdir = seed_dir(seed, root)
    state_p = sdir / "k0/state.json"
    if state_p.exists():
        print(f"[V15 K0 s{seed}] Already complete.", flush=True)
        return read(state_p)

    p_exp = load_panel_v15("dev_explore_120", root)
    p_conf = load_panel_v15("dev_confirm_120", root)
    k0_dir = sdir / "k0"
    man_p = k0_dir / "k0_manifest.json"
    if man_p.exists():
        man = read(man_p)
    else:
        vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(sdir, "build_k0"), seed * 10000 + 100, port_slot_offset=port_offset)
        try:
            man = build_k0_reactive_base_v15(
                vec, k0_dir, demo_steps=K0_DEMO_STEPS, ppo_steps=K0_PPO_STEPS, seed=seed, device=device
            )
            man["ledger"] = vec.counts()
            require(man["ledger"].get("demo", 0) == K0_DEMO_STEPS, f"K0 demo steps != {K0_DEMO_STEPS}")
            require(man["ledger"].get("skill_train", 0) == K0_PPO_STEPS, f"K0 PPO steps != {K0_PPO_STEPS}")
            save_json(man_p, man)
        finally:
            vec.close()

    k0_prog = default_k0_program_v15()
    k0_ckpt = Path(man["k0_ckpt"])
    exp_p = k0_dir / "k0_explore_120.json"
    conf_p = k0_dir / "k0_confirm_120.json"
    if not (exp_p.exists() and conf_p.exists()):
        vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(sdir, "eval_k0"), seed * 10000 + 200, port_slot_offset=port_offset)
        try:
            if not exp_p.exists():
                save_json(exp_p, eval_v15_program(vec, p_exp, k0_prog, man["skill_to_slot"], k0_ckpt, column="dev_eval", device=device))
            if not conf_p.exists():
                save_json(conf_p, eval_v15_program(vec, p_conf, k0_prog, man["skill_to_slot"], k0_ckpt, column="dev_eval", device=device))
        finally:
            vec.close()

    d_exp, d_conf = read(exp_p), read(conf_p)
    funnel0 = analyze_stage_funnel_and_frontiers_v15(d_exp)
    st = dict(
        seed=seed,
        k0_steps=int(man["total_k0_steps"]),
        k0_ckpt=str(k0_ckpt),
        k0_sha=sha(k0_ckpt),
        gen_bc_ckpt=man["gen_bc_ckpt"],
        gen_bc_sha=man["gen_bc_sha"],
        skill_to_slot=man["skill_to_slot"],
        archetype_by_skill=man["archetype_by_skill"],
        k0_program=k0_prog,
        k0_exp_path=str(exp_p),
        k0_conf_path=str(conf_p),
        k0_exp_wins=int(d_exp["wins"]),
        k0_conf_wins=int(d_conf["wins"]),
        k0_funnel=funnel0["overall_funnel"],
    )
    save_json(state_p, st)
    print(
        f"[V15 K0 DONE s{seed}] steps={st['k0_steps']:,} exp={st['k0_exp_wins']}/120 "
        f"conf={st['k0_conf_wins']}/120 funnel={st['k0_funnel']}",
        flush=True,
    )
    return st


def cmd_arm_planonly(seed: int, device: torch.device, workers: int, port_offset: int, root: Path = STUDY_ROOT) -> Dict[str, Any]:
    """Arm ① `Planning-Only`: Frozen `180K` K0 + `0` extra RL + 3 rounds `gemini-4-neon-high` orchestration."""
    sdir = seed_dir(seed, root)
    out_p = sdir / "arm_planonly/state.json"
    if out_p.exists():
        return read(out_p)

    k0 = read(sdir / "k0/state.json")
    p_exp = load_panel_v15("dev_explore_120", root)
    p_conf = load_panel_v15("dev_confirm_120", root)
    cur_prog = sanitize_program_v15(k0["k0_program"])
    cur_exp = read(Path(k0["k0_exp_path"]))
    cur_conf = read(Path(k0["k0_conf_path"]))
    k0_ckpt = Path(k0["k0_ckpt"])
    arch = DualSkillArchiveV15(K0_NEURAL_SKILLS_V15)

    logs = []
    for r in range(1, N_ROUNDS + 1):
        cur_prog, cur_exp, cur_conf, rec = llm_replan_program_v15(
            f"s{seed}_planonly_r{r}",
            cur_prog,
            cur_exp,
            cur_conf,
            list(K0_NEURAL_SKILLS_V15),
            k0["skill_to_slot"],
            k0_ckpt,
            {},
            arch.summary_for_llm(),
            {},
            p_exp,
            p_conf,
            workers,
            port_offset,
            device,
            sdir,
        )
        logs.append(rec)

    out = dict(
        arm="planning_only",
        seed=seed,
        total_rl_steps=int(k0["k0_steps"]),
        extra_rl_steps=0,
        final_ckpt=str(k0_ckpt),
        final_sha=sha(k0_ckpt),
        skill_to_slot=k0["skill_to_slot"],
        program=cur_prog,
        exp_wins=int(cur_exp["wins"]),
        conf_wins=int(cur_conf["wins"]),
        round_logs=logs,
    )
    save_json(out_p, out)
    print(f"[V15 ARM① PLAN-ONLY DONE s{seed}] conf={out['conf_wins']}/120", flush=True)
    return out


def cmd_arm_explonly(seed: int, device: torch.device, workers: int, port_offset: int, root: Path = STUDY_ROOT) -> Dict[str, Any]:
    """Arm ② `Exploration-Only`: `600,000` exact RL steps, autonomous skill curriculum + statistical selector (`0` LLM calls)."""
    sdir = seed_dir(seed, root)
    out_p = sdir / "arm_explonly/state.json"
    if out_p.exists():
        return read(out_p)

    k0 = read(sdir / "k0/state.json")
    p_exp = load_panel_v15("dev_explore_120", root)
    p_conf = load_panel_v15("dev_confirm_120", root)
    skill_to_slot = dict(k0["skill_to_slot"])
    arch_map = dict(k0["archetype_by_skill"])
    cur_ckpt = Path(k0["k0_ckpt"])
    cur_prog = sanitize_program_v15(k0["k0_program"])
    cur_exp = read(Path(k0["k0_exp_path"]))
    cur_conf = read(Path(k0["k0_conf_path"]))

    extra_steps = 0
    rlogs = []
    for r in range(1, N_ROUNDS + 1):
        task = autonomous_curriculum_task_v15(r)
        sid = f"sk_{task['skill_name']}"
        slot = len(skill_to_slot)
        skill_to_slot[sid] = slot
        arch_map[sid] = str(task["behavior_archetype"])
        trial_rule, prac_prog = build_practice_program_v15(cur_prog, task, sid)

        rdir = sdir / f"arm_explonly/r{r}_{sid}"
        dp_p = rdir / "dual_phase_receipt.json"
        if dp_p.exists():
            dp_rec = read(dp_p)
        else:
            vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(sdir, f"expl_r{r}"), seed * 10000 + 1000 + r * 100, port_slot_offset=port_offset)
            try:
                dp_rec = train_skill_dual_phase_v15(
                    vec,
                    cur_ckpt,
                    prac_prog,
                    skill_to_slot,
                    sid,
                    str(task["parent_skill_id"]),
                    "none",
                    arch_map,
                    task["target_cells"],
                    rdir,
                    tag=f"s{seed}_expl_r{r}",
                    phase_a_steps=PHASE_A_STEPS,
                    phase_b_steps=PHASE_B_STEPS,
                    seed=seed * 1000 + 300 + r * 37,
                    device=device,
                )
                dp_rec["ledger"] = vec.counts()
                require(dp_rec["ledger"].get("skill_train", 0) == ROUND_STEPS, "ExplOnly round step mismatch")
                save_json(dp_p, dp_rec)
            finally:
                vec.close()

        extra_steps += int(dp_rec["total_round_steps"])
        cand_ckpt = Path(dp_rec["phase_b_ckpt"])
        ev_dir = rdir / "evals"
        ev_dir.mkdir(parents=True, exist_ok=True)
        b_exp_p, b_cnf_p = ev_dir / "base_exp.json", ev_dir / "base_conf.json"
        t_exp_p, t_cnf_p = ev_dir / "trial_exp.json", ev_dir / "trial_conf.json"
        if not all(p.exists() for p in (b_exp_p, b_cnf_p, t_exp_p, t_cnf_p)):
            vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(sdir, f"expl_ev_r{r}"), seed * 10000 + 1500 + r * 100, port_slot_offset=port_offset)
            try:
                if not b_exp_p.exists():
                    save_json(b_exp_p, eval_v15_program(vec, p_exp, cur_prog, skill_to_slot, cand_ckpt, column="dev_eval", device=device))
                if not b_cnf_p.exists():
                    save_json(b_cnf_p, eval_v15_program(vec, p_conf, cur_prog, skill_to_slot, cand_ckpt, column="dev_eval", device=device))
                if not t_exp_p.exists():
                    save_json(t_exp_p, eval_v15_program(vec, p_exp, prac_prog, skill_to_slot, cand_ckpt, column="dev_eval", device=device))
                if not t_cnf_p.exists():
                    save_json(t_cnf_p, eval_v15_program(vec, p_conf, prac_prog, skill_to_slot, cand_ckpt, column="dev_eval", device=device))
            finally:
                vec.close()

        b_exp, b_cnf = read(b_exp_p), read(b_cnf_p)
        t_exp, t_cnf = read(t_exp_p), read(t_cnf_p)
        cur_ckpt = cand_ckpt
        sel_lbl, cur_prog = statistical_selector_v15([("base", cur_prog, b_exp, b_cnf), ("trial", prac_prog, t_exp, t_cnf)])
        cur_exp, cur_conf = (t_exp, t_cnf) if sel_lbl == "trial" else (b_exp, b_cnf)
        rlogs.append(dict(round=r, skill_id=sid, selected=sel_lbl, exp_wins=int(cur_exp["wins"]), conf_wins=int(cur_conf["wins"])))

    out = dict(
        arm="exploration_only",
        seed=seed,
        total_rl_steps=int(k0["k0_steps"]) + extra_steps,
        extra_rl_steps=extra_steps,
        final_ckpt=str(cur_ckpt),
        final_sha=sha(cur_ckpt),
        skill_to_slot=skill_to_slot,
        program=cur_prog,
        exp_wins=int(cur_exp["wins"]),
        conf_wins=int(cur_conf["wins"]),
        round_logs=rlogs,
    )
    require(out["total_rl_steps"] == TOTAL_RL_STEPS, f"ExplOnly budget != {TOTAL_RL_STEPS}")
    save_json(out_p, out)
    print(f"[V15 ARM② EXPL-ONLY DONE s{seed}] steps={out['total_rl_steps']:,} conf={out['conf_wins']}/120", flush=True)
    return out


def cmd_arm_decoupled(seed: int, device: torch.device, workers: int, port_offset: int, root: Path = STUDY_ROOT) -> Dict[str, Any]:
    """Arm ③ `Decoupled`: Open-loop 3-skill curriculum committed at `K0` (NO mid-training feedback) + final 3-round LLM orchestration."""
    sdir = seed_dir(seed, root)
    out_p = sdir / "arm_decoupled/state.json"
    if out_p.exists():
        return read(out_p)

    k0 = read(sdir / "k0/state.json")
    p_exp = load_panel_v15("dev_explore_120", root)
    p_conf = load_panel_v15("dev_confirm_120", root)
    skill_to_slot = dict(k0["skill_to_slot"])
    arch_map = dict(k0["archetype_by_skill"])
    cur_ckpt = Path(k0["k0_ckpt"])
    k0_prog = sanitize_program_v15(k0["k0_program"])
    k0_exp = read(Path(k0["k0_exp_path"]))
    k0_conf = read(Path(k0["k0_conf_path"]))

    # Open-loop: propose all 3 skill tasks from K0's initial snapshot ONLY (zero intermediate feedback!)
    arch = DualSkillArchiveV15(K0_NEURAL_SKILLS_V15)
    open_loop_tasks: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    sim_prog = json.loads(json.dumps(k0_prog))
    for r in range(1, N_ROUNDS + 1):
        task, co_st = llm_propose_skill_v15(
            f"s{seed}_decoupled_openloop_t{r}",
            sim_prog,
            k0_exp,
            arch,
            {},
            sdir,
            myopic_mode=False,
        )
        sid = task["skill_name"] if task["skill_name"].startswith("sk_") else f"sk_{task['skill_name']}"
        tr_rule, sim_prog = build_practice_program_v15(sim_prog, task, sid)
        arch.active_skills[sid] = dict(skill_id=sid, status="planned_open_loop", round_added=r, task_spec=task)
        open_loop_tasks.append((sid, task, tr_rule))

    # Execute 3 x 140K lower RL sequentially WITHOUT mid-training LLM inspection or adjustment
    extra_steps = 0
    train_prog = json.loads(json.dumps(k0_prog))
    for r, (sid, task, tr_rule) in enumerate(open_loop_tasks, start=1):
        skill_to_slot[sid] = len(skill_to_slot)
        arch_map[sid] = str(task["behavior_archetype"])
        train_prog = insert_rule_into_program_v15(train_prog, tr_rule, priority=int(task["insert_priority"]), plan_name=f"decoupled_train_r{r}")

        rdir = sdir / f"arm_decoupled/r{r}_{sid}"
        dp_p = rdir / "dual_phase_receipt.json"
        if dp_p.exists():
            dp_rec = read(dp_p)
        else:
            vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(sdir, f"dec_r{r}"), seed * 10000 + 2000 + r * 100, port_slot_offset=port_offset)
            try:
                dp_rec = train_skill_dual_phase_v15(
                    vec,
                    cur_ckpt,
                    train_prog,
                    skill_to_slot,
                    sid,
                    str(task["parent_skill_id"]),
                    str(task["partner_skill_id"]),
                    arch_map,
                    task["target_cells"],
                    rdir,
                    tag=f"s{seed}_dec_r{r}",
                    phase_a_steps=PHASE_A_STEPS,
                    phase_b_steps=PHASE_B_STEPS,
                    seed=seed * 1000 + 400 + r * 37,
                    device=device,
                )
                dp_rec["ledger"] = vec.counts()
                require(dp_rec["ledger"].get("skill_train", 0) == ROUND_STEPS, "Decoupled round step mismatch")
                save_json(dp_p, dp_rec)
            finally:
                vec.close()
        extra_steps += int(dp_rec["total_round_steps"])
        cur_ckpt = Path(dp_rec["phase_b_ckpt"])

    # Final one-way upward capability evaluation & 3 rounds of `gemini-4-neon-high` tactical planning
    fdir = sdir / "arm_decoupled/final_eval"
    fdir.mkdir(parents=True, exist_ok=True)
    fb_exp_p, fb_cnf_p = fdir / "base_exp.json", fdir / "base_conf.json"
    probe_ps = {sid: fdir / f"probe_{sid}_exp.json" for sid, _, _ in open_loop_tasks}
    comp_exp_p = fdir / "probe_all_exp.json"
    if not (fb_exp_p.exists() and fb_cnf_p.exists() and comp_exp_p.exists() and all(p.exists() for p in probe_ps.values())):
        vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(sdir, "dec_final_ev"), seed * 10000 + 2800, port_slot_offset=port_offset)
        try:
            if not fb_exp_p.exists():
                save_json(fb_exp_p, eval_v15_program(vec, p_exp, k0_prog, skill_to_slot, cur_ckpt, column="dev_eval", device=device))
            if not fb_cnf_p.exists():
                save_json(fb_cnf_p, eval_v15_program(vec, p_conf, k0_prog, skill_to_slot, cur_ckpt, column="dev_eval", device=device))
            if not comp_exp_p.exists():
                save_json(comp_exp_p, eval_v15_program(vec, p_exp, train_prog, skill_to_slot, cur_ckpt, column="dev_eval", device=device))
            for sid, task, tr_rule in open_loop_tasks:
                if not probe_ps[sid].exists():
                    sp = insert_rule_into_program_v15(k0_prog, tr_rule, priority=int(task["insert_priority"]), plan_name=f"single_{sid}")
                    save_json(probe_ps[sid], eval_v15_program(vec, p_exp, sp, skill_to_slot, cur_ckpt, column="dev_eval", device=device))
        finally:
            vec.close()

    cur_prog = k0_prog
    cur_exp, cur_conf = read(fb_exp_p), read(fb_cnf_p)
    cards: Dict[str, Any] = {}
    probes: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {"all_3_openloop": (train_prog, read(comp_exp_p))}
    for sid, task, tr_rule in open_loop_tasks:
        ev_s = read(probe_ps[sid])
        sp = insert_rule_into_program_v15(k0_prog, tr_rule, priority=int(task["insert_priority"]), plan_name=f"single_{sid}")
        probes[f"only_{sid}"] = (sp, ev_s)
        cards[sid] = build_counterfactual_skill_card_v15(sid, cur_exp, ev_s, task)

    plan_logs = []
    for pr_i in range(1, N_ROUNDS + 1):
        cur_prog, cur_exp, cur_conf, rec = llm_replan_program_v15(
            f"s{seed}_decoupled_plan{pr_i}",
            cur_prog,
            cur_exp,
            cur_conf,
            list(skill_to_slot.keys()),
            skill_to_slot,
            cur_ckpt,
            cards,
            arch.summary_for_llm(),
            probes if pr_i == 1 else {},
            p_exp,
            p_conf,
            workers,
            port_offset,
            device,
            sdir,
        )
        plan_logs.append(rec)

    out = dict(
        arm="decoupled",
        seed=seed,
        total_rl_steps=int(k0["k0_steps"]) + extra_steps,
        extra_rl_steps=extra_steps,
        final_ckpt=str(cur_ckpt),
        final_sha=sha(cur_ckpt),
        skill_to_slot=skill_to_slot,
        program=cur_prog,
        exp_wins=int(cur_exp["wins"]),
        conf_wins=int(cur_conf["wins"]),
        cards=cards,
        plan_logs=plan_logs,
    )
    require(out["total_rl_steps"] == TOTAL_RL_STEPS, f"Decoupled budget != {TOTAL_RL_STEPS}")
    save_json(out_p, out)
    print(f"[V15 ARM③ DECOUPLED DONE s{seed}] steps={out['total_rl_steps']:,} conf={out['conf_wins']}/120", flush=True)
    return out


def cmd_arm_myopic(seed: int, device: torch.device, workers: int, port_offset: int, root: Path = STUDY_ROOT) -> Dict[str, Any]:
    """Arm ④ `BiCoSkill-Myopic`: Closed-loop LLM w/o dual-archive incubation & w/o failed-episode funnel (greedy WR rollback gate)."""
    sdir = seed_dir(seed, root)
    out_p = sdir / "arm_myopic/state.json"
    if out_p.exists():
        return read(out_p)

    k0 = read(sdir / "k0/state.json")
    p_exp = load_panel_v15("dev_explore_120", root)
    p_conf = load_panel_v15("dev_confirm_120", root)
    skill_to_slot = dict(k0["skill_to_slot"])
    arch_map = dict(k0["archetype_by_skill"])
    cur_ckpt = Path(k0["k0_ckpt"])
    cur_prog = sanitize_program_v15(k0["k0_program"])
    cur_exp = read(Path(k0["k0_exp_path"]))
    cur_conf = read(Path(k0["k0_conf_path"]))

    arch = DualSkillArchiveV15(K0_NEURAL_SKILLS_V15)
    cards: Dict[str, Any] = {}
    extra_steps = 0
    rlogs = []

    for r in range(1, N_ROUNDS + 1):
        task, co_st = llm_propose_skill_v15(
            f"s{seed}_myopic_r{r}", cur_prog, cur_exp, arch, cards, sdir, myopic_mode=True
        )
        sid = task["skill_name"] if task["skill_name"].startswith("sk_") else f"sk_{task['skill_name']}"
        slot_new = len(skill_to_slot)
        trial_slots = dict(skill_to_slot)
        trial_slots[sid] = slot_new
        trial_arch = dict(arch_map)
        trial_arch[sid] = str(task["behavior_archetype"])
        trial_rule, prac_prog = build_practice_program_v15(cur_prog, task, sid)

        rdir = sdir / f"arm_myopic/r{r}_{sid}"
        dp_p = rdir / "dual_phase_receipt.json"
        if dp_p.exists():
            dp_rec = read(dp_p)
        else:
            vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(sdir, f"myo_r{r}"), seed * 10000 + 3000 + r * 100, port_slot_offset=port_offset)
            try:
                dp_rec = train_skill_dual_phase_v15(
                    vec,
                    cur_ckpt,
                    prac_prog,
                    trial_slots,
                    sid,
                    str(task["parent_skill_id"]),
                    str(task["partner_skill_id"]),
                    trial_arch,
                    task["target_cells"],
                    rdir,
                    tag=f"s{seed}_myopic_r{r}",
                    phase_a_steps=PHASE_A_STEPS,
                    phase_b_steps=PHASE_B_STEPS,
                    seed=seed * 1000 + 500 + r * 37,
                    device=device,
                )
                dp_rec["ledger"] = vec.counts()
                require(dp_rec["ledger"].get("skill_train", 0) == ROUND_STEPS, "Myopic round step mismatch")
                save_json(dp_p, dp_rec)
            finally:
                vec.close()

        extra_steps += int(dp_rec["total_round_steps"])
        cand_ckpt = Path(dp_rec["phase_b_ckpt"])

        ev_dir = rdir / "evals"
        ev_dir.mkdir(parents=True, exist_ok=True)
        b_exp_p, t_exp_p, b_cnf_p = ev_dir / "base_exp.json", ev_dir / "trial_exp.json", ev_dir / "base_conf.json"
        if not (b_exp_p.exists() and t_exp_p.exists() and b_cnf_p.exists()):
            vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(sdir, f"myo_ev_r{r}"), seed * 10000 + 3500 + r * 100, port_slot_offset=port_offset)
            try:
                if not b_exp_p.exists():
                    save_json(b_exp_p, eval_v15_program(vec, p_exp, cur_prog, trial_slots, cand_ckpt, column="dev_eval", device=device))
                if not t_exp_p.exists():
                    save_json(t_exp_p, eval_v15_program(vec, p_exp, prac_prog, trial_slots, cand_ckpt, column="dev_eval", device=device))
                if not b_cnf_p.exists():
                    save_json(b_cnf_p, eval_v15_program(vec, p_conf, cur_prog, trial_slots, cand_ckpt, column="dev_eval", device=device))
            finally:
                vec.close()

        b_exp, t_exp, b_cnf = read(b_exp_p), read(t_exp_p), read(b_cnf_p)
        full_card = build_counterfactual_skill_card_v15(sid, b_exp, t_exp, task)
        myo_card = myopic_winrate_only_card_v15(full_card)
        cards[sid] = full_card

        cand_avail = sorted(set(arch.available_for_planning()) | {sid})
        new_prog, new_exp, new_conf, rp_rec = llm_replan_program_v15(
            f"s{seed}_myopic_r{r}",
            cur_prog,
            b_exp,
            cur_conf,
            cand_avail,
            trial_slots,
            cand_ckpt,
            {sid: myo_card},
            dict(active_skills=list(arch.active_skills.keys()), myopic_gate="STRICT_WINRATE_IMPROVEMENT_REQUIRED"),
            {"trial_practice": (prac_prog, t_exp)},
            p_exp,
            p_conf,
            workers,
            port_offset,
            device,
            sdir,
            strict_myopic_improvement=True,
        )

        # Greedy Myopic Gate: accept ONLY if whole-game confirm wins strictly beat pre-round `cur_conf["wins"]`!
        if int(new_conf["wins"]) > int(cur_conf["wins"]):
            accepted = True
            cur_ckpt = cand_ckpt
            skill_to_slot = trial_slots
            arch_map = trial_arch
            cur_prog, cur_exp, cur_conf = new_prog, new_exp, new_conf
            arch.register_round_outcome(r, sid, task, trial_rule, full_card, cur_prog, allow_incubation=False)
        else:
            accepted = False
            # Roll back checkpoint & skill slot (no incubation archive!)
            arch.rejected_skills[sid] = dict(skill_id=sid, status="rejected_myopic_rollback", round_added=r, card=myo_card)

        rlogs.append(
            dict(
                round=r,
                skill_id=sid,
                accepted_myopic=accepted,
                active_conf_wins=int(cur_conf["wins"]),
                candidate_conf_wins=int(new_conf["wins"]),
                would_have_incubated=(full_card["archive_recommendation"] == "INCUBATE_PARTNER_NEEDED"),
                replan=rp_rec,
            )
        )
        print(
            f"[V15 MYOPIC R{r} s{seed}] sid={sid} accepted={accepted} conf={cur_conf['wins']}/120 "
            f"(would_incubate={full_card['archive_recommendation'] == 'INCUBATE_PARTNER_NEEDED'})",
            flush=True,
        )

    out = dict(
        arm="bicoskill_myopic",
        seed=seed,
        total_rl_steps=int(k0["k0_steps"]) + extra_steps,
        extra_rl_steps=extra_steps,
        final_ckpt=str(cur_ckpt),
        final_sha=sha(cur_ckpt),
        skill_to_slot=skill_to_slot,
        program=cur_prog,
        exp_wins=int(cur_exp["wins"]),
        conf_wins=int(cur_conf["wins"]),
        archive=arch.summary_for_llm(),
        round_logs=rlogs,
    )
    require(out["total_rl_steps"] == TOTAL_RL_STEPS, f"Myopic budget != {TOTAL_RL_STEPS}")
    save_json(out_p, out)
    print(f"[V15 ARM④ MYOPIC DONE s{seed}] steps={out['total_rl_steps']:,} conf={out['conf_wins']}/120", flush=True)
    return out


def cmd_arm_bicoskill(seed: int, device: torch.device, workers: int, port_offset: int, root: Path = STUDY_ROOT) -> Dict[str, Any]:
    """Arm ⑤ `BiCoSkill V15 Full`: Closed-loop 4-Stage Failed-Episode Funnel + Dual-Archive Incubation + 2x2 Re-Orchestration."""
    sdir = seed_dir(seed, root)
    out_p = sdir / "arm_bicoskill/state.json"
    if out_p.exists():
        return read(out_p)

    k0 = read(sdir / "k0/state.json")
    p_exp = load_panel_v15("dev_explore_120", root)
    p_conf = load_panel_v15("dev_confirm_120", root)
    skill_to_slot = dict(k0["skill_to_slot"])
    arch_map = dict(k0["archetype_by_skill"])
    cur_ckpt = Path(k0["k0_ckpt"])
    cur_prog = sanitize_program_v15(k0["k0_program"])
    cur_exp = read(Path(k0["k0_exp_path"]))
    cur_conf = read(Path(k0["k0_conf_path"]))

    arch = DualSkillArchiveV15(K0_NEURAL_SKILLS_V15)
    cards: Dict[str, Any] = {}
    discovered_rules: Dict[str, Tuple[Dict[str, Any], int, Dict[str, Any]]] = {}
    milestones: Dict[str, Dict[str, Any]] = {}
    synergy_2x2_logs: List[Dict[str, Any]] = []
    extra_steps = 0
    rlogs = []

    for r in range(1, N_ROUNDS + 1):
        task, co_st = llm_propose_skill_v15(
            f"s{seed}_bicoskill_r{r}", cur_prog, cur_exp, arch, cards, sdir, myopic_mode=False
        )
        sid = task["skill_name"] if task["skill_name"].startswith("sk_") else f"sk_{task['skill_name']}"
        skill_to_slot[sid] = len(skill_to_slot)
        arch_map[sid] = str(task["behavior_archetype"])
        trial_rule, prac_prog = build_practice_program_v15(cur_prog, task, sid, incubated_rules=arch.incubated_rules)
        discovered_rules[sid] = (trial_rule, int(task["insert_priority"]), task)

        rdir = sdir / f"arm_bicoskill/r{r}_{sid}"
        dp_p = rdir / "dual_phase_receipt.json"
        if dp_p.exists():
            dp_rec = read(dp_p)
        else:
            vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(sdir, f"bico_r{r}"), seed * 10000 + 4000 + r * 100, port_slot_offset=port_offset)
            try:
                dp_rec = train_skill_dual_phase_v15(
                    vec,
                    cur_ckpt,
                    prac_prog,
                    skill_to_slot,
                    sid,
                    str(task["parent_skill_id"]),
                    str(task["partner_skill_id"]),
                    arch_map,
                    task["target_cells"],
                    rdir,
                    tag=f"s{seed}_bico_r{r}",
                    phase_a_steps=PHASE_A_STEPS,
                    phase_b_steps=PHASE_B_STEPS,
                    seed=seed * 1000 + 600 + r * 37,
                    device=device,
                )
                dp_rec["ledger"] = vec.counts()
                require(dp_rec["ledger"].get("skill_train", 0) == ROUND_STEPS, "BiCoSkill round step mismatch")
                save_json(dp_p, dp_rec)
            finally:
                vec.close()

        extra_steps += int(dp_rec["total_round_steps"])
        ckpt_a = Path(dp_rec["phase_a_ckpt"])
        ckpt_b = Path(dp_rec["phase_b_ckpt"])

        # Non-regression check (`phase_b_ckpt` vs `phase_a_ckpt` on `dev_explore_120`) + counterfactual probes!
        ev_dir = rdir / "evals"
        ev_dir.mkdir(parents=True, exist_ok=True)
        pa_exp_p = ev_dir / "prac_phaseA_exp.json"
        pb_exp_p = ev_dir / "prac_phaseB_exp.json"
        if not (pa_exp_p.exists() and pb_exp_p.exists()):
            vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(sdir, f"bico_ab_r{r}"), seed * 10000 + 4400 + r * 100, port_slot_offset=port_offset)
            try:
                if not pa_exp_p.exists():
                    save_json(pa_exp_p, eval_v15_program(vec, p_exp, prac_prog, skill_to_slot, ckpt_a, column="dev_eval", device=device))
                if not pb_exp_p.exists():
                    save_json(pb_exp_p, eval_v15_program(vec, p_exp, prac_prog, skill_to_slot, ckpt_b, column="dev_eval", device=device))
            finally:
                vec.close()

        pa_exp, pb_exp = read(pa_exp_p), read(pb_exp_p)
        use_ckpt = ckpt_b if int(pb_exp["wins"]) >= int(pa_exp["wins"]) - 2 else ckpt_a
        t_prac_exp = pb_exp if use_ckpt == ckpt_b else pa_exp

        # Evaluate matched `base_exp` & `base_conf` on `use_ckpt` + optional `2x2` if an incubated partner exists!
        b_exp_p, b_cnf_p = ev_dir / "base_exp.json", ev_dir / "base_conf.json"
        only_new_prog = insert_rule_into_program_v15(cur_prog, trial_rule, priority=int(task["insert_priority"]), plan_name=f"only_{sid}")
        on_exp_p = ev_dir / "only_new_exp.json"

        partner_inc_sid = str(task["partner_skill_id"]) if str(task["partner_skill_id"]) in arch.incubated_rules else None
        inc_only_p = ev_dir / "inc_only_exp.json"

        need_ev = (not b_exp_p.exists()) or (not b_cnf_p.exists()) or (not on_exp_p.exists()) or (partner_inc_sid is not None and not inc_only_p.exists())
        if need_ev:
            vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(sdir, f"bico_ev_r{r}"), seed * 10000 + 4600 + r * 100, port_slot_offset=port_offset)
            try:
                if not b_exp_p.exists():
                    save_json(b_exp_p, eval_v15_program(vec, p_exp, cur_prog, skill_to_slot, use_ckpt, column="dev_eval", device=device))
                if not b_cnf_p.exists():
                    save_json(b_cnf_p, eval_v15_program(vec, p_conf, cur_prog, skill_to_slot, use_ckpt, column="dev_eval", device=device))
                if not on_exp_p.exists():
                    if json.dumps(only_new_prog, sort_keys=True) == json.dumps(prac_prog, sort_keys=True):
                        save_json(on_exp_p, t_prac_exp)
                    else:
                        save_json(on_exp_p, eval_v15_program(vec, p_exp, only_new_prog, skill_to_slot, use_ckpt, column="dev_eval", device=device))
                if partner_inc_sid is not None and not inc_only_p.exists():
                    inc_r, inc_pr = arch.incubated_rules[partner_inc_sid]
                    inc_prog = insert_rule_into_program_v15(cur_prog, inc_r, priority=inc_pr, plan_name=f"only_{partner_inc_sid}")
                    save_json(inc_only_p, eval_v15_program(vec, p_exp, inc_prog, skill_to_slot, use_ckpt, column="dev_eval", device=device))
            finally:
                vec.close()

        b_exp, b_cnf, on_exp = read(b_exp_p), read(b_cnf_p), read(on_exp_p)
        card = build_counterfactual_skill_card_v15(sid, b_exp, on_exp, task)
        cards[sid] = card

        probes: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {
            f"with_{sid}": (only_new_prog, on_exp),
        }
        if partner_inc_sid is not None:
            inc_exp = read(inc_only_p)
            inc_r, inc_pr = arch.incubated_rules[partner_inc_sid]
            inc_prog = insert_rule_into_program_v15(cur_prog, inc_r, priority=inc_pr, plan_name=f"only_{partner_inc_sid}")
            probes[f"joint_{partner_inc_sid}_and_{sid}"] = (prac_prog, t_prac_exp)
            probes[f"incubated_{partner_inc_sid}_only"] = (inc_prog, inc_exp)
            syn = compute_2x2_supermodular_synergy_v15(
                b_exp, inc_exp, on_exp, t_prac_exp,
                skill_a_id=partner_inc_sid,
                skill_b_id=sid,
                target_cells=task["target_cells"],
            )
            card["partner_2x2_synergy_with_incubated"] = syn
            synergy_2x2_logs.append(dict(round=r, **syn))

        cur_ckpt = use_ckpt
        avail_for_replan = sorted(set(arch.available_for_planning()) | {sid})
        cur_prog, cur_exp, cur_conf, rp_rec = llm_replan_program_v15(
            f"s{seed}_bicoskill_r{r}",
            cur_prog,
            b_exp,
            b_cnf,
            avail_for_replan,
            skill_to_slot,
            cur_ckpt,
            cards,
            arch.summary_for_llm(),
            probes,
            p_exp,
            p_conf,
            workers,
            port_offset,
            device,
            sdir,
            strict_myopic_improvement=False,
        )
        arch_status = arch.register_round_outcome(r, sid, task, trial_rule, card, cur_prog, allow_incubation=True)
        milestones[f"r{r}"] = dict(
            ckpt=str(cur_ckpt),
            sha=sha(cur_ckpt),
            skill_to_slot=dict(skill_to_slot),
            program=cur_prog,
            exp_wins=int(cur_exp["wins"]),
            conf_wins=int(cur_conf["wins"]),
            archive_status=arch_status,
            funnel_explore=analyze_stage_funnel_and_frontiers_v15(cur_exp)["overall_funnel"],
        )
        rlogs.append(
            dict(
                round=r,
                skill_id=sid,
                coactivation=co_st,
                phase_a_exp_wins=int(pa_exp["wins"]),
                phase_b_exp_wins=int(pb_exp["wins"]),
                selected_phase=("phase_b" if use_ckpt == ckpt_b else "phase_a"),
                archive_status=arch_status,
                card_recommendation=card["archive_recommendation"],
                active_exp_wins=int(cur_exp["wins"]),
                active_conf_wins=int(cur_conf["wins"]),
                replan=rp_rec,
            )
        )
        print(
            f"[V15 BICOSKILL R{r} s{seed}] sid={sid} status={arch_status} "
            f"exp={cur_exp['wins']}/120 conf={cur_conf['wins']}/120",
            flush=True,
        )

    # Information-Causality Intervention: one-shot `gemini-4-neon-high` plan on SHUFFLED capability cards!
    disc_sids = [sid for sid in cards.keys()]
    shuffled_cards: Dict[str, Any] = {}
    for idx, sid in enumerate(disc_sids):
        donor = cards[disc_sids[(idx + 1) % len(disc_sids)]]
        sc = json.loads(json.dumps(donor))
        sc["skill_id"] = sid
        shuffled_cards[sid] = sc

    shuf_schema = tactical_program_v15_schema(list(skill_to_slot.keys()))
    shuf_prompt = (
        "You are the upper-level tactical orchestrator in BiCoSkill V15.\n"
        "Using `skill_cards` below, output 1 best `TacticalProgramV15` in `candidate_programs`.\n"
        "Output JSON only. No tools, files, commands, or web.\n"
        + json.dumps(
            dict(
                available_skills=sorted(skill_to_slot.keys()),
                baseline_program=k0["k0_program"],
                skill_cards=shuffled_cards,
            ),
            sort_keys=True,
        )
    )
    shuf_ans = ask_llm_v15(f"s{seed}_bicoskill_shuffled_cards", shuf_prompt, shuf_schema, sdir=sdir)
    shuffled_prog = sanitize_program_v15(shuf_ans["candidate_programs"][0])

    # Build clean same-weights 2x2 factorial programs `(00, 10, 01, 11)` on `cur_ckpt` for blind M3 emergence testing!
    k0_base_prog = sanitize_program_v15(k0["k0_program"])
    first_sid = disc_sids[0]
    r1_rule, r1_prio, _r1_task = discovered_rules[first_sid]
    prog_10 = insert_rule_into_program_v15(k0_base_prog, r1_rule, priority=r1_prio, plan_name=f"synergy_10_{first_sid}_only")

    # `prog_01`: final orchestrated program with `first_sid` stripped (keeping ONLY downstream partner skills B!)
    prog_01 = sanitize_program_v15(cur_prog)
    filtered_rules_01 = []
    for r_item in prog_01["tactical_rules"]:
        rem_assigns = [a for a in r_item["assignments"] if a["skill_id"] != first_sid]
        if rem_assigns and any(a["skill_id"] != first_sid for a in r_item["assignments"]):
            if len(rem_assigns) == len(r_item["assignments"]):
                filtered_rules_01.append(r_item)
    if not filtered_rules_01:
        # Fallback: insert round 2 & 3 discovered rules onto k0_base_prog without round 1!
        prog_01 = sanitize_program_v15(k0_base_prog)
        for later_sid in disc_sids[1:]:
            lr, lp, _lt = discovered_rules[later_sid]
            prog_01 = insert_rule_into_program_v15(prog_01, lr, priority=lp)
    else:
        prog_01["tactical_rules"] = filtered_rules_01
    if prog_01["default_fallback"]["skill_id"] == first_sid:
        prog_01["default_fallback"]["skill_id"] = "sk_focus_fire"
    prog_01["plan_name"] = "synergy_01_downstream_partners_only"

    out = dict(
        arm="bicoskill_v15_full",
        seed=seed,
        total_rl_steps=int(k0["k0_steps"]) + extra_steps,
        extra_rl_steps=extra_steps,
        final_ckpt=str(cur_ckpt),
        final_sha=sha(cur_ckpt),
        skill_to_slot=skill_to_slot,
        archetype_by_skill=arch_map,
        program=cur_prog,
        shuffled_cards_program=shuffled_prog,
        synergy_2x2_programs=dict(
            synergy_00_k0_prog=k0_base_prog,
            synergy_10_skillA_only=prog_10,
            synergy_01_partnerB_only=sanitize_program_v15(prog_01),
            synergy_11_joint=cur_prog,
            skill_A_id=first_sid,
            partner_B_ids=disc_sids[1:],
        ),
        milestones=milestones,
        dev_synergy_2x2_logs=synergy_2x2_logs,
        exp_wins=int(cur_exp["wins"]),
        conf_wins=int(cur_conf["wins"]),
        cards=cards,
        archive=arch.summary_for_llm(),
        round_logs=rlogs,
    )
    require(out["total_rl_steps"] == TOTAL_RL_STEPS, f"BiCoSkill budget != {TOTAL_RL_STEPS}")
    save_json(out_p, out)
    print(f"[V15 ARM⑤ BICOSKILL FULL DONE s{seed}] steps={out['total_rl_steps']:,} conf={out['conf_wins']}/120", flush=True)
    return out


def cmd_arm_geneq(seed: int, device: torch.device, workers: int, port_offset: int, root: Path = STUDY_ROOT) -> Dict[str, Any]:
    """Arm ⑥ `GEN-EQ (600K)`: Monolithic `EntityTransformerV41ActorCritic` PPO from identical `20K` reactive BC."""
    sdir = seed_dir(seed, root)
    out_p = sdir / "arm_geneq/state.json"
    if out_p.exists():
        return read(out_p)

    k0 = read(sdir / "k0/state.json")
    gen_bc = Path(k0["gen_bc_ckpt"])
    d0 = read(INIT_D0_JSON)["D0"]
    gdir = sdir / "arm_geneq/ppo_580k"

    vec = DisjointPortLedgerEnv(workers, _next_ledger_dir(sdir, "geneq_580k"), seed * 10000 + 6000, port_slot_offset=port_offset)
    try:
        env = V52AlignedCombatEnv(vec, plan_none(), d0, None, device)
        train_v41_ppo(
            env,
            gdir,
            f"v15_geneq_s{seed}",
            total_env_steps=GEN_PPO_STEPS,
            regime="in_dist",
            seed=seed * 1000 + 777,
            device=device,
            init_ckpt=gen_bc,
            ref_ckpt=gen_bc,
            override_logit_scale=1.0,
            kl_coef_start=0.015,
            kl_end_frac=0.25,
            entropy_coef_start=0.0040,
            entropy_coef_end=0.0006,
            actor_lr=1.8e-4,
            actor_lr_end=3.0e-5,
            critic_lr=5.0e-4,
            critic_lr_end=1.0e-4,
            clip_eps=0.15,
            target_kl=0.025,
            rollout_len=80,
            chunk_len=16,
            ppo_epochs=4,
            num_mini_batch=2,
            warmup_critic_updates=3,
            log_interval_updates=25,
        )
        ledger = vec.counts()
    finally:
        vec.close()

    ppo_steps = int(sum(ledger.values()))
    require(ppo_steps == GEN_PPO_STEPS, f"GEN-EQ PPO steps {ppo_steps} != {GEN_PPO_STEPS}")
    ckpt = gdir / "model_final.pt"
    out = dict(
        arm="gen_eq_600k",
        seed=seed,
        demo_steps=K0_DEMO_STEPS,
        ppo_steps=ppo_steps,
        total_rl_steps=K0_DEMO_STEPS + ppo_steps,
        final_ckpt=str(ckpt),
        final_sha=sha(ckpt),
        ledger=ledger,
    )
    require(out["total_rl_steps"] == TOTAL_RL_STEPS, f"GEN-EQ total != {TOTAL_RL_STEPS}")
    save_json(out_p, out)
    print(f"[V15 ARM⑥ GEN-EQ DONE s{seed}] steps={out['total_rl_steps']:,}", flush=True)
    return out


def seal_seed_v15(seed: int, root: Path = STUDY_ROOT) -> Dict[str, Any]:
    sdir = seed_dir(seed, root)
    lock_p = sdir / "test_lock.json"
    if lock_p.exists():
        return read(lock_p)

    k0 = read(sdir / "k0/state.json")
    a_po = read(sdir / "arm_planonly/state.json")
    a_ex = read(sdir / "arm_explonly/state.json")
    a_de = read(sdir / "arm_decoupled/state.json")
    a_my = read(sdir / "arm_myopic/state.json")
    a_bi = read(sdir / "arm_bicoskill/state.json")
    a_ge = read(sdir / "arm_geneq/state.json")

    for arm_obj in (a_ex, a_de, a_my, a_bi, a_ge):
        require(int(arm_obj["total_rl_steps"]) == TOTAL_RL_STEPS, f"Arm {arm_obj['arm']} RL step mismatch!")

    syn = a_bi["synergy_2x2_programs"]
    ms = a_bi["milestones"]
    plans: Dict[str, Dict[str, Any]] = dict(
        prim_reactive_0rl=dict(kind="v15", policy_ckpt=None, skill_to_slot={}, program=default_k0_primitive_program_v15()),
        k0_reactive_180k=dict(kind="v15", policy_ckpt=k0["k0_ckpt"], skill_to_slot=k0["skill_to_slot"], program=k0["k0_program"]),
        planning_only=dict(kind="v15", policy_ckpt=a_po["final_ckpt"], skill_to_slot=a_po["skill_to_slot"], program=a_po["program"]),
        exploration_only=dict(kind="v15", policy_ckpt=a_ex["final_ckpt"], skill_to_slot=a_ex["skill_to_slot"], program=a_ex["program"]),
        decoupled=dict(kind="v15", policy_ckpt=a_de["final_ckpt"], skill_to_slot=a_de["skill_to_slot"], program=a_de["program"]),
        bicoskill_myopic=dict(kind="v15", policy_ckpt=a_my["final_ckpt"], skill_to_slot=a_my["skill_to_slot"], program=a_my["program"]),
        bicoskill_v15_full=dict(kind="v15", policy_ckpt=a_bi["final_ckpt"], skill_to_slot=a_bi["skill_to_slot"], program=a_bi["program"]),
        gen_eq_600k=dict(kind="v41_gen", policy_ckpt=a_ge["final_ckpt"]),
        # Milestone progression for held-out M1 4-Stage Reachability Funnel!
        bicoskill_r1=dict(kind="v15", policy_ckpt=ms["r1"]["ckpt"], skill_to_slot=ms["r1"]["skill_to_slot"], program=ms["r1"]["program"]),
        bicoskill_r2=dict(kind="v15", policy_ckpt=ms["r2"]["ckpt"], skill_to_slot=ms["r2"]["skill_to_slot"], program=ms["r2"]["program"]),
        # Same-weights 2x2 factorial & shuffled-card causality probes (M3 & M4)!
        synergy_00_k0_prog=dict(kind="v15", policy_ckpt=a_bi["final_ckpt"], skill_to_slot=a_bi["skill_to_slot"], program=syn["synergy_00_k0_prog"]),
        synergy_10_skillA_only=dict(kind="v15", policy_ckpt=a_bi["final_ckpt"], skill_to_slot=a_bi["skill_to_slot"], program=syn["synergy_10_skillA_only"]),
        synergy_01_partnerB_only=dict(kind="v15", policy_ckpt=a_bi["final_ckpt"], skill_to_slot=a_bi["skill_to_slot"], program=syn["synergy_01_partnerB_only"]),
        synergy_11_joint=dict(kind="v15", policy_ckpt=a_bi["final_ckpt"], skill_to_slot=a_bi["skill_to_slot"], program=syn["synergy_11_joint"]),
        bicoskill_shuffled_cards=dict(kind="v15", policy_ckpt=a_bi["final_ckpt"], skill_to_slot=a_bi["skill_to_slot"], program=a_bi["shuffled_cards_program"]),
    )

    seen: Dict[str, str] = {}
    src_map: Dict[str, str] = {}
    for k in sorted(plans.keys()):
        sg = digest(plans[k])
        src_map[k] = seen.setdefault(sg, k)

    lock_obj = dict(
        seed=seed,
        model=MODEL,
        rl_budget_exact=TOTAL_RL_STEPS,
        plans=plans,
        src_map=src_map,
        unique_labels=sorted(set(src_map.values())),
        panels=read(root / "protocol.json")["panels"],
    )
    save_json(lock_p, lock_obj)
    print(f"[V15 SEAL s{seed}] Locked {len(plans)} plans ({len(lock_obj['unique_labels'])} unique) -> {lock_p}", flush=True)
    return lock_obj


def cmd_eval_panel(
    seed: int,
    panel_key: str,
    device: torch.device,
    workers: int,
    port_offset: int,
    root: Path = STUDY_ROOT,
) -> None:
    lock = seal_seed_v15(seed, root)
    sdir = seed_dir(seed, root)
    lock_sha = sha(sdir / "test_lock.json")
    panel = load_panel_v15(panel_key, root)
    pout = sdir / "blind" / panel_key
    pout.mkdir(parents=True, exist_ok=True)

    # On OOD/6v6 panels we evaluate the 8 main methods; on in_dist_300 & hard_dispersed_150 we evaluate ALL unique plans (including M1/M3/M4 probes)!
    if panel_key in ("blind_in_dist_300", "blind_hard_dispersed_150"):
        target_keys = list(lock["plans"].keys())
    else:
        target_keys = [
            "prim_reactive_0rl",
            "k0_reactive_180k",
            "planning_only",
            "exploration_only",
            "decoupled",
            "bicoskill_myopic",
            "bicoskill_v15_full",
            "gen_eq_600k",
        ]
    unique_needed = sorted({lock["src_map"][k] for k in target_keys})
    todo = [lbl for lbl in unique_needed if not (pout / f"{lbl}.json").exists()]
    if not todo:
        print(f"[V15 EVAL s{seed} {panel_key}] Already complete.", flush=True)
        return

    is_6v6 = panel_key == "blind_zeroshot_6v6_150"
    if is_6v6:
        require(port_offset == 0, "Run blind_zeroshot_6v6_150 with --port-offset 0 so SubprocSMACVecEnv ports stay disjoint!")
        vec = SubprocSMACVecEnv(n_envs=workers, race="protoss", regime="in_dist", n_units=6, base_seed=seed * 10000 + 8600)
    else:
        vec = DisjointPortLedgerEnv(
            workers,
            _next_ledger_dir(sdir, f"blind_{panel_key}"),
            seed * 10000 + 8000 + abs(hash(panel_key)) % 500,
            port_slot_offset=port_offset,
        )

    try:
        for lbl in todo:
            spec = lock["plans"][lbl]
            if spec["kind"] == "v41_gen":
                bb = load_v41_model(Path(spec["policy_ckpt"]), device)[0].eval()
                coord = ContextSkillCoordinatorV71(bb, {}, [], vec.n_envs, device, race="protoss", history_mode="inherit")
                d = (
                    vec.evaluate_panel(panel, coord, column="test_eval")
                    if not is_6v6
                    else vec.evaluate_panel(panel, coord, deterministic=True, strict_restart=True)
                )
                assert_paired(d, d)
            else:
                ckpt = Path(spec["policy_ckpt"]) if spec["policy_ckpt"] else None
                d = eval_v15_program(
                    vec,
                    panel,
                    spec["program"],
                    spec["skill_to_slot"],
                    ckpt,
                    column="test_eval",
                    device=device,
                    is_ledger=not is_6v6,
                    record_step_digest=False,
                )
            d["lock_sha256"] = lock_sha
            save_json(pout / f"{lbl}.json", d)
            print(f"[V15 BLIND s{seed} {panel_key}] {lbl:25s}: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
    finally:
        vec.close()


def cmd_report(seeds: Sequence[int], root: Path = STUDY_ROOT) -> Dict[str, Any]:
    for f, h in FROZEN.items():
        require(sha(f) == h, f"Frozen file drifted: {f}")

    main_methods = [
        ("prim_reactive_0rl", "Reactive Primitives (0 RL)"),
        ("k0_reactive_180k", "Shared Reactive K0 (180K)"),
        ("planning_only", "① Planning-Only (Frozen K0 + LLM)"),
        ("exploration_only", "② Exploration-Only (600K, No LLM)"),
        ("decoupled", "③ Decoupled (600K Open-Loop + LLM)"),
        ("bicoskill_myopic", "④ BiCoSkill-Myopic (600K, Greedy WR Gate)"),
        ("bicoskill_v15_full", "⑤ BiCoSkill V15 Full (600K, Funnel + Incubation)"),
        ("gen_eq_600k", "⑥ GEN-EQ (600K Monolithic Entity-PPO)"),
    ]

    per_seed_data: Dict[int, Dict[str, Any]] = {}
    for s in seeds:
        sdir = seed_dir(s, root)
        lock = read(sdir / "test_lock.json")
        smap = lock["src_map"]
        bdir = sdir / "blind"

        p_evals: Dict[str, Dict[str, Any]] = {}
        for pk in BLIND_PANELS:
            p_evals[pk] = {}
            keys_here = list(lock["plans"].keys()) if pk in ("blind_in_dist_300", "blind_hard_dispersed_150") else [m[0] for m in main_methods]
            ref_ev = None
            for k in keys_here:
                ev = read(bdir / pk / f"{smap[k]}.json")
                if ref_ev is None:
                    ref_ev = ev
                else:
                    assert_paired(ref_ev, ev)
                p_evals[pk][k] = ev
        per_seed_data[s] = dict(lock=lock, evals=p_evals, bico_state=read(sdir / "arm_bicoskill/state.json"), myo_state=read(sdir / "arm_myopic/state.json"))

    # Load optional official external MARL baselines on sealed panels if evaluated!
    ext_dir = root / "official_baselines"
    official_rows: Dict[str, Dict[str, Any]] = {}
    if ext_dir.exists():
        for ob_name, ob_label in (
            ("official_qmix_1m", "Official QMIX (1.0M)"),
            ("official_mappo_1m", "Official MAPPO (1.0M)"),
            ("official_dmawm_405k", "Official DMAWM (405K)"),
        ):
            row_ob: Dict[str, Any] = {"label": ob_label, "panels": {}}
            for pk in BLIND_PANELS:
                fp = ext_dir / f"{pk}__{ob_name}.json"
                if fp.exists():
                    ev = read(fp)
                    # Verify strict initial_state_hash pairing against seed_0!
                    s0 = seeds[0]
                    assert_paired(per_seed_data[s0]["evals"][pk]["bicoskill_v15_full"], ev)
                    row_ob["panels"][pk] = dict(wins=int(ev["wins"]), n=int(ev["n"]), wr_pct=round(100.0 * int(ev["wins"]) / int(ev["n"]), 2))
            if row_ob["panels"]:
                official_rows[ob_name] = row_ob

    # Aggregate main table across seeds
    agg_table: Dict[str, Any] = {}
    for mk, mlabel in main_methods:
        agg_table[mk] = dict(label=mlabel, panels={})
        for pk in BLIND_PANELS:
            w_list = [int(per_seed_data[s]["evals"][pk][mk]["wins"]) for s in seeds]
            n_ep = int(per_seed_data[seeds[0]]["evals"][pk][mk]["n"])
            wr_list = [100.0 * w / n_ep for w in w_list]
            agg_table[mk]["panels"][pk] = dict(
                per_seed_wins={str(s): w for s, w in zip(seeds, w_list)},
                total_wins=int(sum(w_list)),
                total_n=int(n_ep * len(seeds)),
                mean_wr_pct=round(float(np.mean(wr_list)), 2),
                std_wr_pct=round(float(np.std(wr_list, ddof=0)), 2),
            )

    # Pooled exact paired McNemar + Holm across primary ablation comparisons on `blind_in_dist_300` & `blind_hard_dispersed_150`
    primary_comps: Dict[str, Any] = {}
    for pk in ("blind_in_dist_300", "blind_hard_dispersed_150"):
        bico_out = [o for s in seeds for o in per_seed_data[s]["evals"][pk]["bicoskill_v15_full"]["outcomes"]]
        raw_ps: Dict[str, float] = {}
        comp_rows: Dict[str, Any] = {}
        for ctrl in ("planning_only", "exploration_only", "decoupled", "bicoskill_myopic", "gen_eq_600k", "bicoskill_shuffled_cards"):
            c_out = [o for s in seeds for o in per_seed_data[s]["evals"][pk][ctrl]["outcomes"]]
            st_c = compare(bico_out, c_out)
            comp_rows[ctrl] = st_c
            if ctrl in ("planning_only", "exploration_only", "decoupled", "bicoskill_myopic"):
                raw_ps[ctrl] = float(st_c["p"])
        adj = holm(raw_ps)
        for k, pv in adj.items():
            comp_rows[k]["p_holm"] = pv
        primary_comps[pk] = comp_rows

    # M1: Held-out 4-Stage Reachability Funnel progression (`K0 -> R1 -> R2 -> R3`)
    m1_funnel: Dict[str, Any] = {}
    for pk in ("blind_in_dist_300", "blind_hard_dispersed_150"):
        m1_funnel[pk] = {}
        for stg_k, stg_lbl in (
            ("k0_reactive_180k", "K0 (180K Reactive)"),
            ("bicoskill_r1", "K1 (Round 1)"),
            ("bicoskill_r2", "K2 (Round 2)"),
            ("bicoskill_v15_full", "K3 (Round 3 Full)"),
        ):
            f_list = [analyze_stage_funnel_and_frontiers_v15(per_seed_data[s]["evals"][pk][stg_k])["overall_funnel"] for s in seeds]
            m1_funnel[pk][stg_k] = dict(
                label=stg_lbl,
                F1_pct=round(100.0 * float(np.mean([f["F1_cohesive_contact"] for f in f_list])), 2),
                F2_pct=round(100.0 * float(np.mean([f["F2_sync_volley"] for f in f_list])), 2),
                F3_pct=round(100.0 * float(np.mean([f["F3_mid_positive_trade"] for f in f_list])), 2),
                F4_win_pct=round(100.0 * float(np.mean([f["F4_win"] for f in f_list])), 2),
            )

    # M3: Held-out Same-Weights 2x2 Supermodular Synergy Matrix
    m3_synergy: Dict[str, Any] = {}
    for pk in ("blind_in_dist_300", "blind_hard_dispersed_150"):
        per_s_syn = []
        for s in seeds:
            evs = per_seed_data[s]["evals"][pk]
            b_st = per_seed_data[s]["bico_state"]
            syn_s = compute_2x2_supermodular_synergy_v15(
                evs["synergy_00_k0_prog"],
                evs["synergy_10_skillA_only"],
                evs["synergy_01_partnerB_only"],
                evs["synergy_11_joint"],
                skill_a_id=b_st["synergy_2x2_programs"]["skill_A_id"],
                skill_b_id="+".join(b_st["synergy_2x2_programs"]["partner_B_ids"]),
            )
            per_s_syn.append(dict(seed=s, **syn_s["full_panel"]))
        m3_synergy[pk] = dict(
            per_seed=per_s_syn,
            mean_wr_00=round(float(np.mean([x["wr_00_pct"] for x in per_s_syn])), 2),
            mean_wr_10=round(float(np.mean([x["wr_10_pct"] for x in per_s_syn])), 2),
            mean_wr_01=round(float(np.mean([x["wr_01_pct"] for x in per_s_syn])), 2),
            mean_wr_11=round(float(np.mean([x["wr_11_pct"] for x in per_s_syn])), 2),
            mean_marginal_A_alone_pp=round(float(np.mean([x["marginal_A_alone_pp"] for x in per_s_syn])), 2),
            mean_marginal_A_with_B_pp=round(float(np.mean([x["marginal_A_with_B_pp"] for x in per_s_syn])), 2),
            mean_supermodular_interaction_pp=round(float(np.mean([x["supermodular_interaction_pp"] for x in per_s_syn])), 2),
        )

    summary = dict(
        study="BiCoSkill_V15",
        seeds=list(seeds),
        rl_budget_exact=TOTAL_RL_STEPS,
        model=MODEL,
        main_table=agg_table,
        official_baselines=official_rows,
        paired_comparisons=primary_comps,
        m1_reachability_funnel=m1_funnel,
        m3_same_weights_2x2_synergy=m3_synergy,
        per_seed_archives={
            str(s): dict(
                bicoskill_archive=per_seed_data[s]["bico_state"]["archive"],
                bicoskill_rounds=per_seed_data[s]["bico_state"]["round_logs"],
                myopic_rounds=per_seed_data[s]["myo_state"]["round_logs"],
            )
            for s in seeds
        },
    )
    save_json(root / "v15_results.json", summary)

    # Render Markdown Report
    md: List[str] = [
        f"# BiCoSkill V15 实验与双向协同涌现审计报告（Seeds: {', '.join(str(s) for s in seeds)}）\n",
        f"- **严格等预算原生环境步**：`{TOTAL_RL_STEPS:,}` 步（共享反应式起点 `K0 = 180,000` 步：`20,000` 反应式 BC + `160,000` 反应式 PPO，不含开局集结/孤立接应/受压掩护；演化期 `3 × 140,000 = 420,000` 步）。",
        f"- **顶层规划与技能合成模型**：`{MODEL}`（严格零工具隔离沙箱审计调用）。",
        f"- **零单体主干约束**：所有技能组 `backbone_agent_steps == 0`，共享无技能污染循环感知主干（`CleanTrunkMultiSkillPolicyV15`）+ 独立双头技能模块。\n",
        "## 一、五面板密封盲测主表（确定性策略，`assert_paired` 初态哈希 100% 配对）\n",
        "| 方法 | RL 预算 | `blind_in_dist_300` | `blind_hard_dispersed_150` | `blind_ood_roster_150` | `blind_ood_surrounded_150` | `blind_zeroshot_6v6_150` |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    b_map = {
        "prim_reactive_0rl": "0",
        "k0_reactive_180k": "180K",
        "planning_only": "180K (+0)",
        "exploration_only": "600K",
        "decoupled": "600K",
        "bicoskill_myopic": "600K",
        "bicoskill_v15_full": "**600K**",
        "gen_eq_600k": "600K",
    }

    def _fmt_cell(d: Dict[str, Any]) -> str:
        if len(seeds) == 1:
            return f"{d['total_wins']}/{d['total_n']} ({d['mean_wr_pct']:.1f}%)"
        return f"{d['mean_wr_pct']:.1f}±{d['std_wr_pct']:.1f}% ({d['total_wins']}/{d['total_n']})"

    for mk, mlabel in main_methods:
        ps = agg_table[mk]["panels"]
        bold = "**" if mk == "bicoskill_v15_full" else ""
        md.append(
            f"| {bold}{mlabel}{bold} | {b_map[mk]} | "
            + " | ".join(f"{bold}{_fmt_cell(ps[pk])}{bold}" for pk in BLIND_PANELS)
            + " |"
        )
    for ob_k, ob_row in official_rows.items():
        ps = ob_row["panels"]
        b_str = "405K" if "405k" in ob_k else "1.0M"
        cells_str = []
        for pk in BLIND_PANELS:
            if pk in ps:
                cells_str.append(f"{ps[pk]['wins']}/{ps[pk]['n']} ({ps[pk]['wr_pct']:.1f}%)")
            else:
                cells_str.append("—")
        md.append(f"| {ob_row['label']} | {b_str} | " + " | ".join(cells_str) + " |")

    md.append("\n## 二、核心消融与因果干预配对检验（`⑤ BiCoSkill V15 Full` vs 对照组）\n")
    md.append("| 面板 | 对照方法 | 净胜局差 | 胜率净增 (pp) | 救回 / 丢掉 | 双侧精确 McNemar `p` | Holm 校正 `p` |")
    md.append("|---|---|---:|---:|---:|---:|---:|")
    for pk in ("blind_in_dist_300", "blind_hard_dispersed_150"):
        for ctrl, clbl in (
            ("planning_only", "① Planning-Only"),
            ("exploration_only", "② Exploration-Only"),
            ("decoupled", "③ Decoupled (Open-Loop)"),
            ("bicoskill_myopic", "④ BiCoSkill-Myopic (无孵化/无败局漏斗)"),
            ("bicoskill_shuffled_cards", "Shuffled Cards (打乱能力卡干预)"),
            ("gen_eq_600k", "⑥ GEN-EQ (600K 单体 PPO)"),
        ):
            c = primary_comps[pk][ctrl]
            ph = f"{c['p_holm']:.4g}" if "p_holm" in c else "—"
            md.append(
                f"| `{pk}` | {clbl} | {c['net']:+d} | {c['pp']:+.2f} pp | {c['saved']} / {c['lost']} | {c['p']:.4g} | {ph} |"
            )

    md.append("\n## 三、机制一（M1）：底层技能逐轮解锁复杂态势边界（密封盲测 4 阶段漏斗演化）\n")
    md.append("| 盲测面板 | 演化阶段 | `F1` 齐整接敌率 | `F2` 多枪线齐射机会率 | `F3` 中期存活正交换率 | `F4` 终局胜率 |")
    md.append("|---|---|---:|---:|---:|---:|")
    for pk in ("blind_in_dist_300", "blind_hard_dispersed_150"):
        for sk in ("k0_reactive_180k", "bicoskill_r1", "bicoskill_r2", "bicoskill_v15_full"):
            r = m1_funnel[pk][sk]
            md.append(f"| `{pk}` | {r['label']} | {r['F1_pct']:.1f}% | {r['F2_pct']:.1f}% | {r['F3_pct']:.1f}% | **{r['F4_win_pct']:.1f}%** |")

    md.append("\n## 四、机制二与三（M2 & M3）：同权重 `2×2` 搭档技能超模涌现矩阵（Same-Weights Supermodular Synergy）\n")
    md.append("| 盲测面板 | `W00` (仅 K0 规则) | `W10` (仅前置技能 A) | `W01` (仅后继搭档 B) | `W11` (A+B 协同部署) | A 单独边际增益 | A 在搭档 B 下边际增益 | 超模交互涌现项 `Delta_int` |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for pk in ("blind_in_dist_300", "blind_hard_dispersed_150"):
        s2 = m3_synergy[pk]
        md.append(
            f"| `{pk}` | {s2['mean_wr_00']:.1f}% | {s2['mean_wr_10']:.1f}% | {s2['mean_wr_01']:.1f}% | "
            f"**{s2['mean_wr_11']:.1f}%** | {s2['mean_marginal_A_alone_pp']:+.2f} pp | "
            f"**{s2['mean_marginal_A_with_B_pp']:+.2f} pp** | **{s2['mean_supermodular_interaction_pp']:+.2f} pp** |"
        )

    (root / "V15_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[V15 REPORT GENERATED] -> {root / 'V15_REPORT.md'}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="BiCoSkill V15 Experiment Runner")
    ap.add_argument(
        "cmd",
        choices=[
            "preflight",
            "build_k0",
            "arm_planonly",
            "arm_explonly",
            "arm_decoupled",
            "arm_myopic",
            "arm_bicoskill",
            "arm_geneq",
            "seal_seed",
            "eval_panel",
            "report",
        ],
    )
    ap.add_argument("--seed", type=int, default=8100)
    ap.add_argument("--seeds", type=str, default="8100")
    ap.add_argument("--panel", type=str, default="blind_in_dist_300")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--port-offset", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(1)
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)

    if args.cmd == "preflight":
        preflight_v15()
    elif args.cmd == "build_k0":
        cmd_build_k0(args.seed, dev, args.workers, args.port_offset)
    elif args.cmd == "arm_planonly":
        cmd_arm_planonly(args.seed, dev, args.workers, args.port_offset)
    elif args.cmd == "arm_explonly":
        cmd_arm_explonly(args.seed, dev, args.workers, args.port_offset)
    elif args.cmd == "arm_decoupled":
        cmd_arm_decoupled(args.seed, dev, args.workers, args.port_offset)
    elif args.cmd == "arm_myopic":
        cmd_arm_myopic(args.seed, dev, args.workers, args.port_offset)
    elif args.cmd == "arm_bicoskill":
        cmd_arm_bicoskill(args.seed, dev, args.workers, args.port_offset)
    elif args.cmd == "arm_geneq":
        cmd_arm_geneq(args.seed, dev, args.workers, args.port_offset)
    elif args.cmd == "seal_seed":
        seal_seed_v15(args.seed)
    elif args.cmd == "eval_panel":
        cmd_eval_panel(args.seed, args.panel, dev, args.workers, args.port_offset)
    elif args.cmd == "report":
        seed_list = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
        cmd_report(seed_list)


if __name__ == "__main__":
    main()
