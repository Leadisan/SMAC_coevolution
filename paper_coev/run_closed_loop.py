"""End-to-end equal-budget (240K/400K env steps) closed-loop verification of BiCoSkill on standard SMACv2.

Runs strictly isolated on GPU 1 inside paper_coev/ with zero writes to root disk,
immune to stdout pipe disconnects (tee to run.log), and 100% checkpoint-resumable.

Compares 4 equal-budget arms on official SMACv2 (ZERO private handcrafted rules):
  1. LLM-Only (0 RL steps): textbook local-obs tactical prior.
  2. Scratch MAPPO (B steps): tabula-rasa CTDE GRU MAPPO (reproduces DMAWM Table 1 sample bottleneck).
  3. Eureka-Prior One-Way (B steps = demo + single-policy RL): same LLM-Prior BC init + LLM property reward,
     NO skill archive, NO Capability Card upward feedback, NO upper-level planner revision.
  4. BiCoSkill 2-Round Bidirectional Co-Evolution (B steps = demo + S0 + S1 + S2 + S3 EXACT):
     - Round 0: LLM-Prior BC init -> RL S0_base -> dev evaluation -> Downward Diagnosis #1
     - Round 1: Contract skill S1 + Mandatory Free-Exploration skill S2 -> QD Archive ->
                Equal-Token Grounded vs Stale Cards -> P1_grounded vs P1_stale -> Downward Diagnosis #2 (shift!)
     - Round 2: Shifted-Contract skill S3 -> Final K2 -> P2_grounded vs P2_stale + 2x2 Causal Cross-Eval.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import torch

from .config import PKG_ROOT, configure_runtime

configure_runtime()

from .networks import HierarchicalSkillRunner, LLMOnlyPolicyRunner, RecurrentCTDEActorCritic, SinglePolicyRunner
from .ppo_trainer import collect_and_distill_llm_prior, train_mappo_skill
from .qd_archive import BehaviorGridArchive
from .upper_planner import (
    build_p0_default_planner,
    export_llm_prompt_bundle,
    synthesize_exploration_contracts,
    synthesize_grounded_planner,
    synthesize_stale_planner,
)
from .vec_env import SubprocSMACVecEnv, exact_mcnemar, generate_frozen_panel


class _SafeTee:
    """Write logs to run.log and stdout while safely ignoring BrokenPipeError on detached stdout."""

    def __init__(self, log_path: Path):
        self._orig = sys.stdout
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(log_path, "a", encoding="utf-8", buffering=1)

    def write(self, s: str) -> int:
        try:
            self._f.write(s)
        except Exception:
            pass
        try:
            self._orig.write(s)
        except BrokenPipeError:
            pass
        except Exception:
            pass
        return len(s)

    def flush(self) -> None:
        try:
            self._f.flush()
        except Exception:
            pass
        try:
            self._orig.flush()
        except Exception:
            pass

    def close(self) -> None:
        try:
            self._f.close()
        except Exception:
            pass


def _save_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _eval_cached(
    vec: SubprocSMACVecEnv,
    panel: Dict[str, Any],
    runner: Any,
    cache_path: Path,
    label: str,
) -> Dict[str, Any]:
    if cache_path.exists():
        res = _load_json(cache_path)
        if res.get("panel_sha256") == panel.get("sha256") and res.get("n") == panel.get("n_episodes"):
            print(f"[CACHE] {label}: {res['wins']}/{res['n']} ({res['win_rate']*100:.1f}%)", flush=True)
            return res
    t0 = time.time()
    res = vec.evaluate_panel(panel, runner, deterministic=True)
    _save_json(cache_path, res)
    print(
        f"[EVAL] {label}: {res['wins']}/{res['n']} ({res['win_rate']*100:.1f}%, "
        f"CI {res['ci95'][0]*100:.1f}-{res['ci95'][1]*100:.1f}%) "
        f"ret={res['mean_return']:.2f} bd={res['bd_mean']} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return res


def _train_cached(
    vec: SubprocSMACVecEnv,
    save_dir: Path,
    skill_name: str,
    total_env_steps: int,
    **kwargs,
) -> Dict[str, Any]:
    ckpt_path = save_dir / "model_final.pt"
    log_path = save_dir / "train_log.json"
    if ckpt_path.exists() and log_path.exists():
        log = _load_json(log_path)
        if int(log.get("meta", {}).get("env_steps_trained", 0)) >= total_env_steps - 1024:
            print(f"[CACHE] Trained skill {skill_name} already exists ({ckpt_path})", flush=True)
            return dict(ckpt_path=str(ckpt_path), meta=log["meta"], history=log["history"])
    return train_mappo_skill(
        vec_env=vec,
        arch=globals().get("_TRAIN_ARCH", "entity"),
        save_dir=save_dir,
        skill_name=skill_name,
        total_env_steps=total_env_steps,
        **kwargs,
    )


def _fmt_pct(wr: float) -> str:
    return f"{wr*100:.1f}%"


def _fmt_ci(ci: List[float]) -> str:
    return f"{ci[0]*100:.1f}–{ci[1]*100:.1f}%"


def _fmt_mc(a_out: List[int], b_out: List[int]) -> str:
    mc = exact_mcnemar(a_out, b_out)
    sign = "+" if mc["net"] >= 0 else ""
    return f"+{mc['saved']}/−{mc['lost']} ({sign}{mc['net']}, p={mc['p_value']:.4f})"


def write_verification_report(run_dir: Path, summary: Dict[str, Any]) -> Path:
    """Generate a thorough, honest, publication-grade Markdown verification report."""
    ev_in = summary["evals"]["test_in_dist"]
    ev_sp = summary["evals"]["test_ood_spawn"]
    ev_ro = summary["evals"]["test_ood_roster"]
    ev_dev = summary["evals"]["dev_panel"]
    b = summary["budgets"]

    llm_in = ev_in["llm_only"]["outcomes"]
    mappo_in = ev_in["mappo_scratch"]["outcomes"]
    eureka_in = ev_in["eureka_prior"]["outcomes"]

    lines: List[str] = []
    lines.append(f"# BiCoSkill Closed-Loop Verification Report (`{summary['race']}` 5v5, `{b['total_budget']:,}` Real Env Steps)")
    lines.append("")
    lines.append(f"- **Run directory**: `{run_dir}`")
    lines.append(f"- **Environment**: Official SMACv2 `{summary['map_name']}` (5v5, `difficulty=7`, `obs_own_pos=True`, `use_unit_ranges=True`, `step_mul=8`)")
    lines.append(f"- **Fairness / Information Boundary**: ZERO private handcrafted skills (`G`, `BEST_Z_EXPERT`, `zerg_fm.so` NOT used); LLM-Prior BC uses ONLY the transparent 30-line `LLM-Only` local-obs heuristic (`{b['demo_steps']:,}` real demo steps strictly deducted from the `{b['total_budget']:,}` budget!); decentralized local-obs GRU actors; upper planner reads strictly public allied local obs (`state` NEVER read at execution time).")
    lines.append(f"- **Equal-Budget Accounting**: Scratch MAPPO = `{b['mappo_scratch']:,}` steps; Eureka-Prior One-Way = `{b['demo_steps']:,} + {b['eureka_rl']:,} = {b['eureka_total']:,}` steps; BiCoSkill Full 2-Round = `{b['demo_steps']:,} + S0({b['s0']:,}) + S1({b['s1']:,}) + S2({b['s2']:,}) + S3({b['s3']:,}) = {b['bicoskill_total']:,}` steps.")
    lines.append(f"- **Training Seed**: `{summary['seed']}` (single-seed closed-loop verification; multi-seed replication `3–5 seeds` planned for camera-ready tables).")
    lines.append(f"- **Wall-Clock Time**: `{summary['elapsed_min']:.1f} min` on `{summary['n_envs']}` persistent warm-reset SC2 workers + 1 × RTX 4090.")
    lines.append("")

    # Table 1: Main Same-Environment Performance
    lines.append("## 1. Main Same-Environment Comparison (`test_in_dist`, 160 Unseen Paired Episodes)")
    lines.append("")
    lines.append("| Method | Total Real Env Steps | Unseen `test_in_dist` Win Rate (95% CI) | Mean Return | Paired vs `LLM-Only` | Paired vs `Eureka-Prior` |")
    lines.append("|---|---:|---:|---:|---|---|")
    main_rows = [
        ("LLM-Only (Zero-RL Textbook Prior)", 0, "llm_only"),
        ("LLM-Prior BC Init (Distilled Prior, Pre-RL)", b["demo_steps"], "llm_prior_bc"),
        ("Scratch MAPPO (Tabula-Rasa CTDE GRU)", b["mappo_scratch"], "mappo_scratch"),
        ("Eureka-Prior One-Way (Same Prior + LLM Reward, No Archive/Planner)", b["eureka_total"], "eureka_prior"),
        ("BiCoSkill Round 0 `(P0, K0)`", b["demo_steps"] + b["s0"], "r0_p0_k0"),
        ("BiCoSkill Round 1 `(P1_grounded, K1)`", b["demo_steps"] + b["s0"] + b["s1"] + b["s2"], "r1_p1g_k1"),
        ("**BiCoSkill Round 2 `(P2_grounded, K2)`**", b["bicoskill_total"], "r2_p2g_k2"),
    ]
    for name, steps, key in main_rows:
        r = ev_in[key]
        vs_llm = "—" if key == "llm_only" else _fmt_mc(llm_in, r["outcomes"])
        vs_eur = "—" if key == "eureka_prior" else _fmt_mc(eureka_in, r["outcomes"])
        lines.append(
            f"| {name} | {steps:,} | {r['wins']}/{r['n']} **{_fmt_pct(r['win_rate'])}** ({_fmt_ci(r['ci95'])}) | {r['mean_return']:.2f} | {vs_llm} | {vs_eur} |"
        )
    lines.append("")
    lines.append(
        f"> **Paired vs Scratch MAPPO (`{ev_in['mappo_scratch']['wins']}/{ev_in['mappo_scratch']['n']} = {_fmt_pct(ev_in['mappo_scratch']['win_rate'])}`)**: "
        f"BiCoSkill Round 2 vs Scratch MAPPO = `{_fmt_mc(mappo_in, ev_in['r2_p2g_k2']['outcomes'])}`."
    )
    lines.append("> **Published Reference Context (DMAWM, ICML 2026 Table 1, `10gen_protoss` 5v5, 400K real env steps)**: MAPPO `16.9%`, QMIX `19.0%`, DMAWM `77.0±5.8%`; COMPASS EPO `57±8%`. Direct cross-paper claims require running official QMIX/R3DM/DMAWM codebases in this exact harness.")
    lines.append("")

    # Table 2: 2x2 Causal Cross-Evaluation
    lines.append("## 2. Bidirectional Causality: 2×2 Cross-Evaluation on Unseen `test_in_dist`")
    lines.append("")
    c00 = ev_in["r0_p0_k0"]
    c01 = ev_in["x2x2_p0_k2"]
    c10 = ev_in["x2x2_p2g_k0"]
    c11 = ev_in["r2_p2g_k2"]
    lines.append("| Planner \\ Skill Library | `K0` (Round-0 Base Skill) | `K2` (Co-Evolved 4-Skill Library) | Skill-Library Effect (`K2 - K0`) |")
    lines.append("|---|---|---|---|")
    lines.append(
        f"| **`P0` (No Conditional Routing)** | {c00['wins']}/{c00['n']} ({_fmt_pct(c00['win_rate'])}) | {c01['wins']}/{c01['n']} ({_fmt_pct(c01['win_rate'])}) | {_fmt_mc(c00['outcomes'], c01['outcomes'])} |"
    )
    lines.append(
        f"| **`P2_grounded` (Card-Grounded Planner)** | {c10['wins']}/{c10['n']} ({_fmt_pct(c10['win_rate'])}) | {c11['wins']}/{c11['n']} (**{_fmt_pct(c11['win_rate'])}**) | {_fmt_mc(c10['outcomes'], c11['outcomes'])} |"
    )
    lines.append(
        f"| **Planner Effect (`P2_grounded - P0`)** | {_fmt_mc(c00['outcomes'], c10['outcomes'])} | {_fmt_mc(c01['outcomes'], c11['outcomes'])} | Total `(P2g,K2)-(P0,K0)`: {_fmt_mc(c00['outcomes'], c11['outcomes'])} |"
    )
    lines.append("")

    # Table 3: Equal-Token Upward Capability Feedback Ablation
    lines.append("## 3. Upward Feedback Ablation (`Lower -> Upper`): Equal-Token `Grounded` vs `Stale` on Same `K2`")
    lines.append("")
    cmeta = summary["card_parity"]
    lines.append(
        f"- **Round 2 Card Budget Parity**: Grounded = `{cmeta['r2_grounded_chars']}` chars vs Stale = `{cmeta['r2_stale_chars']}` chars (ratio = `{cmeta['r2_ratio']:.2f}`, ZERO K1/K2 empirical leakage in Stale card)."
    )
    lines.append("")
    lines.append("| Evaluation Panel | `P2_stale` on `K2` (No Empirical Feedback) | `P2_grounded` on `K2` (With Capability Card) | Paired `Grounded - Stale` |")
    lines.append("|---|---:|---:|---|")
    for pname, ev_map in [
        ("`dev_panel` (100 eps, selection)", ev_dev),
        ("`test_in_dist` (160 unseen eps)", ev_in),
        ("`test_ood_spawn` (100 surrounded eps)", ev_sp),
        ("`test_ood_roster` (100 `>=2` Colossus eps)", ev_ro),
    ]:
        ps = ev_map["r2_p2s_k2"]
        pg = ev_map["r2_p2g_k2"]
        lines.append(
            f"| {pname} | {ps['wins']}/{ps['n']} ({_fmt_pct(ps['win_rate'])}) | {pg['wins']}/{pg['n']} (**{_fmt_pct(pg['win_rate'])}**) | {_fmt_mc(ps['outcomes'], pg['outcomes'])} |"
        )
    lines.append("")

    # Table 4: OOD / Distribution Shift Generalization
    lines.append("## 4. Distribution-Shift & Structural Generalization (`test_ood_spawn` & `test_ood_roster`)")
    lines.append("")
    lines.append("| Method | `test_ood_spawn` (`surrounded`, 100 eps) | vs `Eureka-Prior` | `test_ood_roster` (`>=2 Colossus`, 100 eps) | vs `LLM-Only` (`ood_roster`) |")
    lines.append("|---|---:|---|---:|---|")
    eur_sp = ev_sp["eureka_prior"]["outcomes"]
    llm_ro = ev_ro["llm_only"]["outcomes"]
    for name, key in [
        ("LLM-Only", "llm_only"),
        ("Scratch MAPPO", "mappo_scratch"),
        ("Eureka-Prior One-Way", "eureka_prior"),
        ("BiCoSkill `P2_stale` on `K2`", "r2_p2s_k2"),
        ("**BiCoSkill `P2_grounded` on `K2`**", "r2_p2g_k2"),
    ]:
        rs = ev_sp[key]
        rr = ev_ro[key]
        vs_s = "—" if key == "eureka_prior" else _fmt_mc(eur_sp, rs["outcomes"])
        vs_r = "—" if key == "llm_only" else _fmt_mc(llm_ro, rr["outcomes"])
        lines.append(
            f"| {name} | {rs['wins']}/{rs['n']} ({_fmt_pct(rs['win_rate'])}) | {vs_s} | {rr['wins']}/{rr['n']} ({_fmt_pct(rr['win_rate'])}) | {vs_r} |"
        )
    lines.append("")

    # Table 5: Multi-Round Downward Shift & QD Diversity
    lines.append("## 5. Multi-Round Downward Exploration Shift (`Upper -> Lower`) & QD Archive Progression")
    lines.append("")
    lines.append("| Round | Archive Size | Occupied Cells (5×5) | QD-Score | Qualified Cov (`>=45%` / `>=60%`) | Best Single Skill (dev) | Oracle Union (dev) | Planner `(P_t, K_t)` (dev) | Mean Pairwise BD L2 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for rtag in ("round0", "round1", "round2"):
        qd = summary["qd_progression"][rtag]
        pdev_key = {"round0": "r0_p0_k0", "round1": "r1_p1g_k1", "round2": "r2_p2g_k2"}[rtag]
        pdev = ev_dev[pdev_key]
        lines.append(
            f"| {rtag} | {qd['n_skills']} | {qd['n_occupied_cells']}/{qd['n_total_cells']} | "
            f"{qd['qd_score']:.3f} | {qd['cov_ge_45']*100:.0f}% / {qd['cov_ge_60']*100:.0f}% | "
            f"{qd['best_skill_wr']*100:.1f}% | {qd['oracle_union_wins']}/100 ({qd['oracle_union_wr']*100:.1f}%) | "
            f"{pdev['wins']}/{pdev['n']} ({_fmt_pct(pdev['win_rate'])}) | {qd['mean_pairwise_bd_l2']:.4f} |"
        )
    lines.append("")
    lines.append("### Diagnosed Residual Shift & Emitted Contracts")
    lines.append("")
    for rk in ("round1_contracts", "round2_contracts"):
        cp = summary["contracts"][rk]
        lines.append(f"- **`{rk}`** (residual before round: `{cp['residual_summary']}`):")
        for c in cp["contracts"]:
            lines.append(
                f"  - `{c['contract_id']}` | curriculum=`{c['curriculum']}` | target=`{c['target_regime']}` | "
                f"free_slot=`{c['is_free_exploration']}` | parent=`{c['parent_skill_id']}` | evidence: `{c['diagnosis_evidence']}`"
            )
    lines.append("")

    # Table 6: Individual Skills Breakdown on dev_panel
    lines.append("## 6. Individual Co-Evolved Skills (`dev_panel` 100 eps)")
    lines.append("")
    lines.append("| Skill | Round | Curriculum | Dev WR | `compact_no_rare` | `compact_with_rare` | `spread_no_rare` | `spread_with_rare` | BD `(spread, focus, move)` |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---|")
    for sid, srec in sorted(summary["skills_dev"].items()):
        br = srec["by_regime"]
        def _cell(k: str) -> str:
            if k not in br:
                return "—"
            return f"{br[k]['wins']}/{br[k]['n']} ({br[k]['win_rate']*100:.0f}%)"
        bd = srec["bd_mean"]
        lines.append(
            f"| `{sid}` | {srec['round_added']} | `{srec['train_meta']['regime']}` | "
            f"{srec['wins']}/{srec['n']} ({srec['quality']*100:.1f}%) | "
            f"{_cell('compact_no_rare')} | {_cell('compact_with_rare')} | {_cell('spread_no_rare')} | {_cell('spread_with_rare')} | "
            f"({bd['engage_spread']:.2f}, {bd['focus_conc']:.2f}, {bd['move_ratio']:.2f}) |"
        )
    lines.append("")

    # Table 7: Synthesized Planner Rules
    lines.append("## 7. Synthesized Round-2 Grounded Planner (`P2_grounded`, JSON-Pointer Verified)")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(summary["planners"]["P2_grounded"], indent=2))
    lines.append("```")
    lines.append("")

    out_path = run_dir / "VERIFICATION_REPORT.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def run_closed_loop(
    race: str = "protoss",
    n_envs: int = 12,
    total_budget: int = 240000,
    seed: int = 101,
    run_name: str = "protoss_240k_s101",
    arch: str = "entity",
) -> Path:
    global _TRAIN_ARCH
    _TRAIN_ARCH = arch
    t_start = time.time()
    run_dir = PKG_ROOT / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    tee = _SafeTee(run_dir / "run.log")
    sys.stdout = tee  # type: ignore[assignment]

    panels_dir = run_dir / "panels"
    eval_dir = run_dir / "evals"
    cards_dir = run_dir / "cards"
    bundles_dir = run_dir / "prompt_bundles"

    print(
        f"=== BiCoSkill Closed-Loop Verification ({race} 5v5) ===\n"
        f"Total equal budget per method: {total_budget:,} real env steps\n"
        f"n_envs={n_envs} seed={seed} device={'cuda' if torch.cuda.is_available() else 'cpu'}",
        flush=True,
    )

    # 1. Generate frozen deterministic evaluation panels (ZERO overlap with training seeds!)
    panels = {
        "dev_panel": generate_frozen_panel(panels_dir / "dev_panel.json", race, "in_dist", 100, seed=90001),
        "test_in_dist": generate_frozen_panel(panels_dir / "test_in_dist.json", race, "in_dist", 160, seed=91001),
        "test_ood_spawn": generate_frozen_panel(panels_dir / "test_ood_spawn.json", race, "ood_spawn_surrounded", 100, seed=92001),
        "test_ood_roster": generate_frozen_panel(panels_dir / "test_ood_roster.json", race, "ood_roster", 100, seed=93001),
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vec = SubprocSMACVecEnv(n_envs=n_envs, race=race, regime="in_dist", n_units=5, base_seed=seed * 100)
    all_evals: Dict[str, Dict[str, Any]] = {pk: {} for pk in panels}

    try:
        # ------------------------------------------------------------------
        # Arm 1: LLM-Only (0 RL steps — textbook local-obs tactical prior)
        # ------------------------------------------------------------------
        llm_runner = LLMOnlyPolicyRunner(race=race, n_agents=vec.n_agents)
        for pk, panel in panels.items():
            all_evals[pk]["llm_only"] = _eval_cached(
                vec, panel, llm_runner, eval_dir / f"{pk}__llm_only.json", f"LLM-Only/{pk}"
            )

        # ------------------------------------------------------------------
        # Shared LLM-Prior BC Bootstrap (deducted STRICTLY from total_budget!)
        # ------------------------------------------------------------------
        bc_info = collect_and_distill_llm_prior(
            vec,
            run_dir / "shared_llm_prior_bc",
            n_demo_episodes=250,
            regime="in_dist",
            seed=seed + 50,
            device=device,
            arch=arch,
            bc_epochs=120,
            bc_lr=2e-3,
        )
        demo_steps = int(bc_info["env_steps_used"])
        bc_ckpt = Path(bc_info["ckpt_path"])
        m_bc, _ = RecurrentCTDEActorCritic.load(bc_ckpt, device)
        for pk in ("dev_panel", "test_in_dist"):
            all_evals[pk]["llm_prior_bc"] = _eval_cached(
                vec, panels[pk], SinglePolicyRunner(m_bc, n_envs, device),
                eval_dir / f"{pk}__llm_prior_bc.json", f"LLM-Prior-BC/{pk}",
            )

        # Exact equal-budget allocation (demo_steps strictly deducted, aligned to n_envs!)
        def _align(x: int) -> int:
            return max(n_envs, (int(x) // n_envs) * n_envs)

        total_budget = _align(total_budget)
        b_s0 = _align(max(20000, int(round(total_budget * 0.42)) - demo_steps))
        b_s1 = _align(int(round(total_budget * 0.21)))
        b_s2 = _align(int(round(total_budget * 0.16)))
        b_s3 = _align(total_budget - (demo_steps + b_s0 + b_s1 + b_s2))
        b_eureka_rl = _align(total_budget - demo_steps)
        print(
            f"[BUDGET] demo={demo_steps:,} | BiCoSkill: S0={b_s0:,} + S1={b_s1:,} + S2={b_s2:,} + S3={b_s3:,} "
            f"(sum={demo_steps+b_s0+b_s1+b_s2+b_s3:,}) | Eureka RL={b_eureka_rl:,} (sum={demo_steps+b_eureka_rl:,}) "
            f"| Scratch MAPPO={total_budget:,}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Arm 4 (Run First for Early Signal!): BiCoSkill Full 2-Round Co-Evolution
        # ------------------------------------------------------------------
        archive = BehaviorGridArchive((5, 5))
        skills_loaded: Dict[str, RecurrentCTDEActorCritic] = {}
        qd_progression: Dict[str, Any] = {}
        contracts_log: Dict[str, Any] = {}
        planners_log: Dict[str, Any] = {}

        # Round 0: Base Skill S0_base initialized from LLM-Prior BC
        s0_tr = _train_cached(
            vec,
            run_dir / "bicoskill" / "S0_base",
            skill_name="S0_base",
            total_env_steps=b_s0,
            regime="in_dist",
            seed=seed + 2000,
            device=device,
            init_ckpt=bc_ckpt,
            lr=2.5e-4,
            lr_end=5e-5,
            clip_eps=0.15,
            entropy_coef=0.012,
            warmup_critic_updates=4,
            save_every_updates=25,
            log_interval_updates=20,
            contract_meta={"contract_id": "base_r0", "intended_role": "generalist_base", "target_regime": "all"},
        )
        m_s0, _ = RecurrentCTDEActorCritic.load(Path(s0_tr["ckpt_path"]), device)
        skills_loaded["S0_base"] = m_s0
        s0_dev = _eval_cached(
            vec, panels["dev_panel"], SinglePolicyRunner(m_s0, n_envs, device),
            eval_dir / "dev_panel__S0_base.json", "S0_base/dev_panel",
        )
        archive.add_skill("S0_base", s0_dev, s0_tr["ckpt_path"], s0_tr["meta"], round_added=0)
        qd_progression["round0"] = archive.compute_qd_metrics()

        p0 = build_p0_default_planner("S0_base")
        planners_log["P0"] = p0
        k0_models = {"S0_base": m_s0}
        for pk in ("dev_panel", "test_in_dist"):
            all_evals[pk]["r0_p0_k0"] = _eval_cached(
                vec, panels[pk], HierarchicalSkillRunner(k0_models, p0, race, n_envs, device),
                eval_dir / f"{pk}__r0_p0_k0.json", f"(P0,K0)/{pk}",
            )

        # Round 0 -> Round 1 Downward Diagnosis #1
        card_r0 = archive.build_grounded_capability_card(round_id=0, current_planner_eval=all_evals["dev_panel"]["r0_p0_k0"])
        _save_json(cards_dir / "card_r0_grounded.json", card_r0)
        r1_plan = synthesize_exploration_contracts(card_r0, round_next=1, n_slots=2, used_contract_ids=[], reserve_free_slot=True)
        contracts_log["round1_contracts"] = r1_plan
        _save_json(cards_dir / "round1_contracts.json", r1_plan)
        used_cids = [c["contract_id"] for c in r1_plan["contracts"] if not c["is_free_exploration"]]
        print(f"[ROUND 0 -> 1] Residual={r1_plan['residual_summary']} Contracts={[c['contract_id'] for c in r1_plan['contracts']]}", flush=True)

        # Round 1: Contract-Guided S1 + Mandatory Free-Exploration S2
        c_s1, c_s2 = r1_plan["contracts"][0], r1_plan["contracts"][1]
        s1_tr = _train_cached(
            vec,
            run_dir / "bicoskill" / "S1_r1_contract",
            skill_name="S1_r1_contract",
            total_env_steps=b_s1,
            regime=c_s1["curriculum"],
            seed=seed + 3001,
            device=device,
            init_ckpt=Path(archive.skills[c_s1["parent_skill_id"]]["ckpt_path"]),
            reward_expr=c_s1["reward_expr"],
            lr=1.5e-4,
            lr_end=2e-5,
            clip_eps=0.15,
            entropy_coef=0.015,
            log_interval_updates=15,
            contract_meta=c_s1,
        )
        m_s1, _ = RecurrentCTDEActorCritic.load(Path(s1_tr["ckpt_path"]), device)
        skills_loaded["S1_r1_contract"] = m_s1
        s1_dev = _eval_cached(
            vec, panels["dev_panel"], SinglePolicyRunner(m_s1, n_envs, device),
            eval_dir / "dev_panel__S1_r1_contract.json", "S1_r1_contract/dev_panel",
        )
        archive.add_skill("S1_r1_contract", s1_dev, s1_tr["ckpt_path"], s1_tr["meta"], round_added=1)

        s2_tr = _train_cached(
            vec,
            run_dir / "bicoskill" / "S2_r1_free",
            skill_name="S2_r1_free",
            total_env_steps=b_s2,
            regime=c_s2["curriculum"],
            seed=seed + 3002,
            device=device,
            init_ckpt=Path(archive.skills[c_s2["parent_skill_id"]]["ckpt_path"]),
            reward_expr=c_s2["reward_expr"],
            lr=1.5e-4,
            lr_end=2e-5,
            clip_eps=0.15,
            entropy_coef=0.020,
            log_interval_updates=15,
            contract_meta=c_s2,
        )
        m_s2, _ = RecurrentCTDEActorCritic.load(Path(s2_tr["ckpt_path"]), device)
        skills_loaded["S2_r1_free"] = m_s2
        s2_dev = _eval_cached(
            vec, panels["dev_panel"], SinglePolicyRunner(m_s2, n_envs, device),
            eval_dir / "dev_panel__S2_r1_free.json", "S2_r1_free/dev_panel",
        )
        archive.add_skill("S2_r1_free", s2_dev, s2_tr["ckpt_path"], s2_tr["meta"], round_added=1)
        qd_progression["round1"] = archive.compute_qd_metrics()

        # Round 1 Upward Feedback: Equal-Token Grounded vs Stale Cards & Planners
        card_r1_g = archive.build_grounded_capability_card(round_id=1)
        card_r1_s = archive.build_stale_capability_card(round_id=1, target_char_len=card_r1_g["char_len"])
        _save_json(cards_dir / "card_r1_grounded.json", card_r1_g)
        _save_json(cards_dir / "card_r1_stale.json", card_r1_s)
        export_llm_prompt_bundle(bundles_dir, "round1", card_r1_g, card_r1_s, sorted(skills_loaded.keys()))

        p1_g = synthesize_grounded_planner(card_r1_g, planner_id="P1_grounded")
        p1_s = synthesize_stale_planner(card_r1_s, planner_id="P1_stale")
        planners_log["P1_grounded"] = p1_g
        planners_log["P1_stale"] = p1_s
        _save_json(cards_dir / "planner_P1_grounded.json", p1_g)
        _save_json(cards_dir / "planner_P1_stale.json", p1_s)

        k1_models = dict(skills_loaded)
        for pk in ("dev_panel", "test_in_dist"):
            all_evals[pk]["r1_p1g_k1"] = _eval_cached(
                vec, panels[pk], HierarchicalSkillRunner(k1_models, p1_g, race, n_envs, device),
                eval_dir / f"{pk}__r1_p1g_k1.json", f"(P1g,K1)/{pk}",
            )

        # Round 1 -> Round 2 Downward Diagnosis #2 (Residual Failure Shift!)
        card_r1_post = archive.build_grounded_capability_card(round_id=1, current_planner_eval=all_evals["dev_panel"]["r1_p1g_k1"])
        r2_plan = synthesize_exploration_contracts(
            card_r1_post, round_next=2, n_slots=1, used_contract_ids=used_cids, reserve_free_slot=False
        )
        contracts_log["round2_contracts"] = r2_plan
        _save_json(cards_dir / "round2_contracts.json", r2_plan)
        print(f"[ROUND 1 -> 2] Residual={r2_plan['residual_summary']} Shifted Contract={[c['contract_id'] for c in r2_plan['contracts']]}", flush=True)

        # Round 2: Shifted-Contract Skill S3
        c_s3 = r2_plan["contracts"][0]
        s3_tr = _train_cached(
            vec,
            run_dir / "bicoskill" / "S3_r2_shift",
            skill_name="S3_r2_shift",
            total_env_steps=b_s3,
            regime=c_s3["curriculum"],
            seed=seed + 4001,
            device=device,
            init_ckpt=Path(archive.skills[c_s3["parent_skill_id"]]["ckpt_path"]),
            reward_expr=c_s3["reward_expr"],
            lr=1.5e-4,
            lr_end=2e-5,
            clip_eps=0.15,
            entropy_coef=0.015,
            log_interval_updates=15,
            contract_meta=c_s3,
        )
        m_s3, _ = RecurrentCTDEActorCritic.load(Path(s3_tr["ckpt_path"]), device)
        skills_loaded["S3_r2_shift"] = m_s3
        s3_dev = _eval_cached(
            vec, panels["dev_panel"], SinglePolicyRunner(m_s3, n_envs, device),
            eval_dir / "dev_panel__S3_r2_shift.json", "S3_r2_shift/dev_panel",
        )
        archive.add_skill("S3_r2_shift", s3_dev, s3_tr["ckpt_path"], s3_tr["meta"], round_added=2)
        qd_progression["round2"] = archive.compute_qd_metrics()

        # Round 2 Final Equal-Token Grounded vs Stale Cards & Planners
        card_r2_g = archive.build_grounded_capability_card(round_id=2)
        card_r2_s = archive.build_stale_capability_card(round_id=2, target_char_len=card_r2_g["char_len"])
        _save_json(cards_dir / "card_r2_grounded.json", card_r2_g)
        _save_json(cards_dir / "card_r2_stale.json", card_r2_s)
        export_llm_prompt_bundle(bundles_dir, "round2", card_r2_g, card_r2_s, sorted(skills_loaded.keys()))

        p2_g = synthesize_grounded_planner(card_r2_g, planner_id="P2_grounded")
        p2_s = synthesize_stale_planner(card_r2_s, planner_id="P2_stale")
        planners_log["P2_grounded"] = p2_g
        planners_log["P2_stale"] = p2_s
        _save_json(cards_dir / "planner_P2_grounded.json", p2_g)
        _save_json(cards_dir / "planner_P2_stale.json", p2_s)

        k2_models = dict(skills_loaded)
        for pk, panel in panels.items():
            all_evals[pk]["r2_p2g_k2"] = _eval_cached(
                vec, panel, HierarchicalSkillRunner(k2_models, p2_g, race, n_envs, device),
                eval_dir / f"{pk}__r2_p2g_k2.json", f"(P2g,K2)/{pk}",
            )
            all_evals[pk]["r2_p2s_k2"] = _eval_cached(
                vec, panel, HierarchicalSkillRunner(k2_models, p2_s, race, n_envs, device),
                eval_dir / f"{pk}__r2_p2s_k2.json", f"(P2s,K2)/{pk}",
            )

        # Complete 2x2 Causal Cross-Evaluation cells on unseen test_in_dist
        best_single_k2 = max(sorted(archive.skills.keys()), key=lambda sid: archive.skills[sid]["quality"])
        p0_on_k2 = build_p0_default_planner(best_single_k2)
        all_evals["test_in_dist"]["x2x2_p0_k2"] = _eval_cached(
            vec, panels["test_in_dist"], HierarchicalSkillRunner(k2_models, p0_on_k2, race, n_envs, device),
            eval_dir / "test_in_dist__x2x2_p0_k2.json", f"(P0_best={best_single_k2},K2)/test_in_dist",
        )
        all_evals["test_in_dist"]["x2x2_p2g_k0"] = _eval_cached(
            vec, panels["test_in_dist"], HierarchicalSkillRunner(k0_models, p2_g, race, n_envs, device),
            eval_dir / "test_in_dist__x2x2_p2g_k0.json", "(P2g,K0)/test_in_dist",
        )

        # ------------------------------------------------------------------
        # Arm 3: Eureka-Prior One-Way (EXACT SAME BC init + total_budget, single policy!)
        # ------------------------------------------------------------------
        eureka_expr = (
            "(0.04 * focus_concentration * in_contact) "
            "- (0.04 * multi_ally_drop) "
            "- (0.03 * wasted_move_when_shootable)"
        )
        eureka_tr = _train_cached(
            vec,
            run_dir / "baselines" / "eureka_prior",
            skill_name="eureka_prior",
            total_env_steps=b_eureka_rl,
            regime="in_dist",
            seed=seed + 1000,
            device=device,
            init_ckpt=bc_ckpt,
            reward_expr=eureka_expr,
            lr=2.5e-4,
            lr_end=3e-5,
            clip_eps=0.15,
            entropy_coef=0.012,
            warmup_critic_updates=4,
            save_every_updates=25,
            log_interval_updates=30,
            contract_meta={"contract_id": "C_eureka_oneway"},
        )
        eureka_model, _ = RecurrentCTDEActorCritic.load(Path(eureka_tr["ckpt_path"]), device)
        eureka_runner = SinglePolicyRunner(eureka_model, n_envs, device)
        for pk, panel in panels.items():
            all_evals[pk]["eureka_prior"] = _eval_cached(
                vec, panel, eureka_runner, eval_dir / f"{pk}__eureka_prior.json", f"Eureka-Prior/{pk}"
            )

        # ------------------------------------------------------------------
        # Arm 2: Scratch MAPPO (EXACT SAME total_budget, tabula rasa from scratch!)
        # ------------------------------------------------------------------
        mappo_tr = _train_cached(
            vec,
            run_dir / "baselines" / "mappo_scratch",
            skill_name="mappo_scratch",
            total_env_steps=total_budget,
            regime="in_dist",
            seed=seed,
            device=device,
            lr=5e-4,
            lr_end=5e-5,
            clip_eps=0.2,
            entropy_coef=0.01,
            save_every_updates=25,
            log_interval_updates=30,
        )
        mappo_model, _ = RecurrentCTDEActorCritic.load(Path(mappo_tr["ckpt_path"]), device)
        mappo_runner = SinglePolicyRunner(mappo_model, n_envs, device)
        for pk, panel in panels.items():
            all_evals[pk]["mappo_scratch"] = _eval_cached(
                vec, panel, mappo_runner, eval_dir / f"{pk}__mappo_scratch.json", f"Scratch-MAPPO/{pk}"
            )

    finally:
        vec.close()

    compact_evals: Dict[str, Dict[str, Any]] = {}
    for pk, emap in all_evals.items():
        compact_evals[pk] = {}
        for k, v in emap.items():
            compact_evals[pk][k] = {fk: fv for fk, fv in v.items() if fk != "episodes"}

    summary = dict(
        race=race,
        map_name=f"10gen_{race}",
        n_envs=n_envs,
        seed=seed,
        elapsed_min=round((time.time() - t_start) / 60.0, 2),
        budgets=dict(
            total_budget=total_budget,
            demo_steps=demo_steps,
            mappo_scratch=total_budget,
            eureka_rl=b_eureka_rl,
            eureka_total=demo_steps + b_eureka_rl,
            s0=b_s0,
            s1=b_s1,
            s2=b_s2,
            s3=b_s3,
            bicoskill_total=demo_steps + b_s0 + b_s1 + b_s2 + b_s3,
        ),
        llm_prior_bc_info=bc_info,
        card_parity=dict(
            r1_grounded_chars=card_r1_g["char_len"],
            r1_stale_chars=card_r1_s["char_len"],
            r1_ratio=round(card_r1_s["char_len"] / max(1, card_r1_g["char_len"]), 3),
            r2_grounded_chars=card_r2_g["char_len"],
            r2_stale_chars=card_r2_s["char_len"],
            r2_ratio=round(card_r2_s["char_len"] / max(1, card_r2_g["char_len"]), 3),
        ),
        qd_progression=qd_progression,
        contracts=contracts_log,
        planners=planners_log,
        skills_dev={sid: {k: v for k, v in rec.items() if k != "outcomes"} for sid, rec in archive.skills.items()},
        evals=compact_evals,
    )
    _save_json(run_dir / "summary.json", summary)
    report_path = write_verification_report(run_dir, summary)
    print(f"\n=== ALL DONE in {summary['elapsed_min']:.1f} min! Report: {report_path} ===", flush=True)
    tee.close()
    return report_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["entity", "flat"], default="entity")
    ap.add_argument("--race", default="protoss", choices=["protoss", "terran", "zerg"])
    ap.add_argument("--n-envs", type=int, default=12)
    ap.add_argument("--total-budget", type=int, default=240000)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--run-name", default="protoss_240k_s101")
    args = ap.parse_args()
    run_closed_loop(
        arch=args.arch,
        race=args.race,
        n_envs=args.n_envs,
        total_budget=args.total_budget,
        seed=args.seed,
        run_name=args.run_name,
    )


if __name__ == "__main__":
    main()
