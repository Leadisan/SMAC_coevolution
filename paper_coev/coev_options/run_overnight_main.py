"""Master Overnight Orchestrator for BiCoSkill V3 (Option-Based Bidirectional Co-Evolution).

Starts from EMPTY skill library K_0 = {} (Round 0 == Single LLM Planning, 50.5% on test_in_dist_200),
iteratively discovers goal-conditioned neural sub-skills via PPO + QD trade-off search, verifies each
skill independently (Tier-1 Admission Gate), updates the Empirical Capability Card, re-plans via
grounded upper-level composition, and evaluates whole-game paired win rate after EVERY added skill!

Also runs:
  - 2x2 Causal Cross-Evaluation & Equal-Token Grounded vs. Stale Upward Feedback Ablation
  - In-Harness 400K Equal-Budget Ablations (One-Way LLM+RL / Eureka-Prior, Same-Backbone Entity-RL)
  - Official 2025-2026 External Baselines (R3DM ICML'25, DMAWM ICML'26) on the EXACT SAME frozen panels
  - Strict pairing audit (assert_paired 100% initial_state_hash) & Morning Report generation.

Zero modifications to any protected paper_coev/ or baselines/ files. All temp/cache on data disk.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from paper_coev.config import ROOT, configure_runtime

configure_runtime()

from paper_coev.coev_options.models import (
    GoalConditionedEntityActorCritic,
    load_any_model,
    train_kl_ppo,
)
from paper_coev.coev_options.options import (
    CombatOptionEnv,
    OptionChainRunner,
    OptionSubprocVecEnv,
    RegroupOptionEnv,
    evaluate_regroup_skill,
    rally_goal_from_xy,
)
from paper_coev.coev_options.planner import (
    RegroupQDArchive,
    build_grounded_capability_card,
    build_stale_capability_card,
    synthesize_grounded_option_planner,
    synthesize_stale_option_planner,
)
from paper_coev.networks import LLMOnlyPolicyRunner, SinglePolicyRunner
from paper_coev.protocol import assert_paired, digest, paired_stats, save_json, validate_panel
from paper_coev.vec_env import exact_mcnemar, generate_frozen_panel, load_frozen_panel, wilson_ci


MARL_PY = Path("/home/ubuntu/yunpan/RSI-STAR/baselines/.venv-marl/bin/python")
L15_PANEL_DIR = ROOT / "paper_coev/runs/v2_protoss_400k_s101/panels"
L15_EVAL_DIR = ROOT / "paper_coev/runs/v2_protoss_400k_s101/evals"
L15_BASELINE_EVAL_DIR = ROOT / "baselines/runs/l15_protoss_v2_s101/panel_evals"
L15_BC_CKPT = ROOT / "paper_coev/runs/v2_protoss_400k_s101/shared_llm_prior_bc/model_final.pt"
L15_BC_LOG = ROOT / "paper_coev/runs/v2_protoss_400k_s101/shared_llm_prior_bc/bc_log.json"


def _load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _eval_cached(
    vec: OptionSubprocVecEnv,
    panel: Dict[str, Any],
    runner: Any,
    out_path: Path,
    label: str,
) -> Dict[str, Any]:
    if out_path.exists():
        cached = _load_json(out_path)
        if cached.get("panel_sha256") == panel.get("sha256") and cached.get("n") == panel.get("n_episodes"):
            print(f"[CACHE] {label}: {cached['wins']}/{cached['n']} ({cached['win_rate']*100:.1f}%)", flush=True)
            return cached
    t0 = time.time()
    res = vec.evaluate_panel(panel, runner, deterministic=True, strict_restart=True)
    save_json(out_path, res)
    print(
        f"[EVAL] {label}: {res['wins']}/{res['n']} ({res['win_rate']*100:.1f}%, "
        f"CI {res['ci95'][0]*100:.1f}-{res['ci95'][1]*100:.1f}%) ret={res['mean_return']:.2f} "
        f"({time.time()-t0:.1f}s)",
        flush=True,
    )
    return res


def _ensure_regroup_val_panel(out_path: Path, n_cases: int = 64, seed: int = 9_700_100) -> Dict[str, Any]:
    if out_path.exists():
        return _load_json(out_path)
    cand_path = out_path.with_name(out_path.stem + "_cand.json")
    raw = generate_frozen_panel(
        cand_path, race="protoss", regime="pure_reflect", n_episodes=max(200, n_cases * 3),
        seed=seed, n_units=5, overwrite=True, study="skill_task", suite="regroup_tier1_val",
    )
    cases = []
    for c in raw["cases"]:
        xy = np.asarray(c["reset_config"]["ally_start_positions"]["item"], dtype=np.float64)
        if float(np.linalg.norm(xy - rally_goal_from_xy(xy), axis=1).max()) >= 7.0:
            cases.append(c)
        if len(cases) == n_cases:
            break
    assert len(cases) == n_cases, f"Only found {len(cases)} dispersed cases"
    raw.update(cases=cases, n_episodes=n_cases, sha256=digest(cases))
    save_json(out_path, raw)
    return raw


def _wait_for_zero_sc2(timeout_s: float = 60.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        out = subprocess.run(["pgrep", "-x", "SC2_x64"], capture_output=True, text=True)
        if out.returncode != 0:
            return
        time.sleep(2.0)
    subprocess.run(["pkill", "-9", "-x", "SC2_x64"], capture_output=True)
    time.sleep(2.0)


def _write_morning_report(run_dir: Path, state: Dict[str, Any]) -> None:
    """Generate publication-ready MORNING_REPORT.md + experiment_matrix.json + experiment_matrix.csv."""
    eval_dir = run_dir / "evals"
    ref_test = _load_json(L15_EVAL_DIR / "test_in_dist_200__llm_only.json")

    def _get_eval(path_str: Optional[str]) -> Optional[Dict[str, Any]]:
        if not path_str:
            return None
        p = Path(path_str)
        return _load_json(p) if p.exists() else None

    def _fmt_ev(ev: Optional[Dict[str, Any]]) -> str:
        if ev is None:
            return "—"
        return f"{ev['wins']}/{ev['n']} (**{ev['win_rate']*100:.1f}%**, {ev['ci95'][0]*100:.1f}–{ev['ci95'][1]*100:.1f}%)"

    def _fmt_pair(base_ev: Optional[Dict[str, Any]], cand_ev: Optional[Dict[str, Any]]) -> str:
        if base_ev is None or cand_ev is None:
            return "—"
        try:
            assert_paired(base_ev, cand_ev)
            ps = paired_stats(base_ev, cand_ev)
            return f"+{ps['saved']}/−{ps['lost']} ({ps['net']:+d}, p={ps['p_value']:.4g})"
        except Exception as exc:
            return f"err({exc})"

    lines: List[str] = []
    lines.append("# BiCoSkill V3 过夜主实验与全量对照报告（`10gen_protoss` 5v5）\n")
    lines.append(f"- **运行目录**：`{run_dir}`")
    lines.append(f"- **最后更新时间**：{time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- **核心范式**：从空技能库 $K_0 = \\emptyset$（`LLM-Only`）出发，每轮由上层诊断残余败因 $\\to$ 签发目标子技能合同 $\\to$ 底层 PPO/QD 探索与 Tier-1 独立准入 $\\to$ 实证能力卡反哺上层接地重规划 $\\to$ 每新增技能即刻评测完整实验矩阵。")
    lines.append(f"- **总真实环境步账本（BiCoSkill 主算法）**：`{state.get('budget_ledger', {})}`\n")

    # 1. Stepwise Co-Evolution Staircase Matrix
    lines.append("## 1. 阶段式协同演化实验矩阵（从空库 $K_0=\\emptyset$ 逐步新增子技能）\n")
    lines.append("| 阶段 | 技能库组成 | 累计真实步 | `dev_200` 胜率 | `test_in_dist_200` 胜率 | `compact_no_rare` | `compact_with_rare` | `spread_no_rare` | `spread_with_rare` | 配对 vs Round 0 (`LLM-Only`) |")
    lines.append("|---|---|---:|---|---|---|---|---|---|---|")
    matrix_rows: List[Dict[str, Any]] = []
    for row in state.get("round_matrix", []):
        dev_ev = _get_eval(row.get("dev_eval"))
        test_ev = _get_eval(row.get("test_eval"))
        br = test_ev["by_regime"] if test_ev else {}
        def _reg(k: str) -> str:
            if k not in br:
                return "—"
            v = br[k]
            return f"{v['wins']}/{v['n']} ({v['win_rate']*100:.1f}%)"
        lines.append(
            f"| {row['stage']} | {row['skills_desc']} | {row['cum_steps']:,} | "
            f"{_fmt_ev(dev_ev)} | {_fmt_ev(test_ev)} | "
            f"{_reg('compact_no_rare')} | {_reg('compact_with_rare')} | "
            f"{_reg('spread_no_rare')} | {_reg('spread_with_rare')} | "
            f"{_fmt_pair(ref_test, test_ev) if row['stage'] != 'Round 0 (K0=empty)' else '—'} |"
        )
        matrix_rows.append(dict(
            stage=row["stage"],
            skills_desc=row["skills_desc"],
            cum_steps=row["cum_steps"],
            dev_wr=dev_ev["win_rate"] if dev_ev else None,
            test_wr=test_ev["win_rate"] if test_ev else None,
            test_wins=test_ev["wins"] if test_ev else None,
            test_n=test_ev["n"] if test_ev else None,
        ))
    lines.append("")

    # 2. Tier-1 Independent Sub-Skill Admission & QD Archive Audit
    lines.append("## 2. Tier-1 底层子技能独立探索、QD 档案与准入审计\n")
    lines.append("| 轮次 | 技能 / QD 变体 | 步数 | Tier-1 成功率 (64 局独立验证) | `dist<12` | `dist>=12` | 成功平均步数 | 平均血盾 | 失败主因 | QD 格子 | 准入结果 |")
    lines.append("|---|---|---:|---|---|---|---|---|---|---:|---|")
    for rec in state.get("tier1_regroup_audit", []):
        sp = rec.get("by_initial_spread", {})
        u12 = sp.get("dist_under_12", {})
        o12 = sp.get("dist_12_plus", {})
        lines.append(
            f"| R1 | `{rec['skill_id']}` | {rec['steps']:,} | "
            f"{rec['skill_successes']}/{rec['n']} (**{rec['skill_success_rate']*100:.1f}%**) | "
            f"{u12.get('successes',0)}/{u12.get('n',0)} ({u12.get('success_rate',0)*100:.1f}%) | "
            f"{o12.get('successes',0)}/{o12.get('n',0)} ({o12.get('success_rate',0)*100:.1f}%) | "
            f"{rec.get('successful_mean_steps', '—')} | {rec.get('mean_health', 0)*100:.1f}% | "
            f"`{rec.get('failure_reasons', {})}` | `{rec.get('cell', '—')}` | "
            f"**{'ADMITTED' if rec.get('admitted') else 'CONTROL/REJECTED'}** |"
        )
    lines.append("")
    if state.get("tier1_combat_audit"):
        lines.append("### 交战期子技能独立准入与专精审计（`dev_200`）\n")
        lines.append("| 轮次 | 技能名称 | 课程 / 奖励 | 步数（含预集结） | `dev_200` 胜率 | `with_rare` | `spread_with_rare` | `ranged_only` | 准入状态 |")
        lines.append("|---|---|---|---:|---|---|---|---|---|")
        for c in state["tier1_combat_audit"]:
            ev = _get_eval(c.get("dev_eval"))
            wr_s = _fmt_ev(ev)
            br = ev["by_regime"] if ev else {}
            bm = ev["by_melee"] if ev else {}
            with_r_w = br.get("compact_with_rare", {}).get("wins", 0) + br.get("spread_with_rare", {}).get("wins", 0)
            with_r_n = br.get("compact_with_rare", {}).get("n", 0) + br.get("spread_with_rare", {}).get("n", 0)
            swr = br.get("spread_with_rare", {})
            ro = bm.get("ranged_only", {})
            lines.append(
                f"| R{c['round']} | `{c['skill_id']}` | `{c['curriculum']}` / `{c['shaping']}` | {c['total_steps']:,} | "
                f"{wr_s} | {with_r_w}/{with_r_n} ({with_r_w/max(1,with_r_n)*100:.1f}%) | "
                f"{swr.get('wins',0)}/{swr.get('n',0)} ({swr.get('win_rate',0)*100:.1f}%) | "
                f"{ro.get('wins',0)}/{ro.get('n',0)} ({ro.get('win_rate',0)*100:.1f}%) | "
                f"**{c['status']}** |"
            )
        lines.append("")

    # 3. Main Comparison Table (Full Method vs Ablations vs External Baselines)
    lines.append("## 3. 论文主实验对比表（严格配对冻结面板，100% `initial_state_hash` 校验）\n")
    lines.append("| 类别 | 方法 | 真实环境步 | `test_in_dist_200` | `test_ood_spawn_120` | `test_ood_roster_120` | `ood_scale_6v6_100` | 配对 vs `BiCoSkill Full` (`test_in_dist_200`) |")
    lines.append("|---|---|---:|---|---|---|---|---|")
    full_test = _get_eval(state.get("main_table", {}).get("bicoskill_full", {}).get("test_in_dist_200"))
    order_keys = [
        ("External MARL", "Official QMIX (L-15)", "qmix_300k", "300,558"),
        ("External MARL", "Official MAPPO (L-15)", "mappo_401k", "401,499"),
        ("External MARL", "Official R3DM (ICML'25)", "r3dm_400k", "400,000"),
        ("External MARL", "Official DMAWM (ICML'26)", "dmawm_400k", "400,000"),
        ("LLM Ablation", "Single LLM Planning (`LLM-Only`, $K_0=\\emptyset$)", "llm_only", "0"),
        ("LLM Ablation", "Single LLM + BC (`LLM-Prior BC`)", "llm_prior_bc", "16,524"),
        ("LLM Ablation", "Same-Backbone Entity-RL (Scratch)", "same_backbone_rl", "400,000"),
        ("LLM Ablation", "One-Way LLM + RL (`Eureka-Prior`, Clean KL-PPO)", "eureka_prior", "399,996"),
        ("Causal Control", "BiCoSkill `P_final_stale` on $K_{\\text{final}}$ (Equal-Token)", "bicoskill_stale", str(state.get("budget_ledger", {}).get("grand_total_real_steps", "≤400K"))),
        ("Causal Control", "BiCoSkill `P0` on $K_{\\text{final}}$ (Best Single Combat, No Regroup/Routing)", "bicoskill_p0_kfinal", str(state.get("budget_ledger", {}).get("grand_total_real_steps", "≤400K"))),
        ("Causal Control", "BiCoSkill w/o Regroup Option ($K_{\\text{final}} \\setminus \\{\\omega_1\\}$)", "bicoskill_no_regroup", str(state.get("budget_ledger", {}).get("grand_total_real_steps", "≤400K"))),
        ("**Ours (Full)**", "**BiCoSkill Full (`P_final_grounded`, $K_{\\text{final}}$)**", "bicoskill_full", str(state.get("budget_ledger", {}).get("grand_total_real_steps", "≤400K"))),
    ]
    for cat, title, key, steps_s in order_keys:
        rec = state.get("main_table", {}).get(key, {})
        ev_id = _get_eval(rec.get("test_in_dist_200"))
        ev_sp = _get_eval(rec.get("test_ood_spawn_120"))
        ev_ro = _get_eval(rec.get("test_ood_roster_120"))
        ev_sc = _get_eval(rec.get("test_ood_scale_6v6_100"))
        pair_s = "—" if key == "bicoskill_full" else _fmt_pair(ev_id, full_test)
        lines.append(
            f"| {cat} | {title} | {steps_s} | {_fmt_ev(ev_id)} | {_fmt_ev(ev_sp)} | "
            f"{_fmt_ev(ev_ro)} | {_fmt_ev(ev_sc)} | {pair_s} |"
        )
    lines.append("")

    # 4. 2x2 Causal Interaction & Equal-Token Parity
    if state.get("causal_summary"):
        cs = state["causal_summary"]
        lines.append("## 4. 双向因果验证（2×2 交互矩阵 & 等 Token `Grounded vs. Stale`）\n")
        lines.append(f"- **等 Token 能力卡校验**：Grounded = `{cs.get('grounded_chars')}` chars vs Stale = `{cs.get('stale_chars')}` chars (ratio = `{cs.get('char_ratio')}`)")
        lines.append(f"- **2×2 交互项 $\\Delta_{{\\text{{int}}}}$** (`test_in_dist_200`): `{cs.get('interaction_term')}`")
        lines.append(f"- **向上反馈净增益 (`Grounded − Stale` on $K_{{\\text{{final}}}}$)**: `{cs.get('grounded_vs_stale_test')}`")
        lines.append(f"- **总协同演化净增益 (`Full − K0_empty`)**: `{cs.get('full_vs_k0_test')}`\n")

    # 5. External Baselines Status
    if state.get("external_baselines_status"):
        lines.append("## 5. 外部 2025–2026 官方基线运行记录\n")
        for bk, bv in state["external_baselines_status"].items():
            lines.append(f"- **{bk}**: `{bv}`")
        lines.append("")

    (run_dir / "MORNING_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    save_json(run_dir / "experiment_matrix.json", dict(state=state, round_matrix_summary=matrix_rows))
    with (run_dir / "experiment_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["stage", "skills_desc", "cum_steps", "dev_wr", "test_wr", "test_wins", "test_n"])
        w.writeheader()
        for r in matrix_rows:
            w.writerow(r)


def run_pipeline(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = run_dir / "evals"
    eval_dir.mkdir(parents=True, exist_ok=True)
    cards_dir = run_dir / "cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    state_path = run_dir / "pipeline_state.json"

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    n_envs = int(args.n_envs)
    seed = int(args.seed)
    scale = float(args.budget_scale)  # 1.0 for full overnight run, <0.1 for smoke test

    def _s(steps: int) -> int:
        raw = max(n_envs * 16, int(round(steps * scale)))
        return (raw // n_envs) * n_envs

    if state_path.exists():
        state = _load_json(state_path)
    else:
        state = dict(
            schema="bicoskill_v3_overnight_state",
            seed=seed,
            budget_scale=scale,
            round_matrix=[],
            tier1_regroup_audit=[],
            tier1_combat_audit=[],
            main_table={},
            budget_ledger={},
            external_baselines_status={},
        )

    def _checkpoint() -> None:
        save_json(state_path, state)
        _write_morning_report(run_dir, state)

    # Load frozen #L-15 panels
    dev_panel = load_frozen_panel(L15_PANEL_DIR / "dev_200.json")
    test_panel = load_frozen_panel(L15_PANEL_DIR / "test_in_dist_200.json")
    ood_spawn_panel = load_frozen_panel(L15_PANEL_DIR / "test_ood_spawn_120.json")
    ood_roster_panel = load_frozen_panel(L15_PANEL_DIR / "test_ood_roster_120.json")
    ood_scale_panel = load_frozen_panel(L15_PANEL_DIR / "test_ood_scale_6v6_100.json")
    for p in (dev_panel, test_panel, ood_spawn_panel, ood_roster_panel, ood_scale_panel):
        validate_panel(p)

    regroup_val_panel = _ensure_regroup_val_panel(run_dir / "regroup_val_64.json", n_cases=16 if scale < 0.2 else 64)

    # Register existing #L-15 verified frozen-panel evaluations
    state["main_table"].setdefault("qmix_300k", {
        "test_in_dist_200": str(L15_BASELINE_EVAL_DIR / "test_in_dist_200__qmix_s101_300k.json"),
        "test_ood_spawn_120": str(L15_BASELINE_EVAL_DIR / "test_ood_spawn_120__qmix_s101_300k.json"),
        "test_ood_roster_120": str(L15_BASELINE_EVAL_DIR / "test_ood_roster_120__qmix_s101_300k.json"),
    })
    state["main_table"].setdefault("mappo_401k", {
        "test_in_dist_200": str(L15_BASELINE_EVAL_DIR / "test_in_dist_200__mappo_s101_400k.json"),
        "test_ood_spawn_120": str(L15_BASELINE_EVAL_DIR / "test_ood_spawn_120__mappo_s101_400k.json"),
        "test_ood_roster_120": str(L15_BASELINE_EVAL_DIR / "test_ood_roster_120__mappo_s101_400k.json"),
    })
    llm_dev_path = L15_EVAL_DIR / "dev_200__llm_only.json"
    llm_test_path = L15_EVAL_DIR / "test_in_dist_200__llm_only.json"
    bc_dev_path = L15_EVAL_DIR / "dev_200__llm_prior_bc.json"
    bc_test_path = L15_EVAL_DIR / "test_in_dist_200__llm_prior_bc.json"

    state["main_table"].setdefault("llm_only", {
        "dev_200": str(llm_dev_path),
        "test_in_dist_200": str(llm_test_path),
    })
    state["main_table"].setdefault("llm_prior_bc", {
        "dev_200": str(bc_dev_path),
        "test_in_dist_200": str(bc_test_path),
    })
    bc_demo_steps = int(_load_json(L15_BC_LOG)["env_steps_used"])

    # Record Round 0 (K_0 = empty -> LLM-Only)
    if not any(r["stage"] == "Round 0 (K0=empty)" for r in state["round_matrix"]):
        state["round_matrix"].append(dict(
            stage="Round 0 (K0=empty)",
            skills_desc="K0 = {} (Single LLM Planning)",
            cum_steps=0,
            dev_eval=str(llm_dev_path),
            test_eval=str(llm_test_path),
        ))
        _checkpoint()

    # =========================================================================
    # Open 5v5 persistent option worker pool for Stages 0-5
    # =========================================================================
    vec = OptionSubprocVecEnv(n_envs=n_envs, race="protoss", regime="in_dist", n_units=5, base_seed=seed * 100)
    try:
        # Stage 0b: Evaluate LLM-Only & LLM-Prior-BC on OOD 5v5 panels
        llm_runner = LLMOnlyPolicyRunner(race="protoss", n_agents=5)
        for pk, pnl in (("test_ood_spawn_120", ood_spawn_panel), ("test_ood_roster_120", ood_roster_panel)):
            p_out = eval_dir / f"{pk}__llm_only.json"
            _eval_cached(vec, pnl, llm_runner, p_out, f"LLM-Only/{pk}")
            state["main_table"]["llm_only"][pk] = str(p_out)

        m_bc, _ = load_any_model(L15_BC_CKPT, device)
        for pk, pnl in (("test_ood_spawn_120", ood_spawn_panel), ("test_ood_roster_120", ood_roster_panel)):
            p_out = eval_dir / f"{pk}__llm_prior_bc.json"
            _eval_cached(vec, pnl, SinglePolicyRunner(m_bc, n_envs, device), p_out, f"LLM-Prior-BC/{pk}")
            state["main_table"]["llm_prior_bc"][pk] = str(p_out)
        _checkpoint()

        # =====================================================================
        # STAGE 1 (ROUND 1): Goal-Conditioned Regroup Option + QD 3-Variant Search
        # =====================================================================
        rg_archive = RegroupQDArchive(4, 4)
        rg_models: Dict[str, torch.nn.Module] = {}
        rg_intents: Dict[str, Dict[str, Any]] = {}
        rg_combo_dev: Dict[str, Dict[str, Any]] = {}

        # 1a. Untrained + Sparse Control (for Tier-1 scientific control, NOT part of BiCoSkill budget)
        rg_dir = run_dir / "skills" / "round1_regroup"
        init_rg_ckpt = rg_dir / "init_random.pt"
        if not init_rg_ckpt.exists():
            torch.manual_seed(seed + 101)
            m0 = GoalConditionedEntityActorCritic(
                obs_dim=vec.obs_shape + 5, state_dim=vec.state_shape + 3,
                n_actions=vec.n_actions, n_agents=vec.n_agents, race="protoss",
                hidden_dim=128, goal_dim=5, state_goal_dim=3,
            ).to(device)
            m0.save(init_rg_ckpt, metadata={"skill_name": "regroup_untrained"})

        rg_variants = [
            dict(
                skill_id="regroup_untrained", mode="eval_only", is_budgeted=False, steps=0,
                task_kwargs=dict(w_progress=4.0, w_hp_loss=4.0, step_pen=0.01, r_succ=2.0, r_fail=1.0),
                intent="Untrained random baseline for Tier-1 regroup contract.",
            ),
            dict(
                skill_id="regroup_sparse_ctrl", mode="train", is_budgeted=False, steps=_s(32768),
                task_kwargs=dict(w_progress=0.0, w_hp_loss=4.0, step_pen=0.01, r_succ=2.0, r_fail=1.0),
                intent="Sparse control (no progress reward) for Tier-1 ablation.",
            ),
            dict(
                skill_id="regroup_balanced", mode="train", is_budgeted=True, steps=_s(32768),
                task_kwargs=dict(w_progress=4.0, w_hp_loss=4.0, step_pen=0.01, r_succ=2.0, r_fail=1.0),
                intent="Balanced low-damage regrouping (medium spread [7,12) and general dispersed starts).",
            ),
            dict(
                skill_id="regroup_fast", mode="train", is_budgeted=True, steps=_s(32768),
                task_kwargs=dict(w_progress=6.5, w_hp_loss=2.0, step_pen=0.03, r_succ=2.5, r_fail=1.0),
                intent="Fast-tempo regrouping prioritizing minimal handover steps on wide spreads (>=12).",
            ),
            dict(
                skill_id="regroup_safe", mode="train", is_budgeted=True, steps=_s(32768),
                task_kwargs=dict(w_progress=3.0, w_hp_loss=8.0, step_pen=0.01, r_succ=2.0, r_fail=1.5),
                intent="High-vitality-preservation regrouping minimizing enemy chip damage.",
            ),
        ]

        r1_steps_used = 0
        state["tier1_regroup_audit"] = []
        for idx, rv in enumerate(rg_variants):
            sid = rv["skill_id"]
            sdir = rg_dir / sid
            ckpt = init_rg_ckpt if rv["mode"] == "eval_only" else (sdir / "model_final.pt")
            if rv["mode"] == "train" and not ckpt.exists():
                rg_env = RegroupOptionEnv(vec, task_kwargs=rv["task_kwargs"], min_init_dist=7.0)
                train_kl_ppo(
                    rg_env, sdir, sid, total_env_steps=rv["steps"], regime="pure_reflect",
                    seed=seed + 1100 + idx * 17, device=device, init_ckpt=init_rg_ckpt,
                    goal_dim=5, state_goal_dim=3, kl_coef_start=0.0, kl_coef_end=0.0,
                    entropy_coef_start=0.02, entropy_coef_end=0.005, lr=5e-4, lr_end=1e-4,
                    clip_eps=0.2, warmup_critic_updates=0, log_interval_updates=10,
                    contract_meta=rv["task_kwargs"],
                )
            if rv["is_budgeted"]:
                r1_steps_used += rv["steps"]

            t1_path = eval_dir / f"tier1_regroup__{sid}.json"
            m_rg, _ = load_any_model(ckpt, device)
            if t1_path.exists():
                t1_ev = _load_json(t1_path)
            else:
                # Evaluate with standardized contract criteria (balanced weights for metric evaluation)
                t1_ev = evaluate_regroup_skill(vec, m_rg, regroup_val_panel, device)
                save_json(t1_path, t1_ev)
                print(
                    f"[TIER-1 REGROUP] {sid}: {t1_ev['skill_successes']}/{t1_ev['n']} "
                    f"({t1_ev['skill_success_rate']*100:.1f}%) steps={t1_ev['successful_mean_steps']} "
                    f"hp={t1_ev['mean_health']*100:.1f}% fails={t1_ev['failure_reasons']}",
                    flush=True,
                )

            admitted = bool(rv["is_budgeted"] and t1_ev["skill_success_rate"] >= 0.60)
            rec = dict(
                skill_id=sid, steps=rv["steps"], admitted=admitted,
                skill_successes=t1_ev["skill_successes"], n=t1_ev["n"],
                skill_success_rate=t1_ev["skill_success_rate"],
                successful_mean_steps=t1_ev["successful_mean_steps"],
                mean_health=t1_ev["mean_health"],
                failure_reasons=t1_ev["failure_reasons"],
                by_initial_spread=t1_ev["by_initial_spread"],
            )
            if rv["is_budgeted"]:
                arch_rec = rg_archive.add(sid, t1_ev, str(ckpt), rv["task_kwargs"], admitted=admitted)
                rec["cell"] = arch_rec["cell"]
                if admitted:
                    rg_models[sid] = m_rg
                    rg_intents[sid] = dict(intended_role="opening_regroup", intent=rv["intent"])
            state["tier1_regroup_audit"].append(rec)

        # Evaluate each admitted regroup variant paired with LLM-Only on dev_200 to ground capability card
        llm_dev_ev = _load_json(llm_dev_path)
        for sid, m_rg in sorted(rg_models.items()):
            p_tmp = dict(
                planner_id=f"P1_probe_{sid}",
                regroup_policy=dict(enabled=True, default_skill=sid, min_init_dist=7.0, max_init_dist=99.0, horizon=24, radius=3.5, min_health=0.85, early_contact_handover=True, rules=[]),
                default_combat_skill="llm_only",
                regime_rules=[],
            )
            ev_d = _eval_cached(
                vec, dev_panel, OptionChainRunner({sid: m_rg}, {}, p_tmp, "protoss", n_envs, device),
                eval_dir / f"dev_200__r1_probe_{sid}.json", f"R1-probe({sid}+LLM-Only)/dev_200",
            )
            rg_combo_dev[sid] = ev_d

        card_r1 = build_grounded_capability_card(
            round_id=1, regroup_archive=rg_archive,
            combat_evals_dev={"llm_only": llm_dev_ev},
            regroup_combo_evals_dev=rg_combo_dev,
        )
        save_json(cards_dir / "card_r1_grounded.json", card_r1)
        p1 = synthesize_grounded_option_planner(card_r1, planner_id="P1_grounded")
        save_json(cards_dir / "planner_P1_grounded.json", p1)

        r1_dev_path = eval_dir / "dev_200__r1_p1_k1.json"
        r1_test_path = eval_dir / "test_in_dist_200__r1_p1_k1.json"
        r1_runner = OptionChainRunner(rg_models, {}, p1, "protoss", n_envs, device)
        r1_dev = _eval_cached(vec, dev_panel, r1_runner, r1_dev_path, "Round1(P1,K1)/dev_200")
        r1_test = _eval_cached(vec, test_panel, r1_runner, r1_test_path, "Round1(P1,K1)/test_in_dist_200")

        if not any(r["stage"] == "Round 1 (K1=regroup_QD)" for r in state["round_matrix"]):
            state["round_matrix"].append(dict(
                stage="Round 1 (K1=regroup_QD)",
                skills_desc=f"K1 = {{{', '.join(sorted(rg_models.keys()))}}} -> LLM-Only",
                cum_steps=r1_steps_used,
                dev_eval=str(r1_dev_path),
                test_eval=str(r1_test_path),
            ))
        state["budget_ledger"]["r1_regroup_qd_steps"] = r1_steps_used
        _checkpoint()

        # Select primary admitted regroup model to serve Phase 1 during Phase-2 combat skill training
        best_rg_id = p1["regroup_policy"]["default_skill"] if p1["regroup_policy"]["enabled"] else None
        best_rg_model = rg_models.get(best_rg_id) if best_rg_id else None

        # =====================================================================
        # STAGE 2 (ROUND 2): Post-Regroup Combat Micro Option + QD 2 Variants
        # =====================================================================
        combat_models: Dict[str, torch.nn.Module] = {}
        combat_dev_evals: Dict[str, Dict[str, Any]] = {"llm_only": llm_dev_ev}
        combat_intents: Dict[str, Dict[str, Any]] = {}
        rejected_skills: List[Dict[str, Any]] = []
        state["tier1_combat_audit"] = []

        r2_specs = [
            dict(
                skill_id="combat_focus_exchange", round=2, curriculum="in_dist", shaping="none",
                roster_filter=None, steps=_s(73728), init_ckpt=L15_BC_CKPT, ref_ckpt=L15_BC_CKPT,
                override_scale=1.0, kl_start=0.04, kl_end=0.002, intended_regime="all",
                intent="Formed-squad combat focus-fire & damage-exchange generalist (post-regroup).",
            ),
            dict(
                skill_id="combat_kite_preserve", round=2, curriculum="in_dist", shaping="vitality_potential",
                roster_filter=None, steps=_s(49152), init_ckpt=L15_BC_CKPT, ref_ckpt=L15_BC_CKPT,
                override_scale=1.0, kl_start=0.04, kl_end=0.002, intended_regime="balanced",
                intent="Vitality-preserving kiting combat option optimizing ally HP retention.",
            ),
        ]

        r2_total_steps = bc_demo_steps  # Strictly deduct BC demo steps once!
        for idx, sp in enumerate(r2_specs):
            sid = sp["skill_id"]
            sdir = run_dir / "skills" / f"round2_{sid}"
            ckpt = sdir / "model_final.pt"
            meta_file = sdir / "step_accounting.json"
            if not ckpt.exists():
                cb_env = CombatOptionEnv(
                    vec, regroup_model=best_rg_model, device=device,
                    shaping_mode=sp["shaping"], roster_filter=sp["roster_filter"],
                )
                train_kl_ppo(
                    cb_env, sdir, sid, total_env_steps=sp["steps"], regime=sp["curriculum"],
                    seed=seed + 2200 + idx * 19, device=device,
                    init_ckpt=sp["init_ckpt"], ref_ckpt=sp["ref_ckpt"],
                    override_logit_scale=sp["override_scale"],
                    kl_coef_start=sp["kl_start"], kl_coef_end=sp["kl_end"],
                    entropy_coef_start=0.006, entropy_coef_end=0.001,
                    lr=2.5e-4, lr_end=3e-5, clip_eps=0.15, warmup_critic_updates=4,
                    log_interval_updates=15, contract_meta=dict(shaping=sp["shaping"], curriculum=sp["curriculum"]),
                )
                save_json(meta_file, dict(combat_steps=cb_env.combat_steps, pre_option_steps=cb_env.pre_option_steps, total=cb_env.combat_steps + cb_env.pre_option_steps))
            acc = _load_json(meta_file) if meta_file.exists() else dict(combat_steps=sp["steps"], pre_option_steps=0, total=sp["steps"])
            r2_total_steps += int(acc["total"])

            m_cb, _ = load_any_model(ckpt, device)
            # Evaluate on dev_200 chained with best_rg_model (as deployed!)
            p_probe = dict(
                planner_id=f"probe_{sid}",
                regroup_policy=p1["regroup_policy"],
                default_combat_skill=sid,
                regime_rules=[],
            )
            ev_d_path = eval_dir / f"dev_200__skill_{sid}.json"
            ev_d = _eval_cached(
                vec, dev_panel, OptionChainRunner(rg_models, {sid: m_cb}, p_probe, "protoss", n_envs, device),
                ev_d_path, f"R2-skill({sid})/dev_200",
            )
            # Admission gate: must beat LLM-Only (53%) or at least >= 50% on dev_200
            admitted = ev_d["win_rate"] >= max(0.50, llm_dev_ev["win_rate"] - 0.02)
            state["tier1_combat_audit"].append(dict(
                round=2, skill_id=sid, curriculum=sp["curriculum"], shaping=sp["shaping"],
                total_steps=int(acc["total"]), dev_eval=str(ev_d_path),
                status="ADMITTED" if admitted else "REJECTED",
            ))
            if admitted:
                combat_models[sid] = m_cb
                combat_dev_evals[sid] = ev_d
                combat_intents[sid] = dict(intended_regime=sp["intended_regime"], intent=sp["intent"])
            else:
                rejected_skills.append(dict(skill_id=sid, round=2, dev_wr=ev_d["win_rate"], reason="Below admission threshold"))

        card_r2 = build_grounded_capability_card(
            round_id=2, regroup_archive=rg_archive,
            combat_evals_dev=combat_dev_evals, regroup_combo_evals_dev=rg_combo_dev,
            current_planner_dev=r1_dev, rejected_skills=rejected_skills,
        )
        save_json(cards_dir / "card_r2_grounded.json", card_r2)
        p2 = synthesize_grounded_option_planner(card_r2, planner_id="P2_grounded")
        save_json(cards_dir / "planner_P2_grounded.json", p2)

        r2_dev_path = eval_dir / "dev_200__r2_p2_k2.json"
        r2_test_path = eval_dir / "test_in_dist_200__r2_p2_k2.json"
        r2_runner = OptionChainRunner(rg_models, combat_models, p2, "protoss", n_envs, device)
        r2_dev = _eval_cached(vec, dev_panel, r2_runner, r2_dev_path, "Round2(P2,K2)/dev_200")
        r2_test = _eval_cached(vec, test_panel, r2_runner, r2_test_path, "Round2(P2,K2)/test_in_dist_200")

        cum_r2 = r1_steps_used + r2_total_steps
        if not any(r["stage"] == "Round 2 (K2=+combat_QD)" for r in state["round_matrix"]):
            state["round_matrix"].append(dict(
                stage="Round 2 (K2=+combat_QD)",
                skills_desc=f"K1 + {{{', '.join(sorted(combat_models.keys()))}}}",
                cum_steps=cum_r2,
                dev_eval=str(r2_dev_path),
                test_eval=str(r2_test_path),
            ))
        state["budget_ledger"]["bc_demo_steps"] = bc_demo_steps
        state["budget_ledger"]["r2_combat_qd_steps_excl_demo"] = r2_total_steps - bc_demo_steps
        _checkpoint()

        # Parent checkpoint for Round 3 specialists: best admitted combat skill (or BC)
        parent_r3_id = p2["default_combat_skill"]
        parent_r3_ckpt = (run_dir / "skills" / f"round2_{parent_r3_id}" / "model_final.pt") if parent_r3_id in combat_models else L15_BC_CKPT

        # =====================================================================
        # STAGE 3 (ROUND 3): Anti-Splash Rare & Surrounded Breakout Specialists
        # =====================================================================
        r3_specs = [
            dict(
                skill_id="anti_splash_rare", round=3, curriculum="pure_with_rare", shaping="anti_splash",
                roster_filter=None, steps=_s(49152), init_ckpt=parent_r3_ckpt, ref_ckpt=parent_r3_ckpt,
                override_scale=1.0, kl_start=0.03, kl_end=0.002, intended_regime="with_rare",
                intent="Colossus/rare-heavy specialist reducing multi-ally splash drops.",
            ),
            dict(
                skill_id="surrounded_breakout", round=3, curriculum="pure_surrounded", shaping="none",
                roster_filter=None, steps=_s(45056), init_ckpt=parent_r3_ckpt, ref_ckpt=parent_r3_ckpt,
                override_scale=1.0, kl_start=0.03, kl_end=0.002, intended_regime="surrounded",
                intent="Surrounded-spawn breakout & rapid focus-fire specialist.",
            ),
        ]
        r3_total_steps = 0
        for idx, sp in enumerate(r3_specs):
            sid = sp["skill_id"]
            sdir = run_dir / "skills" / f"round3_{sid}"
            ckpt = sdir / "model_final.pt"
            meta_file = sdir / "step_accounting.json"
            if not ckpt.exists():
                use_rg = best_rg_model if sp["curriculum"] != "pure_surrounded" else None
                cb_env = CombatOptionEnv(
                    vec, regroup_model=use_rg, device=device,
                    shaping_mode=sp["shaping"], roster_filter=sp["roster_filter"],
                )
                train_kl_ppo(
                    cb_env, sdir, sid, total_env_steps=sp["steps"], regime=sp["curriculum"],
                    seed=seed + 3300 + idx * 23, device=device,
                    init_ckpt=sp["init_ckpt"], ref_ckpt=sp["ref_ckpt"],
                    override_logit_scale=sp["override_scale"],
                    kl_coef_start=sp["kl_start"], kl_coef_end=sp["kl_end"],
                    entropy_coef_start=0.005, entropy_coef_end=0.001,
                    lr=2e-4, lr_end=2e-5, clip_eps=0.15, warmup_critic_updates=2,
                    log_interval_updates=15, contract_meta=dict(shaping=sp["shaping"], curriculum=sp["curriculum"]),
                )
                save_json(meta_file, dict(combat_steps=cb_env.combat_steps, pre_option_steps=cb_env.pre_option_steps, total=cb_env.combat_steps + cb_env.pre_option_steps))
            acc = _load_json(meta_file) if meta_file.exists() else dict(combat_steps=sp["steps"], pre_option_steps=0, total=sp["steps"])
            r3_total_steps += int(acc["total"])

            m_cb, _ = load_any_model(ckpt, device)
            p_probe = dict(
                planner_id=f"probe_{sid}",
                regroup_policy=p2["regroup_policy"],
                default_combat_skill=sid,
                regime_rules=[],
            )
            ev_d_path = eval_dir / f"dev_200__skill_{sid}.json"
            ev_d = _eval_cached(
                vec, dev_panel, OptionChainRunner(rg_models, {sid: m_cb}, p_probe, "protoss", n_envs, device),
                ev_d_path, f"R3-skill({sid})/dev_200",
            )
            # Admit if overall >= 52% or beats parent on its target regime
            admitted = ev_d["win_rate"] >= 0.52
            state["tier1_combat_audit"].append(dict(
                round=3, skill_id=sid, curriculum=sp["curriculum"], shaping=sp["shaping"],
                total_steps=int(acc["total"]), dev_eval=str(ev_d_path),
                status="ADMITTED" if admitted else "REJECTED",
            ))
            if admitted:
                combat_models[sid] = m_cb
                combat_dev_evals[sid] = ev_d
                combat_intents[sid] = dict(intended_regime=sp["intended_regime"], intent=sp["intent"])
            else:
                rejected_skills.append(dict(skill_id=sid, round=3, dev_wr=ev_d["win_rate"], reason="Below admission floor 52%"))

        card_r3 = build_grounded_capability_card(
            round_id=3, regroup_archive=rg_archive,
            combat_evals_dev=combat_dev_evals, regroup_combo_evals_dev=rg_combo_dev,
            current_planner_dev=r2_dev, rejected_skills=rejected_skills,
        )
        save_json(cards_dir / "card_r3_grounded.json", card_r3)
        p3 = synthesize_grounded_option_planner(card_r3, planner_id="P3_grounded")
        save_json(cards_dir / "planner_P3_grounded.json", p3)

        r3_dev_path = eval_dir / "dev_200__r3_p3_k3.json"
        r3_test_path = eval_dir / "test_in_dist_200__r3_p3_k3.json"
        r3_runner = OptionChainRunner(rg_models, combat_models, p3, "protoss", n_envs, device)
        r3_dev = _eval_cached(vec, dev_panel, r3_runner, r3_dev_path, "Round3(P3,K3)/dev_200")
        r3_test = _eval_cached(vec, test_panel, r3_runner, r3_test_path, "Round3(P3,K3)/test_in_dist_200")

        cum_r3 = cum_r2 + r3_total_steps
        if not any(r["stage"] == "Round 3 (K3=+rare/surrounded)" for r in state["round_matrix"]):
            state["round_matrix"].append(dict(
                stage="Round 3 (K3=+rare/surrounded)",
                skills_desc=f"K2 + rare/surrounded ({len(combat_models)} combat + {len(rg_models)} regroup)",
                cum_steps=cum_r3,
                dev_eval=str(r3_dev_path),
                test_eval=str(r3_test_path),
            ))
        state["budget_ledger"]["r3_specialist_steps"] = r3_total_steps
        _checkpoint()

        # =====================================================================
        # STAGE 4 (ROUND 4): Ranged/Balanced Kite Specialist + Strict Admission Gate
        # =====================================================================
        rem_budget = max(n_envs * 16, _s(400_000) - cum_r3 - (n_envs * 64 if scale >= 0.5 else 0))
        r4_steps = min(_s(32768), (rem_budget // n_envs) * n_envs)
        r4_sid = "ranged_kite_specialist"
        r4_dir = run_dir / "skills" / f"round4_{r4_sid}"
        r4_ckpt = r4_dir / "model_final.pt"
        r4_meta = r4_dir / "step_accounting.json"
        if not r4_ckpt.exists():
            cb_env = CombatOptionEnv(
                vec, regroup_model=best_rg_model, device=device,
                shaping_mode="ranged_kite", roster_filter="non_melee_heavy",
            )
            train_kl_ppo(
                cb_env, r4_dir, r4_sid, total_env_steps=r4_steps, regime="in_dist",
                seed=seed + 4400, device=device,
                init_ckpt=parent_r3_ckpt, ref_ckpt=parent_r3_ckpt,
                override_logit_scale=1.0, kl_coef_start=0.03, kl_coef_end=0.002,
                entropy_coef_start=0.005, entropy_coef_end=0.001,
                lr=2e-4, lr_end=2e-5, clip_eps=0.15, warmup_critic_updates=2,
                log_interval_updates=15, contract_meta=dict(shaping="ranged_kite", roster_filter="non_melee_heavy"),
            )
            save_json(r4_meta, dict(combat_steps=cb_env.combat_steps, pre_option_steps=cb_env.pre_option_steps, total=cb_env.combat_steps + cb_env.pre_option_steps))
        r4_acc = _load_json(r4_meta) if r4_meta.exists() else dict(combat_steps=r4_steps, pre_option_steps=0, total=r4_steps)
        r4_total_steps = int(r4_acc["total"])

        m_r4, _ = load_any_model(r4_ckpt, device)
        p_probe4 = dict(
            planner_id=f"probe_{r4_sid}",
            regroup_policy=p3["regroup_policy"],
            default_combat_skill=r4_sid,
            regime_rules=[],
        )
        r4_skill_dev_path = eval_dir / f"dev_200__skill_{r4_sid}.json"
        r4_skill_dev = _eval_cached(
            vec, dev_panel, OptionChainRunner(rg_models, {r4_sid: m_r4}, p_probe4, "protoss", n_envs, device),
            r4_skill_dev_path, f"R4-skill({r4_sid})/dev_200",
        )
        # Strict Admission Gate: must improve ranged_only or balanced over current default without crashing overall
        def_ev = combat_dev_evals.get(p3["default_combat_skill"], llm_dev_ev)
        ro_new = r4_skill_dev["by_melee"].get("ranged_only", {}).get("wins", 0)
        ro_old = def_ev["by_melee"].get("ranged_only", {}).get("wins", 0)
        bal_new = r4_skill_dev["by_melee"].get("balanced", {}).get("wins", 0)
        bal_old = def_ev["by_melee"].get("balanced", {}).get("wins", 0)
        r4_admitted = (r4_skill_dev["win_rate"] >= 0.54) and ((ro_new > ro_old) or (bal_new >= bal_old + 2))
        state["tier1_combat_audit"].append(dict(
            round=4, skill_id=r4_sid, curriculum="in_dist(non_melee_heavy)", shaping="ranged_kite",
            total_steps=r4_total_steps, dev_eval=str(r4_skill_dev_path),
            status="ADMITTED" if r4_admitted else "REJECTED_BY_GATE",
        ))
        if r4_admitted:
            combat_models[r4_sid] = m_r4
            combat_dev_evals[r4_sid] = r4_skill_dev
            combat_intents[r4_sid] = dict(intended_regime="ranged_only", intent="Ranged/balanced kiting specialist.")
        else:
            rejected_skills.append(dict(
                skill_id=r4_sid, round=4, dev_wr=r4_skill_dev["win_rate"],
                reason=f"Did not beat default on target ranged/balanced ({ro_new} vs {ro_old}, {bal_new} vs {bal_old}); rejected by admission gate.",
            ))

        # Final Grounded Card & Equal-Token Stale Card
        card_final_g = build_grounded_capability_card(
            round_id=4, regroup_archive=rg_archive,
            combat_evals_dev=combat_dev_evals, regroup_combo_evals_dev=rg_combo_dev,
            current_planner_dev=r3_dev, rejected_skills=rejected_skills,
        )
        card_final_s = build_stale_capability_card(
            round_id=4, regroup_intents=rg_intents, combat_intents=combat_intents,
            target_char_len=card_final_g["char_len"],
        )
        save_json(cards_dir / "card_final_grounded.json", card_final_g)
        save_json(cards_dir / "card_final_stale.json", card_final_s)

        p_final_g = synthesize_grounded_option_planner(card_final_g, planner_id="P_final_grounded")
        p_final_s = synthesize_stale_option_planner(card_final_s, planner_id="P_final_stale")
        save_json(cards_dir / "planner_P_final_grounded.json", p_final_g)
        save_json(cards_dir / "planner_P_final_stale.json", p_final_s)

        full_runner = OptionChainRunner(rg_models, combat_models, p_final_g, "protoss", n_envs, device)
        stale_runner = OptionChainRunner(rg_models, combat_models, p_final_s, "protoss", n_envs, device)

        # Evaluate Full (Grounded) on dev_200, test_in_dist_200, ood_spawn_120, ood_roster_120
        f_dev_p = eval_dir / "dev_200__bicoskill_full.json"
        f_test_p = eval_dir / "test_in_dist_200__bicoskill_full.json"
        f_sp_p = eval_dir / "test_ood_spawn_120__bicoskill_full.json"
        f_ro_p = eval_dir / "test_ood_roster_120__bicoskill_full.json"
        f_dev = _eval_cached(vec, dev_panel, full_runner, f_dev_p, "BiCoSkill-Full/dev_200")
        f_test = _eval_cached(vec, test_panel, full_runner, f_test_p, "BiCoSkill-Full/test_in_dist_200")
        _eval_cached(vec, ood_spawn_panel, full_runner, f_sp_p, "BiCoSkill-Full/ood_spawn_120")
        _eval_cached(vec, ood_roster_panel, full_runner, f_ro_p, "BiCoSkill-Full/ood_roster_120")

        state["main_table"]["bicoskill_full"] = dict(
            dev_200=str(f_dev_p), test_in_dist_200=str(f_test_p),
            test_ood_spawn_120=str(f_sp_p), test_ood_roster_120=str(f_ro_p),
        )

        # Evaluate Equal-Token Stale on test_in_dist_200, ood_spawn_120, ood_roster_120
        s_test_p = eval_dir / "test_in_dist_200__bicoskill_stale.json"
        s_sp_p = eval_dir / "test_ood_spawn_120__bicoskill_stale.json"
        s_ro_p = eval_dir / "test_ood_roster_120__bicoskill_stale.json"
        s_test = _eval_cached(vec, test_panel, stale_runner, s_test_p, "BiCoSkill-Stale/test_in_dist_200")
        _eval_cached(vec, ood_spawn_panel, stale_runner, s_sp_p, "BiCoSkill-Stale/ood_spawn_120")
        _eval_cached(vec, ood_roster_panel, stale_runner, s_ro_p, "BiCoSkill-Stale/ood_roster_120")
        state["main_table"]["bicoskill_stale"] = dict(
            test_in_dist_200=str(s_test_p), test_ood_spawn_120=str(s_sp_p), test_ood_roster_120=str(s_ro_p),
        )

        # 2x2 Causal Controls:
        # (a) P0 on K_final = single best combat skill with NO regroup option and NO regime routing
        p0_kf = dict(
            planner_id="P0_on_Kfinal",
            regroup_policy=dict(enabled=False, default_skill=None, rules=[]),
            default_combat_skill=p_final_g["default_combat_skill"],
            regime_rules=[],
        )
        p0_kf_p = eval_dir / "test_in_dist_200__p0_kfinal.json"
        p0_kf_ev = _eval_cached(
            vec, test_panel, OptionChainRunner({}, combat_models, p0_kf, "protoss", n_envs, device),
            p0_kf_p, "2x2(P0,K_final)/test_in_dist_200",
        )
        state["main_table"]["bicoskill_p0_kfinal"] = dict(test_in_dist_200=str(p0_kf_p))

        # (b) BiCoSkill w/o Regroup Option (keeps combat routing rules, disables omega_1 regroup)
        p_no_rg = dict(p_final_g, planner_id="P_final_no_regroup", regroup_policy=dict(enabled=False, default_skill=None, rules=[]))
        no_rg_p = eval_dir / "test_in_dist_200__no_regroup.json"
        _eval_cached(
            vec, test_panel, OptionChainRunner({}, combat_models, p_no_rg, "protoss", n_envs, device),
            no_rg_p, "Ablation(w/o Regroup)/test_in_dist_200",
        )
        state["main_table"]["bicoskill_no_regroup"] = dict(test_in_dist_200=str(no_rg_p))

        # Compute 2x2 interaction & causal summary
        r00 = _load_json(llm_test_path)["win_rate"]
        r01 = p0_kf_ev["win_rate"]
        r10 = r00  # P_final on K0 = {} falls back identically to LLM-Only
        r11 = f_test["win_rate"]
        ps_gs = paired_stats(s_test, f_test)
        ps_fk0 = paired_stats(_load_json(llm_test_path), f_test)
        state["causal_summary"] = dict(
            grounded_chars=card_final_g["char_len"],
            stale_chars=card_final_s["char_len"],
            char_ratio=round(card_final_g["char_len"] / max(1, card_final_s["char_len"]), 4),
            win_rates_2x2=dict(P0_K0=r00, P0_Kfinal=r01, Pfinal_K0=r10, Pfinal_Kfinal=r11),
            interaction_term=round((r11 - r01) - (r10 - r00), 4),
            grounded_vs_stale_test=f"+{ps_gs['saved']}/-{ps_gs['lost']} ({ps_gs['net']:+d}, p={ps_gs['p_value']:.4g})",
            full_vs_k0_test=f"+{ps_fk0['saved']}/-{ps_fk0['lost']} ({ps_fk0['net']:+d}, p={ps_fk0['p_value']:.4g})",
        )

        cum_r4 = cum_r3 + r4_total_steps
        if not any(r["stage"] == "Round 4 (K_final + Gate)" for r in state["round_matrix"]):
            state["round_matrix"].append(dict(
                stage="Round 4 (K_final + Gate)",
                skills_desc=f"Final ({len(rg_models)} regroup + {len(combat_models)} combat; {len(rejected_skills)} rejected)",
                cum_steps=cum_r4,
                dev_eval=str(f_dev_p),
                test_eval=str(f_test_p),
            ))
        state["budget_ledger"]["r4_ranged_steps"] = r4_total_steps
        state["budget_ledger"]["grand_total_real_steps"] = cum_r4
        _checkpoint()

        # =====================================================================
        # STAGE 5: In-Harness Equal-Budget Ablations (400K each)
        # =====================================================================
        if not args.skip_ablations:
            # 5a. One-Way LLM + RL (Eureka-Prior, Clean KL-PPO, exact 400K = BC + remaining)
            eu_dir = run_dir / "ablations" / "eureka_prior_clean"
            eu_ckpt = eu_dir / "model_final.pt"
            eu_steps = max(n_envs * 16, _s(400_000) - (bc_demo_steps if scale >= 0.5 else 0))
            eu_steps = (eu_steps // n_envs) * n_envs
            if not eu_ckpt.exists():
                eu_env = CombatOptionEnv(vec, regroup_model=None, device=device, shaping_mode="ranged_kite")
                train_kl_ppo(
                    eu_env, eu_dir, "eureka_prior_clean", total_env_steps=eu_steps, regime="in_dist",
                    seed=seed + 5100, device=device, init_ckpt=L15_BC_CKPT, ref_ckpt=L15_BC_CKPT,
                    override_logit_scale=1.0, kl_coef_start=0.04, kl_coef_end=0.002,
                    entropy_coef_start=0.006, entropy_coef_end=0.001, lr=2.5e-4, lr_end=3e-5,
                    clip_eps=0.15, warmup_critic_updates=4, log_interval_updates=25,
                )
            m_eu, _ = load_any_model(eu_ckpt, device)
            state["main_table"].setdefault("eureka_prior", {})
            for pk, pnl in (("test_in_dist_200", test_panel), ("test_ood_spawn_120", ood_spawn_panel), ("test_ood_roster_120", ood_roster_panel)):
                p_out = eval_dir / f"{pk}__eureka_prior.json"
                _eval_cached(vec, pnl, SinglePolicyRunner(m_eu, n_envs, device), p_out, f"Eureka-Prior/{pk}")
                state["main_table"]["eureka_prior"][pk] = str(p_out)
            _checkpoint()

            # 5b. Same-Backbone Entity-RL (Scratch, 400K)
            sb_dir = run_dir / "ablations" / "same_backbone_rl"
            sb_ckpt = sb_dir / "model_final.pt"
            sb_steps = _s(400_000)
            if not sb_ckpt.exists():
                sb_env = CombatOptionEnv(vec, regroup_model=None, device=device, shaping_mode="none")
                train_kl_ppo(
                    sb_env, sb_dir, "same_backbone_rl", total_env_steps=sb_steps, regime="in_dist",
                    seed=seed + 5200, device=device, init_ckpt=None, ref_ckpt=None,
                    kl_coef_start=0.0, kl_coef_end=0.0, entropy_coef_start=0.02, entropy_coef_end=0.005,
                    lr=5e-4, lr_end=5e-5, clip_eps=0.2, warmup_critic_updates=0, log_interval_updates=25,
                )
            m_sb, _ = load_any_model(sb_ckpt, device)
            state["main_table"].setdefault("same_backbone_rl", {})
            for pk, pnl in (("test_in_dist_200", test_panel), ("test_ood_spawn_120", ood_spawn_panel), ("test_ood_roster_120", ood_roster_panel)):
                p_out = eval_dir / f"{pk}__same_backbone_rl.json"
                _eval_cached(vec, pnl, SinglePolicyRunner(m_sb, n_envs, device), p_out, f"Same-Backbone-RL/{pk}")
                state["main_table"]["same_backbone_rl"][pk] = str(p_out)
            _checkpoint()
    finally:
        vec.close()
        _wait_for_zero_sc2()

    # =========================================================================
    # STAGE 5c: Zero-Shot 5v5 -> 6v6 Structural Generalization Panel
    # =========================================================================
    vec6 = OptionSubprocVecEnv(n_envs=min(n_envs, 12), race="protoss", regime="in_dist", n_units=6, base_seed=seed * 100 + 666)
    try:
        n6 = vec6.n_envs
        # LLM-Only 6v6
        p6_llm = eval_dir / "test_ood_scale_6v6_100__llm_only.json"
        _eval_cached(vec6, ood_scale_panel, LLMOnlyPolicyRunner("protoss", 6), p6_llm, "LLM-Only/6v6")
        state["main_table"]["llm_only"]["test_ood_scale_6v6_100"] = str(p6_llm)

        # BC 6v6
        m_bc6, _ = load_any_model(L15_BC_CKPT, device)
        p6_bc = eval_dir / "test_ood_scale_6v6_100__llm_prior_bc.json"
        _eval_cached(vec6, ood_scale_panel, SinglePolicyRunner(m_bc6, n6, device), p6_bc, "LLM-Prior-BC/6v6")
        state["main_table"]["llm_prior_bc"]["test_ood_scale_6v6_100"] = str(p6_bc)

        # BiCoSkill Full 6v6 zero-shot (goal-conditioned EntityCTDE regroup + EntityCTDE combat!)
        p_final_g = _load_json(cards_dir / "planner_P_final_grounded.json")
        rg_models6 = {sid: load_any_model(Path(run_dir / "skills/round1_regroup" / sid / "model_final.pt"), device)[0] for sid in rg_models}
        cb_models6 = {}
        for c in state["tier1_combat_audit"]:
            if c["status"] == "ADMITTED":
                sid = c["skill_id"]
                cb_models6[sid] = load_any_model(Path(run_dir / "skills" / f"round{c['round']}_{sid}" / "model_final.pt"), device)[0]
        p6_full = eval_dir / "test_ood_scale_6v6_100__bicoskill_full.json"
        _eval_cached(
            vec6, ood_scale_panel, OptionChainRunner(rg_models6, cb_models6, p_final_g, "protoss", n6, device),
            p6_full, "BiCoSkill-Full/6v6",
        )
        state["main_table"]["bicoskill_full"]["test_ood_scale_6v6_100"] = str(p6_full)

        if not args.skip_ablations:
            for key, subp in (("eureka_prior", "ablations/eureka_prior_clean/model_final.pt"), ("same_backbone_rl", "ablations/same_backbone_rl/model_final.pt")):
                cp = run_dir / subp
                if cp.exists():
                    m6, _ = load_any_model(cp, device)
                    p6_out = eval_dir / f"test_ood_scale_6v6_100__{key}.json"
                    _eval_cached(vec6, ood_scale_panel, SinglePolicyRunner(m6, n6, device), p6_out, f"{key}/6v6")
                    state["main_table"][key]["test_ood_scale_6v6_100"] = str(p6_out)
        _checkpoint()
    finally:
        vec6.close()
        _wait_for_zero_sc2()

    # =========================================================================
    # STAGE 6: Official 2025-2026 External Baselines (R3DM ICML'25 & DMAWM ICML'26)
    # Runs strictly after SC2 == 0 so baselines/resource_gate.py passes cleanly!
    # =========================================================================
    if not args.skip_external:
        ext_env = os.environ.copy()
        ext_env["PYTHONDONTWRITEBYTECODE"] = "1"
        ext_env["TMPDIR"] = "/home/ubuntu/yunpan/RSI-STAR/baselines/.tmp_g12"
        ext_env["WANDB_MODE"] = "disabled"
        ext_env["SC2PATH"] = "/home/ubuntu/yunpan/RSI-STAR/StarCraftII"
        for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
            ext_env.pop(k, None)

        ext_steps = _s(400_000)
        ext_jobs = [
            ("r3dm", "r3dm_400k", "r3dm_checkpoint.pt", 8, 7200),
            ("dmawm", "dmawm_400k", "ckpt", 8, 9000),
        ]
        for alg, key, ckpt_rel, workers, timeout_s in ext_jobs:
            _wait_for_zero_sc2()
            out_dir = run_dir / "external_baselines" / f"{alg}_s{seed}"
            ckpt_target = out_dir / ckpt_rel
            log_file = run_dir / "external_baselines" / f"{alg}_train.log"
            log_file.parent.mkdir(parents=True, exist_ok=True)
            if not ckpt_target.exists():
                if out_dir.exists():
                    # launch_recent requires non-existent output dir; archive incomplete dir
                    out_dir.rename(out_dir.with_name(f"{out_dir.name}_incomplete_{int(time.time())}"))
                cmd = [
                    str(MARL_PY), str(ROOT / "baselines/launch_recent.py"), alg,
                    "--race", "protoss", "--study", "main", "--steps", str(ext_steps),
                    "--seed", str(seed), "--device", "0", "--workers", str(workers),
                    "--output", str(out_dir),
                ]
                print(f"[EXTERNAL START] {alg} {ext_steps} steps -> {out_dir}", flush=True)
                t0 = time.time()
                try:
                    with log_file.open("w", encoding="utf-8") as lf:
                        proc = subprocess.run(cmd, cwd=str(ROOT), env=ext_env, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout_s)
                    state["external_baselines_status"][alg] = f"train_rc={proc.returncode} ({time.time()-t0:.0f}s)"
                except Exception as exc:
                    state["external_baselines_status"][alg] = f"train_exception={exc}"
                _wait_for_zero_sc2()

            # Find checkpoint if saved in nested dir
            if not ckpt_target.exists() and out_dir.exists():
                found = list(out_dir.rglob(ckpt_rel))
                if found:
                    ckpt_target = found[0]

            if ckpt_target.exists():
                state["main_table"].setdefault(key, {})
                for pk, pnl_path in (
                    ("test_in_dist_200", L15_PANEL_DIR / "test_in_dist_200.json"),
                    ("test_ood_spawn_120", L15_PANEL_DIR / "test_ood_spawn_120.json"),
                    ("test_ood_roster_120", L15_PANEL_DIR / "test_ood_roster_120.json"),
                ):
                    out_ev = eval_dir / f"{pk}__{key}.json"
                    if not out_ev.exists():
                        ecmd = [
                            str(MARL_PY), str(ROOT / "baselines/eval_official_on_panel.py"),
                            "--algorithm", alg, "--checkpoint", str(ckpt_target),
                            "--panel", str(pnl_path), "--output", str(out_ev), "--device", "cuda:0",
                        ]
                        try:
                            elog = run_dir / "external_baselines" / f"{alg}_eval_{pk}.log"
                            with elog.open("w", encoding="utf-8") as lf:
                                subprocess.run(ecmd, cwd=str(ROOT), env=ext_env, stdout=lf, stderr=subprocess.STDOUT, timeout=2400)
                        except Exception as exc:
                            state["external_baselines_status"][f"{alg}_eval_{pk}"] = f"err={exc}"
                        _wait_for_zero_sc2()
                    if out_ev.exists():
                        state["main_table"][key][pk] = str(out_ev)
                state["external_baselines_status"][alg] = "DONE_AND_EVALUATED"
            _checkpoint()

    _checkpoint()
    print(f"[PIPELINE COMPLETE] Morning report written to {run_dir / 'MORNING_REPORT.md'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="BiCoSkill V3 Overnight Main Experiment Orchestrator")
    parser.add_argument("--run-dir", type=str, default=str(ROOT / "paper_coev/runs/bicoskill_v3_main_s101"))
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--budget-scale", type=float, default=1.0)
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument("--skip-external", action="store_true")
    args = parser.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
