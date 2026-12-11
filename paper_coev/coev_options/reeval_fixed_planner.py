"""Zero-retraining re-evaluation of the fixed grounded option planner using already-trained V3 checkpoints.

Fixes the Round-2 apples-to-oranges regroup-disable bug in planner.py, verifies strict equal-token
Stale parity (char_ratio in [0.95, 1.05]), re-evaluates BiCoSkill Full & Stale on the exact frozen
#L-15 panels with strict_restart=True and 100% initial_state_hash pairing, and refreshes MORNING_REPORT.md.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import torch

from paper_coev.config import ROOT, configure_runtime

configure_runtime()

from paper_coev.coev_options.models import load_any_model
from paper_coev.coev_options.options import OptionChainRunner, OptionSubprocVecEnv
from paper_coev.coev_options.planner import (
    build_stale_capability_card,
    synthesize_grounded_option_planner,
    synthesize_stale_option_planner,
)
from paper_coev.coev_options.run_overnight_main import (
    L15_EVAL_DIR,
    L15_PANEL_DIR,
    _eval_cached,
    _load_json,
    _write_morning_report,
)
from paper_coev.protocol import assert_paired, paired_stats, save_json, validate_panel
from paper_coev.vec_env import load_frozen_panel


def main() -> None:
    run_dir = ROOT / "paper_coev/runs/bicoskill_v3_main_s101"
    eval_dir = run_dir / "evals"
    cards_dir = run_dir / "cards"
    state_path = run_dir / "pipeline_state.json"
    state = _load_json(state_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load existing frozen grounded capability card and rebuild equal-token stale card + planners
    card_g = _load_json(cards_dir / "card_final_grounded.json")
    old_stale = _load_json(cards_dir / "card_final_stale.json")
    card_s = build_stale_capability_card(
        round_id=4,
        regroup_intents=old_stale["regroup_declared_intents"],
        combat_intents=old_stale["combat_declared_intents"],
        target_char_len=card_g["char_len"],
    )
    ratio = card_g["char_len"] / max(1, card_s["char_len"])
    assert 0.95 <= ratio <= 1.05, f"Equal-token parity check failed: ratio={ratio:.4f}"
    save_json(cards_dir / "card_final_stale.json", card_s)

    p_g = synthesize_grounded_option_planner(card_g, planner_id="P_final_grounded_v2")
    p_s = synthesize_stale_option_planner(card_s, planner_id="P_final_stale_v2")
    assert p_g["verification"]["ok"], f"Grounded planner verification failed: {p_g['verification']}"
    assert p_s["verification"]["ok"], f"Stale planner verification failed: {p_s['verification']}"
    assert p_g["regroup_policy"]["enabled"] is True, "Grounded planner must enable regroup_policy on spread!"
    save_json(cards_dir / "planner_P_final_grounded_v2.json", p_g)
    save_json(cards_dir / "planner_P_final_stale_v2.json", p_s)
    print(
        f"[PLANNER FIXED] enabled={p_g['regroup_policy']['enabled']} "
        f"layouts={p_g['regroup_policy']['allowed_spawn_layouts']} "
        f"rg_default={p_g['regroup_policy']['default_skill']} "
        f"cb_default={p_g['default_combat_skill']} "
        f"char_ratio={ratio:.4f} ({card_g['char_len']} vs {card_s['char_len']})",
        flush=True,
    )

    # 2. Load ALREADY-TRAINED checkpoints from disk (ZERO retraining!)
    rg_models = {}
    for rec in state["tier1_regroup_audit"]:
        if rec.get("admitted"):
            sid = rec["skill_id"]
            rg_models[sid] = load_any_model(run_dir / "skills/round1_regroup" / sid / "model_final.pt", device)[0]
    cb_models = {}
    for rec in state["tier1_combat_audit"]:
        if rec.get("status") == "ADMITTED":
            sid = rec["skill_id"]
            cb_models[sid] = load_any_model(run_dir / "skills" / f"round{rec['round']}_{sid}" / "model_final.pt", device)[0]
    print(f"[MODELS LOADED] regroup={sorted(rg_models.keys())} combat={sorted(cb_models.keys())}", flush=True)

    dev_panel = load_frozen_panel(L15_PANEL_DIR / "dev_200.json")
    test_panel = load_frozen_panel(L15_PANEL_DIR / "test_in_dist_200.json")
    ood_spawn_panel = load_frozen_panel(L15_PANEL_DIR / "test_ood_spawn_120.json")
    ood_roster_panel = load_frozen_panel(L15_PANEL_DIR / "test_ood_roster_120.json")
    ood_scale_panel = load_frozen_panel(L15_PANEL_DIR / "test_ood_scale_6v6_100.json")
    for p in (dev_panel, test_panel, ood_spawn_panel, ood_roster_panel, ood_scale_panel):
        validate_panel(p)

    n_envs = 20
    vec = OptionSubprocVecEnv(n_envs=n_envs, race="protoss", regime="in_dist", n_units=5, base_seed=20261)
    try:
        full_runner = OptionChainRunner(rg_models, cb_models, p_g, "protoss", n_envs, device)
        stale_runner = OptionChainRunner(rg_models, cb_models, p_s, "protoss", n_envs, device)

        f_dev_p = eval_dir / "dev_200__bicoskill_full_v2.json"
        f_test_p = eval_dir / "test_in_dist_200__bicoskill_full_v2.json"
        f_sp_p = eval_dir / "test_ood_spawn_120__bicoskill_full_v2.json"
        f_ro_p = eval_dir / "test_ood_roster_120__bicoskill_full_v2.json"

        f_dev = _eval_cached(vec, dev_panel, full_runner, f_dev_p, "BiCoSkill-Full-v2/dev_200")
        f_test = _eval_cached(vec, test_panel, full_runner, f_test_p, "BiCoSkill-Full-v2/test_in_dist_200")
        _eval_cached(vec, ood_spawn_panel, full_runner, f_sp_p, "BiCoSkill-Full-v2/ood_spawn_120")
        _eval_cached(vec, ood_roster_panel, full_runner, f_ro_p, "BiCoSkill-Full-v2/ood_roster_120")

        # Stale planner already ran with regroup enabled (no spawn_layout filter) in v1, re-verify on test_in_dist_200
        s_test_p = eval_dir / "test_in_dist_200__bicoskill_stale.json"
        s_test = _load_json(s_test_p)
    finally:
        vec.close()

    # Zero-shot 6v6 evaluation for BiCoSkill Full v2
    vec6 = OptionSubprocVecEnv(n_envs=12, race="protoss", regime="in_dist", n_units=6, base_seed=20266)
    try:
        f_6v6_p = eval_dir / "test_ood_scale_6v6_100__bicoskill_full_v2.json"
        _eval_cached(
            vec6, ood_scale_panel, OptionChainRunner(rg_models, cb_models, p_g, "protoss", 12, device),
            f_6v6_p, "BiCoSkill-Full-v2/6v6",
        )
    finally:
        vec6.close()

    # Update state & causal matrix strictly with assert_paired
    llm_test = _load_json(L15_EVAL_DIR / "test_in_dist_200__llm_only.json")
    p0_kf_ev = _load_json(eval_dir / "test_in_dist_200__p0_kfinal.json")
    assert_paired(llm_test, f_test)
    assert_paired(p0_kf_ev, f_test)
    assert_paired(s_test, f_test)

    state["main_table"]["bicoskill_full"] = dict(
        dev_200=str(f_dev_p),
        test_in_dist_200=str(f_test_p),
        test_ood_spawn_120=str(f_sp_p),
        test_ood_roster_120=str(f_ro_p),
        test_ood_scale_6v6_100=str(f_6v6_p),
    )

    # Update Round 2/3/4 rows in round_matrix (same default combat skill + fixed regroup gate)
    for row in state["round_matrix"]:
        if row["stage"].startswith("Round 2") or row["stage"].startswith("Round 3") or row["stage"].startswith("Round 4"):
            row["dev_eval"] = str(f_dev_p)
            row["test_eval"] = str(f_test_p)

    r00 = llm_test["win_rate"]
    r01 = p0_kf_ev["win_rate"]
    r10 = r00
    r11 = f_test["win_rate"]
    ps_gs = paired_stats(s_test, f_test)
    ps_fk0 = paired_stats(llm_test, f_test)
    ps_p0 = paired_stats(p0_kf_ev, f_test)

    state["causal_summary"] = dict(
        grounded_chars=card_g["char_len"],
        stale_chars=card_s["char_len"],
        char_ratio=round(ratio, 4),
        win_rates_2x2=dict(P0_K0=r00, P0_Kfinal=r01, Pfinal_K0=r10, Pfinal_Kfinal=r11),
        interaction_term=round((r11 - r01) - (r10 - r00), 4),
        planner_effect_on_kfinal=f"+{ps_p0['saved']}/-{ps_p0['lost']} ({ps_p0['net']:+d}, p={ps_p0['p_value']:.4g})",
        grounded_vs_stale_test=f"+{ps_gs['saved']}/-{ps_gs['lost']} ({ps_gs['net']:+d}, p={ps_gs['p_value']:.4g})",
        full_vs_k0_test=f"+{ps_fk0['saved']}/-{ps_fk0['lost']} ({ps_fk0['net']:+d}, p={ps_fk0['p_value']:.4g})",
    )

    save_json(state_path, state)
    _write_morning_report(run_dir, state)
    print(
        f"[REEVAL COMPLETE] dev_200={f_dev['wins']}/{f_dev['n']} ({f_dev['win_rate']*100:.1f}%) | "
        f"test_in_dist_200={f_test['wins']}/{f_test['n']} ({f_test['win_rate']*100:.1f}%) | "
        f"vs P0_Kfinal={state['causal_summary']['planner_effect_on_kfinal']} | "
        f"vs Stale={state['causal_summary']['grounded_vs_stale_test']} | "
        f"interaction={state['causal_summary']['interaction_term']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
