"""BiCoSkill V6.2 Stage P0: Multi-Skill Identity Gate + Team-Successor & Delta-V Controlled Proof.

Directly implements GPT's `20261217_v61_audit` §6 Stage ① & `PLAN_OVERLAP.md` Step 1:
  - P0-A (Zero-Train Multi-Skill Identity Gate, 60 paired eps):
      Verifies that:
        1. `ContextSkillCoordinatorV62(AB)` matches V6.1 `FunctionalSkillCoordinatorV61(AB)` with 0/60 action diffs.
        2. Nesting an identical-weight `opening_pre` skill before `AB` (`reset_successor_gru=False`)
           produces 0/60 action diffs vs `AB` (exact entry + exit + downstream `AB` re-trigger identity!).
        3. Isolates the exact effect of `reset_successor_gru=True` vs `False` on identical weights.
  - P0-B (Controlled Team-Successor + Counterfactual Delta-V Training Proof, 240K matched total native steps):
      Exact same parent library (`BB`, `p1_xrole_P`, `p1_xrole_S`), exact same `opening_pre` contract,
      exact same seed, exact same total native budget (INCLUDING counterfactual bank scan!):
        * Control   (`rally_bb_raw`): V6.1-style bare `BB` continuation, no Delta-V, no Phase-1 local warm-up.
        * Treatment (`rally_team_dv`): V6.2 true `AB` team-successor continuation + 240-ep counterfactual bank
                                       + Delta-V (+1.0 rescue / -1.2 broken win) + 36K Phase-1 local warm-up.
      Evaluates `BB`, `A`, `AB`, `rally_bb_raw -> AB`, `rally_team_dv -> AB` on fresh disjoint
      `dev_explore_150` AND `dev_confirm_150`!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch

from paper_coev.coev_v41.networks_v41 import load_v41_model
from paper_coev.coev_v5.ledger_env import LedgerEnv
from paper_coev.coev_v5.protocol_v5 import Exclusions, FROZEN, sha
from paper_coev.coev_v52b.stats import compare
from paper_coev.coev_v53.study_v53 import build_fresh_panel, wilson_ci
from paper_coev.coev_v61.contracts_v61 import (
    CELLS,
    canonical_contract_cross_role_parallel,
    canonical_contract_opening_pre,
    opening_cell_from_label,
)
from paper_coev.coev_v61.executor_v61 import FunctionalSkillCoordinatorV61, SkillSlotV61
from paper_coev.coev_v62.context_dsl import (
    compute_four_category_overlap,
    default_when_predicate,
    summarize_precall_feature_splits,
)
from paper_coev.coev_v62.coordinator_v62 import ContextSkillCoordinatorV62, RegisteredSkillV62
from paper_coev.coev_v62.team_trainer_v62 import (
    TeamAwareSkillTrainEnvV62,
    scan_counterfactual_bank,
    train_functional_skill_ppo_v62,
)
from paper_coev.config import ROOT
from paper_coev.protocol import assert_paired, save_json, validate_panel

RUNS = ROOT / "paper_coev/runs"
BACKBONE_CKPT = RUNS / "bicoskill_v53_1m_s1530/fixed/combat_r6/model_final.pt"
V61_DIR = RUNS / "bicoskill_v61_p1p3_s1620"
P1_PRIM_CKPT = V61_DIR / "skills/p1_xrole/primary/model_final.pt"
P1_SUPP_CKPT = V61_DIR / "skills/p1_xrole/support/model_final.pt"
OUT_DIR = RUNS / "bicoskill_v62_p0_s1710"
CPU = torch.device("cpu")

TOTAL_BUDGET_NATIVE = 240_000
LOCAL_WARMUP_NATIVE = 36_000
BANK_SIZE = 240


def read(p: Path) -> Any:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load_v41(p: Path, device: torch.device = CPU) -> torch.nn.Module:
    return load_v41_model(p, device)[0].eval()


def p1_xrole_contract() -> Dict[str, Any]:
    c = canonical_contract_cross_role_parallel(target_scope="balanced", support_mode="nearest_melee")
    c["skill_name"] = "p1_xrole_peel_screen"
    return c


def p0_rally_contract() -> Dict[str, Any]:
    c = canonical_contract_opening_pre(target_scope="spread_balanced")
    c["skill_name"] = "v62_p0_opening_rally"
    c["focused_workers"] = 12
    c["trigger"]["min_spread"] = 10.0
    c["trigger"]["max_spread"] = 40.0
    c["trigger"]["rally_radius"] = 4.5
    c["trigger"]["max_window_steps"] = 16
    c["reward_weights"] = dict(w_team_outcome=1.5, w_spacing_or_rally=1.2, w_survival_hp=0.5, w_focus_damage=0.2)
    c["handover"] = dict(reset_successor_gru=False, exit_on_contact=True, max_hp_drop_abort=0.20)
    return c


def rule_ab_balanced() -> Dict[str, Any]:
    return dict(
        rule_id="ab_balanced",
        skill_id="p1_xrole_peel_screen",
        support_mode="nearest_melee",
        reset_successor_gru=False,
        when=default_when_predicate(["compact_balanced", "spread_balanced"]),
    )


def rule_a_balanced() -> Dict[str, Any]:
    return dict(
        rule_id="a_balanced",
        skill_id="p1_xrole_peel_screen",
        support_mode="none",
        reset_successor_gru=False,
        when=default_when_predicate(["compact_balanced", "spread_balanced"]),
    )


def rule_rally_spread_bal(skill_id: str, reset_gru: bool = False) -> Dict[str, Any]:
    return dict(
        rule_id=f"rally_{skill_id}",
        skill_id=skill_id,
        support_mode="none",
        reset_successor_gru=bool(reset_gru),
        when=default_when_predicate(["spread_balanced"]),
    )


def build_base_registry(device: torch.device = CPU) -> Dict[str, RegisteredSkillV62]:
    c1 = p1_xrole_contract()
    return {
        "p1_xrole_peel_screen": RegisteredSkillV62(
            "p1_xrole_peel_screen", c1, load_v41(P1_PRIM_CKPT, device), load_v41(P1_SUPP_CKPT, device)
        )
    }


def eval_v62(
    vec: LedgerEnv,
    panel: Dict[str, Any],
    reg: Dict[str, RegisteredSkillV62],
    rules: Sequence[Dict[str, Any]],
    column: str = "dev_eval",
) -> Dict[str, Any]:
    bb = load_v41(BACKBONE_CKPT, CPU)
    coord = ContextSkillCoordinatorV62(bb, reg, rules, vec.n_envs, CPU, race="protoss", history_mode="inherit")
    d = vec.evaluate_panel(panel, coord, column=column)
    assert_paired(d, d)
    if d["panel_sha256"] != panel["sha256"]:
        raise RuntimeError("panel sha mismatch")
    return d


def run_p0(device: torch.device, workers: int = 16, out_dir: Path = OUT_DIR) -> Dict[str, Any]:
    for f, h in FROZEN.items():
        if sha(f) != h:
            raise RuntimeError(f"Frozen file drifted: {f}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Freeze fresh disjoint panels for P0
    p0_id_p = out_dir / "panels/p0_identity_60.json"
    exp_p = out_dir / "panels/p0_dev_explore_150.json"
    conf_p = out_dir / "panels/p0_dev_confirm_150.json"
    if not (p0_id_p.exists() and exp_p.exists() and conf_p.exists()):
        ex = Exclusions.historical()
        p_id = build_fresh_panel(ex, "v62_p0_identity_60", 17100000, 60, regime="in_dist", n_units=5)
        p_exp = build_fresh_panel(ex, "v62_p0_dev_explore_150", 17101000, 150, regime="in_dist", n_units=5)
        p_conf = build_fresh_panel(ex, "v62_p0_dev_confirm_150", 17102000, 150, regime="in_dist", n_units=5)
        save_json(p0_id_p, p_id)
        save_json(exp_p, p_exp)
        save_json(conf_p, p_conf)
    p_id = validate_panel(read(p0_id_p))
    p_exp = validate_panel(read(exp_p))
    p_conf = validate_panel(read(conf_p))

    # =====================================================================
    # P0-A: Zero-Train Multi-Skill Identity Gate (60 paired episodes)
    # =====================================================================
    id_res_p = out_dir / "p0a_identity.json"
    if not id_res_p.exists():
        bb_cpu = load_v41(BACKBONE_CKPT, CPU)
        c1 = p1_xrole_contract()
        c_pre = p0_rally_contract()
        c_pre_id = dict(c_pre, skill_name="rally_identity_bb")
        reg_id = build_base_registry(CPU)
        reg_id["rally_identity_bb"] = RegisteredSkillV62("rally_identity_bb", c_pre_id, bb_cpu, None)

        vec = LedgerEnv(workers, out_dir / "native_p0a", 17105000)
        try:
            # 1) V6.1 AB reference
            slot_v61 = SkillSlotV61(
                "p1_xrole_peel_screen",
                c1,
                load_v41(P1_PRIM_CKPT, CPU),
                ["balanced"],
                support_model=load_v41(P1_SUPP_CKPT, CPU),
                override_support_mode="nearest_melee",
                priority=0,
            )
            r_v61 = FunctionalSkillCoordinatorV61(bb_cpu, [slot_v61], workers, CPU, race="protoss", history_mode="inherit")
            ev_v61_ab = vec.evaluate_panel(p_id, r_v61, column="dev_eval")

            # 2) V6.2 AB
            ev_v62_ab = eval_v62(vec, p_id, reg_id, [rule_ab_balanced()], "dev_eval")
            # 3) V6.2 nested identical-weight opening_pre -> AB (reset_gru=False)
            ev_warm = eval_v62(vec, p_id, reg_id, [rule_rally_spread_bal("rally_identity_bb", False), rule_ab_balanced()], "dev_eval")
            # 4) V6.2 nested identical-weight opening_pre -> AB (reset_gru=True)
            ev_rst = eval_v62(vec, p_id, reg_id, [rule_rally_spread_bal("rally_identity_bb", True), rule_ab_balanced()], "dev_eval")
            led_id = vec.counts()
        finally:
            vec.close()

        def _diff(ev_ref, ev_cur):
            assert_paired(ev_ref, ev_cur)
            ad = sum(
                a["planner_telemetry"]["actions_sha256"] != b["planner_telemetry"]["actions_sha256"]
                for a, b in zip(ev_ref["episodes"], ev_cur["episodes"])
            )
            tr = sum(
                1
                for e in ev_cur["episodes"]
                if any(h["slot_id"] == "rally_identity_bb" for h in e["planner_telemetry"].get("skill_events", []))
            )
            return dict(
                wins=ev_cur["wins"],
                n=ev_cur["n"],
                action_hash_diffs=int(ad),
                rally_triggers=int(tr),
                paired_vs_ref=compare(ev_cur["outcomes"], ev_ref["outcomes"]),
            )

        id_summary = dict(
            panel_sha=p_id["sha256"],
            ledger=led_id,
            v61_ab_wins=ev_v61_ab["wins"],
            v62_ab_vs_v61_ab=_diff(ev_v61_ab, ev_v62_ab),
            v62_rally_warm_vs_v62_ab=_diff(ev_v62_ab, ev_warm),
            v62_rally_reset_vs_v62_ab=_diff(ev_v62_ab, ev_rst),
        )
        save_json(id_res_p, id_summary)
        print(
            f"[V6.2 P0-A] v62_ab vs v61_ab diffs={id_summary['v62_ab_vs_v61_ab']['action_hash_diffs']}/60 | "
            f"nested_warm diffs={id_summary['v62_rally_warm_vs_v62_ab']['action_hash_diffs']}/60 (triggers={id_summary['v62_rally_warm_vs_v62_ab']['rally_triggers']}) | "
            f"nested_reset diffs={id_summary['v62_rally_reset_vs_v62_ab']['action_hash_diffs']}/60",
            flush=True,
        )
    id_summary = read(id_res_p)
    if id_summary["v62_ab_vs_v61_ab"]["action_hash_diffs"] != 0 or id_summary["v62_rally_warm_vs_v62_ab"]["action_hash_diffs"] != 0:
        raise RuntimeError(f"P0-A Identity Gate FAILED! {id_summary}")

    # =====================================================================
    # P0-B: Controlled Team-Successor + Counterfactual Delta-V Proof
    # =====================================================================
    c_rally = p0_rally_contract()
    save_json(out_dir / "p0_rally_contract.json", c_rally)

    # 1) Control: bare BB continuation, no Delta-V, no local warm-up (exact V6.1 recipe, 240K native steps)
    ctrl_rec_p = out_dir / "skills/rally_bb_raw/receipt.json"
    if not ctrl_rec_p.exists():
        bb_gpu = load_v41(BACKBONE_CKPT, device)
        vec = LedgerEnv(workers, out_dir / "native_train_ctrl", 17120001)
        try:
            env = TeamAwareSkillTrainEnvV62(
                vec,
                bb_gpu,
                c_rally,
                successor_registry={},
                successor_rules=[],
                counterfactual_bank=None,
                delta_v_weight=0.0,
                coord_cost_weight=0.0,
                device=device,
                seed=17120000,
            )
            tr = train_functional_skill_ppo_v62(
                env,
                BACKBONE_CKPT,
                out_dir / "skills/rally_bb_raw",
                "p0_ctrl_bb_raw",
                total_skill_steps=131_072,
                max_total_native_steps=TOTAL_BUDGET_NATIVE,
                local_warmup_native_steps=0,
                seed=17120000,
                device=device,
            )
            led = vec.counts()
        finally:
            vec.close()
        save_json(ctrl_rec_p, dict(tag="rally_bb_raw", ckpt=tr["ckpt"], final_sha=tr["final_sha"], ledger=led, total_native_steps=sum(led.values()), audit=tr["audit"]))
    ctrl_rec = read(ctrl_rec_p)

    # 2) Treatment: TRUE AB team successor + 240-ep counterfactual bank + Delta-V + 36K local warm-up (exact 240K total!)
    trt_rec_p = out_dir / "skills/rally_team_dv/receipt.json"
    if not trt_rec_p.exists():
        bb_gpu = load_v41(BACKBONE_CKPT, device)
        reg_gpu = build_base_registry(device)
        ab_rules = [rule_ab_balanced()]
        vec = LedgerEnv(workers, out_dir / "native_train_trt", 17120001)
        try:
            bank = scan_counterfactual_bank(
                vec,
                bb_gpu,
                reg_gpu,
                ab_rules,
                c_rally["target_scope"],
                bank_size=BANK_SIZE,
                seed=17125000,
                device=device,
            )
            save_json(
                out_dir / "skills/rally_team_dv/bank_summary.json",
                {k: v for k, v in bank.items() if k not in ("fail_bank", "win_bank", "all_bank")},
            )
            print(
                f"[V6.2 P0-B Bank] scanned={bank['bank_size']} (fail={bank['n_fail']}, win={bank['n_win']}, inc_wr={bank['inc_win_rate']*100:.1f}%) in {bank['steps_scanned']:,} native steps",
                flush=True,
            )
            rem_native = max(60_000, TOTAL_BUDGET_NATIVE - int(bank["steps_scanned"]))
            env = TeamAwareSkillTrainEnvV62(
                vec,
                bb_gpu,
                c_rally,
                successor_registry=reg_gpu,
                successor_rules=ab_rules,
                counterfactual_bank=bank,
                fail_sample_prob=0.60,
                delta_v_weight=1.0,
                coord_cost_weight=0.015,
                device=device,
                seed=17120000,
            )
            tr = train_functional_skill_ppo_v62(
                env,
                BACKBONE_CKPT,
                out_dir / "skills/rally_team_dv",
                "p0_trt_team_dv",
                total_skill_steps=131_072,
                max_total_native_steps=rem_native,
                local_warmup_native_steps=LOCAL_WARMUP_NATIVE,
                seed=17120000,
                device=device,
            )
            led = vec.counts()
        finally:
            vec.close()
        save_json(
            trt_rec_p,
            dict(
                tag="rally_team_dv",
                ckpt=tr["ckpt"],
                final_sha=tr["final_sha"],
                bank_steps=int(bank["steps_scanned"]),
                ledger=led,
                total_native_steps=sum(led.values()),
                audit=tr["audit"],
            ),
        )
    trt_rec = read(trt_rec_p)

    # 3) Evaluate all 5 plans strictly paired on fresh `dev_explore_150` AND independent `dev_confirm_150`
    reg_eval = build_base_registry(CPU)
    reg_eval["rally_bb_raw"] = RegisteredSkillV62("rally_bb_raw", dict(c_rally, skill_name="rally_bb_raw"), load_v41(Path(ctrl_rec["ckpt"]), CPU), None)
    reg_eval["rally_team_dv"] = RegisteredSkillV62("rally_team_dv", dict(c_rally, skill_name="rally_team_dv"), load_v41(Path(trt_rec["ckpt"]), CPU), None)

    plans = {
        "BB": [],
        "A": [rule_a_balanced()],
        "AB": [rule_ab_balanced()],
        "RALLY_BB_RAW_AB": [rule_rally_spread_bal("rally_bb_raw", False), rule_ab_balanced()],
        "RALLY_TEAM_DV_AB": [rule_rally_spread_bal("rally_team_dv", False), rule_ab_balanced()],
    }

    eval_dir = out_dir / "evals"
    eval_dir.mkdir(exist_ok=True)
    needed = [
        (pk, pnl, name)
        for pk, pnl in (("explore_150", p_exp), ("confirm_150", p_conf))
        for name in plans
        if not (eval_dir / f"{pk}_{name}.json").exists()
    ]
    if needed:
        vec = LedgerEnv(workers, out_dir / "native_p0b_eval", 17130000)
        try:
            for pk, pnl, name in needed:
                d = eval_v62(vec, pnl, reg_eval, plans[name], "dev_eval")
                save_json(eval_dir / f"{pk}_{name}.json", d)
                print(f"[V6.2 P0-B {pk}] {name:18s}: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
            save_json(out_dir / "native_p0b_eval/steps.json", vec.counts())
        finally:
            vec.close()

    # 4) Build comprehensive P0 report with local metrics, 4-category overlap, and pre-call feature splits
    L = ["# BiCoSkill V6.2 Stage P0：多技能热交接一致性与团队续跑+Delta-V 实证报告\n"]
    L.append(f"- **P0-A 零训练身份门控**：`v62_ab vs v61_ab = {id_summary['v62_ab_vs_v61_ab']['action_hash_diffs']}/60`；`nested_warm_rally -> AB = {id_summary['v62_rally_warm_vs_v62_ab']['action_hash_diffs']}/60`（触发 `{id_summary['v62_rally_warm_vs_v62_ab']['rally_triggers']}` 局）；`nested_reset_rally -> AB = {id_summary['v62_rally_reset_vs_v62_ab']['action_hash_diffs']}/60`（净胜 `{id_summary['v62_rally_reset_vs_v62_ab']['paired_vs_ref']['net']:+d}`）")
    L.append(f"- **P0-B 严格等总原生步训练账本**：`rally_bb_raw = {ctrl_rec['total_native_steps']:,}` 步（技能步 `{ctrl_rec['audit']['active_skill_steps']:,}`）；`rally_team_dv = {trt_rec['total_native_steps']:,}` 步（含银行扫描 `{trt_rec['bank_steps']:,}` 步 + 技能步 `{trt_rec['audit']['active_skill_steps']:,}`，训练期救回/破坏 `+{trt_rec['audit']['rescued_inc_losses']}/−{trt_rec['audit']['broken_inc_wins']}`）\n")

    summary_out: Dict[str, Any] = dict(p0a=id_summary, ctrl=ctrl_rec, trt=trt_rec, panels={})

    for pk in ("explore_150", "confirm_150"):
        evs = {name: read(eval_dir / f"{pk}_{name}.json") for name in plans}
        ab_ev = evs["AB"]
        in_m = np.array([opening_cell_from_label(e["opening_regime"]) == "spread_balanced" for e in ab_ev["episodes"]], dtype=bool)

        L.append(f"## 面板 `{pk}`（总 150 局，`spread_balanced` = {int(in_m.sum())} 局）")
        L.append("| 方案 | 全集胜局 | `spread_balanced` 胜局 | vs `AB` 净胜（救回/丢掉, $p$） | 集结局部达标 | 平均步数 / 降散率 |")
        L.append("|---|---:|---:|---|---:|---|")
        for name in ("BB", "A", "AB", "RALLY_BB_RAW_AB", "RALLY_TEAM_DV_AB"):
            e = evs[name]
            c_all = compare(e["outcomes"], ab_ev["outcomes"])
            in_w = int(np.asarray(e["outcomes"])[in_m].sum())
            loc_str, dur_str = "—", "—"
            if "RALLY" in name:
                sid = "rally_bb_raw" if "RAW" in name else "rally_team_dv"
                rev = [h for ep in e["episodes"] for h in ep["planner_telemetry"].get("skill_events", []) if h["slot_id"] == sid]
                if rev:
                    lsr = sum(int(h["local_success"]) for h in rev) / len(rev)
                    conv = sum(1 for h in rev if h["exit_reason"] == "rally_converged")
                    loc_str = f"{lsr*100:.1f}% (conv={conv}/{len(rev)})"
                    dur_str = f"{np.mean([h['duration'] for h in rev]):.1f} / {np.mean([h['spread_reduction'] for h in rev]):+.2f}"
            L.append(
                f"| `{name}` | **{e['wins']}/{e['n']}** ({e['win_rate']*100:.1f}%) | **{in_w}/{int(in_m.sum())}** | "
                f"`{c_all['net']:+d}` (`+{c_all['saved']}/−{c_all['lost']}`, $p={c_all['p']:.4g}$) | {loc_str} | {dur_str} |"
            )

        c_trt_vs_ctrl = compare(evs["RALLY_TEAM_DV_AB"]["outcomes"], evs["RALLY_BB_RAW_AB"]["outcomes"])
        ov_ctrl = compute_four_category_overlap({k: evs[k] for k in ("BB", "A", "AB", "RALLY_BB_RAW_AB")}, newest_key="RALLY_BB_RAW_AB")
        ov_trt = compute_four_category_overlap({k: evs[k] for k in ("BB", "A", "AB", "RALLY_TEAM_DV_AB")}, newest_key="RALLY_TEAM_DV_AB")
        splits_trt = summarize_precall_feature_splits(ab_ev, evs["RALLY_TEAM_DV_AB"], ["spread_balanced"])
        L.append(f"\n- **`RALLY_TEAM_DV_AB` vs `RALLY_BB_RAW_AB`**：净胜 `{c_trt_vs_ctrl['net']:+d}` (`+{c_trt_vs_ctrl['saved']}/−{c_trt_vs_ctrl['lost']}`, `{c_trt_vs_ctrl['pp']:+.2f} pp`, $p={c_trt_vs_ctrl['p']:.4g}$)")
        L.append(f"- **四类局面重叠（`BB/A/AB + RALLY_TEAM_DV`）**：`all_solve={ov_trt['counts']['all_solve']}`，`partial={ov_trt['counts']['partial_solve']}`，`new_only={ov_trt['counts']['new_only_solve']}`，`common_fail={ov_trt['counts']['common_fail']}`，`union_all={ov_trt['union_wins']}/150 ({ov_trt['union_win_rate']*100:.1f}%)`（对照组 `new_only={ov_ctrl['counts']['new_only_solve']}`，`union_all={ov_ctrl['union_wins']}/150`）\n")
        summary_out["panels"][pk] = dict(
            trt_vs_ctrl=c_trt_vs_ctrl,
            trt_vs_ab=compare(evs["RALLY_TEAM_DV_AB"]["outcomes"], ab_ev["outcomes"]),
            ctrl_vs_ab=compare(evs["RALLY_BB_RAW_AB"]["outcomes"], ab_ev["outcomes"]),
            overlap_trt=ov_trt,
            overlap_ctrl=ov_ctrl,
            precall_splits_trt=splits_trt,
        )

    (out_dir / "P0_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    save_json(out_dir / "p0_summary.json", summary_out)
    print(f"[V6.2 P0] Report written to {out_dir / 'P0_REPORT.md'}", flush=True)
    return summary_out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    torch.set_num_threads(1)
    dev = torch.device(args.device if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    run_p0(dev, workers=args.workers, out_dir=OUT_DIR)
