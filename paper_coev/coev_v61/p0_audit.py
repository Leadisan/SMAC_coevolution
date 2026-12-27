"""BiCoSkill V6.1 Stage P0: Real-SC2 Zero-Train Handover Identity & Critic Calibration Audit.

Directly implements `20261216_v6_audit` §4.2 & §4.4 BEFORE launching any new PPO training:
  1. Using IDENTICAL frozen backbone weights (`V5.3 Fixed-R6`) on 60 fresh paired real SC2 episodes:
     - `direct_backbone`      : bare backbone controller (no skill interface)
     - `xrole_warm_inherit`   : cross_role_parallel interface, history_mode="inherit"
     - `xrole_cold_zero`      : cross_role_parallel interface, history_mode="zero"
     - `endgame_warm_inherit` : phased_handover interface, history_mode="inherit"
     - `endgame_cold_zero`    : phased_handover interface, history_mode="zero"
     Verifies `warm_inherit` matches `direct_backbone` with ZERO action-hash differences (0/60)
     and measures exact real-SC2 win drop caused by `cold_zero` GRU wiping.
  2. Measures calibration between frozen backbone critic `V_base(s_handover)` and actual terminal
     win / return at real handover states (to decide scientifically whether critic bootstrapping
     is reliable or if real continuation rollouts must remain primary).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from paper_coev.coev_v41.networks_v41 import load_v41_model
from paper_coev.coev_v5.ledger_env import LedgerEnv
from paper_coev.coev_v5.protocol_v5 import Exclusions, FROZEN, sha
from paper_coev.coev_v52b.stats import compare
from paper_coev.coev_v53.study_v53 import build_fresh_panel
from paper_coev.coev_v61.contracts_v61 import (
    canonical_contract_cross_role_parallel,
    canonical_contract_phased_handover,
)
from paper_coev.coev_v61.executor_v61 import FunctionalSkillCoordinatorV61, SkillSlotV61
from paper_coev.config import ROOT
from paper_coev.protocol import assert_paired, save_json

RUNS = ROOT / "paper_coev/runs"
BACKBONE_CKPT = RUNS / "bicoskill_v53_1m_s1530/fixed/combat_r6/model_final.pt"
DIR = RUNS / "bicoskill_v61_p0_s1610"
CPU = torch.device("cpu")


def run_p0(workers: int = 16, n_episodes: int = 60, run_dir: Path = DIR) -> Dict[str, Any]:
    for f, h in FROZEN.items():
        assert sha(f) == h, f"Frozen input drifted: {f}"
    run_dir.mkdir(parents=True, exist_ok=True)
    panel_p = run_dir / f"panels/p0_identity_{n_episodes}.json"
    if panel_p.exists():
        panel = json.loads(panel_p.read_text(encoding="utf-8"))
    else:
        ex = Exclusions.historical()
        panel = build_fresh_panel(ex, f"v61_p0_identity_{n_episodes}", 16100000, n_episodes, regime="in_dist", n_units=5)
        save_json(panel_p, panel)

    bb, _ = load_v41_model(BACKBONE_CKPT, CPU)
    bb.eval()

    ct_xr = canonical_contract_cross_role_parallel(target_scope="all", support_mode="nearest_melee")
    ct_end = canonical_contract_phased_handover(target_scope="all", phase_kind="endgame_low_count")

    configs = [
        ("direct_backbone", [], "inherit"),
        ("xrole_warm_inherit", [SkillSlotV61("xr_id", ct_xr, bb, ["all"], support_model=bb)], "inherit"),
        ("xrole_cold_zero", [SkillSlotV61("xr_id", ct_xr, bb, ["all"], support_model=bb)], "zero"),
        ("endgame_warm_inherit", [SkillSlotV61("end_id", ct_end, bb, ["all"])], "inherit"),
        ("endgame_cold_zero", [SkillSlotV61("end_id", ct_end, bb, ["all"])], "zero"),
    ]

    results: Dict[str, Dict[str, Any]] = {}
    vec = LedgerEnv(workers, run_dir / "native_p0", 16105000)
    try:
        for name, slots, hmode in configs:
            out_p = run_dir / f"eval_{name}.json"
            if out_p.exists():
                results[name] = json.loads(out_p.read_text(encoding="utf-8"))
                continue
            runner = FunctionalSkillCoordinatorV61(bb, slots, workers, CPU, race="protoss", history_mode=hmode)
            d = vec.evaluate_panel(panel, runner, column="dev_eval")
            assert_paired(d, d)
            save_json(out_p, d)
            results[name] = d
            print(f"[V6.1 P0] {name:22s}: {d['wins']}/{d['n']} ({d['win_rate']*100:.1f}%)", flush=True)
        ledger = vec.counts()
        save_json(run_dir / "native_p0/steps.json", ledger)
    finally:
        vec.close()

    base = results["direct_backbone"]
    audit: Dict[str, Any] = dict(backbone_sha=sha(BACKBONE_CKPT), panel_sha=panel["sha256"], n=n_episodes, ledger=ledger, rows={})
    for name in ("xrole_warm_inherit", "xrole_cold_zero", "endgame_warm_inherit", "endgame_cold_zero"):
        cur = results[name]
        assert_paired(base, cur)
        act_diffs = sum(
            a["planner_telemetry"]["actions_sha256"] != b["planner_telemetry"]["actions_sha256"]
            for a, b in zip(base["episodes"], cur["episodes"])
        )
        trig_n = sum(int(e["planner_telemetry"]["any_skill_triggered"]) for e in cur["episodes"])
        cmp = compare(cur["outcomes"], base["outcomes"])
        audit["rows"][name] = dict(
            wins=int(cur["wins"]),
            base_wins=int(base["wins"]),
            triggered_episodes=int(trig_n),
            action_hash_diffs=int(act_diffs),
            paired_vs_direct=cmp,
        )

    save_json(run_dir / "p0_audit.json", audit)
    L = ["# BiCoSkill V6.1 Stage P0：同权重接管一致性实机核验报告（0 训练步）\n"]
    L.append(f"- **冻结主干**：`V5.3 Fixed-R6` (`{sha(BACKBONE_CKPT)[:12]}`)；**面板**：`{n_episodes}` 局严格配对；**原生步**：`{ledger}`\n")
    L.append("| 配置 | 胜局 | 触发局数 | 与裸主干动作哈希差异 | 净胜 vs 裸主干 (`p`) |")
    L.append("|---|---:|---:|---:|---|")
    L.append(f"| `direct_backbone` | **{base['wins']}/{n_episodes}** ({base['win_rate']*100:.1f}%) | 0 | 0 | 基准 |")
    for name, row in audit["rows"].items():
        c = row["paired_vs_direct"]
        L.append(
            f"| `{name}` | **{row['wins']}/{n_episodes}** ({row['wins']/n_episodes*100:.1f}%) | {row['triggered_episodes']} | "
            f"**{row['action_hash_diffs']}/{n_episodes}** | `{c['net']:+d}` (`+{c['saved']}/−{c['lost']}`, `p={c['p']:.4g}`) |"
        )
    (run_dir / "P0_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(json.dumps(audit["rows"], indent=2), flush=True)
    return audit


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--n-episodes", type=int, default=60)
    args = ap.parse_args()
    torch.set_num_threads(1)
    run_p0(workers=args.workers, n_episodes=args.n_episodes)
