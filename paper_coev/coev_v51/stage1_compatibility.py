"""BiCoSkill V5.1 Stage 1 (Steps 1A, 1B, 1C): Zero-Training Skill Compatibility & Geometry Audit.

Implements GPT's 2026-12-13 causal audit (REVIEW.md Section 5 & next_experiments.csv rows 1A/1B/1C):
  - Fresh disjoint 120-episode natural dev panel (`v51_dev_compat_120`), strictly excluded from all
    historical panels (including P3's sealed blind tests and dev panels).
  - Block 1A (6 x 120 = 720 games): {no_rg, F11_R2_rg, F11_R3_rg} x {F11_R2_general, +F11_R3_specialist}
    at exact deployment gate (spread, 7 <= real_init_dist <= 12, early_contact_handover=True, reset_gru).
  - Block 1B (4 x 120 = 480 games): {F00_R3_general, F10_R3_general} x {no_rg, shared_R1_rg (dist<=12)}
    on the exact same 120 episodes.
  - Block 1C (4 x spread_subset): Tests max_dist=99 vs 12 and clipped_west vs team_centroid geometry
    on the spread subset (highlighting real_init_dist > 12 openings) to separate true handover decay
    from threshold/geometric bias.

Zero new training steps (`demo = skill_train = pre_option = combat = 0`), native step ledger tracked,
per-episode telemetry (real in-game distances, weight SHA-256, trigger/handover/vit-loss, action hash),
strict paired McNemar + 50,000-resample paired bootstrap interaction CIs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from paper_coev.coev_options.options import extract_ally_xy_vit, rally_goal_from_xy
from paper_coev.coev_v41.networks_v41 import load_v41_model
from paper_coev.coev_v5.ledger_env import COLUMNS, LedgerEnv, handover, read_journal, regroup_task
from paper_coev.coev_v5.protocol_v5 import FROZEN, Exclusions, _identity, candidates, sha
from paper_coev.config import ROOT
from paper_coev.protocol import assert_paired, case_to_spec, digest, paired_stats, validate_panel
from paper_coev.vec_env import classify_opening_regime, extract_public_step_info


def wilson_ci(wins: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * ((p * (1.0 - p) / n + z * z / (4.0 * n * n)) ** 0.5)
    return (max(0.0, center - half), min(1.0, center + half))

P3_RUN = ROOT / "paper_coev" / "runs" / "bicoskill_v5_p3_s1230"

FROZEN_V5_P3_WEIGHTS: Dict[str, Path] = {
    "shared_R1_regroup": P3_RUN / "shared" / "regroup_r1" / "model_final.pt",
    "F11_R2_regroup": P3_RUN / "branches" / "F11" / "regroup_r2" / "model_final.pt",
    "F11_R3_regroup": P3_RUN / "branches" / "F11" / "regroup_r3" / "model_final.pt",
    "F11_R2_general": P3_RUN / "branches" / "F11" / "combat_r2" / "model_final.pt",
    "F11_R3_specialist": P3_RUN / "branches" / "F11" / "combat_r3" / "model_final.pt",
    "F00_R3_general": P3_RUN / "branches" / "F00" / "combat_r3" / "model_final.pt",
    "F10_R3_general": P3_RUN / "branches" / "F10" / "combat_r3" / "model_final.pt",
}


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def verify_frozen_inputs() -> Dict[str, Any]:
    for p, expected in FROZEN.items():
        actual = sha(p)
        if actual != expected:
            raise RuntimeError(f"Frozen file modified: {p} ({actual} != {expected})")
    weights_meta: Dict[str, Dict[str, str]] = {}
    for name, path in FROZEN_V5_P3_WEIGHTS.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing P3 checkpoint {name}: {path}")
        weights_meta[name] = dict(path=str(path), sha256=sha(path))
    return dict(frozen={str(k.relative_to(ROOT)): v for k, v in FROZEN.items()}, weights=weights_meta)


def build_fresh_dev_panel(panel_path: Path, n_episodes: int, seed: int) -> Tuple[Dict[str, Any], Dict[str, str]]:
    if panel_path.exists():
        panel = validate_panel(json.loads(panel_path.read_text()))
        if panel["n_episodes"] != n_episodes:
            raise ValueError(f"Cached panel {panel_path} has {panel['n_episodes']} != {n_episodes}")
        return panel, {}

    excl = Exclusions.historical(active=panel_path.parent)
    seen_local = set()
    cases: List[Dict[str, Any]] = []
    for c in candidates("v51_dev_compat_120", seed, n_episodes * 40):
        if excl.contains(c):
            continue
        k = _identity(case_to_spec(c))
        if k in seen_local:
            continue
        seen_local.add(k)
        excl.add(c)
        c["ep_idx"] = len(cases)
        cases.append(c)
        if len(cases) >= n_episodes:
            break
    if len(cases) < n_episodes:
        raise RuntimeError(f"Could not sample {n_episodes} unique fresh cases (got {len(cases)})")

    panel = validate_panel(
        dict(
            schema="paired-smacv2-panels-v1",
            study="bicoskill_v51",
            suite="v51_dev_compat_120",
            race="protoss",
            regime="in_dist",
            n_units=5,
            seed=seed,
            n_episodes=n_episodes,
            cases=cases,
            sha256=digest(cases),
        )
    )
    save_json(panel_path, panel)
    return panel, excl.files


def bootstrap_interaction_ci(
    w00: Sequence[int],
    w01: Sequence[int],
    w10: Sequence[int],
    w11: Sequence[int],
    *,
    n_resamples: int = 50000,
    seed: int = 20261213,
) -> Dict[str, Any]:
    """Paired 2x2 interaction (w11 - w10 - w01 + w00) with percentile 95% bootstrap CI."""
    n = len(w00)
    if not (len(w01) == len(w10) == len(w11) == n) or n == 0:
        raise ValueError("Mismatched or empty paired binary arrays")
    diff = np.asarray(w11, np.int32) - np.asarray(w10, np.int32) - np.asarray(w01, np.int32) + np.asarray(w00, np.int32)
    point_pp = float(100.0 * diff.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot = 100.0 * diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(
        n=n,
        net=int(diff.sum()),
        delta_pp=round(point_pp, 2),
        percentile95_pp=[round(float(lo), 2), round(float(hi), 2)],
        n_resamples=n_resamples,
        seed=seed,
    )


class V51CompatRunner:
    """Deterministic, zero-training runner with full in-game distance, handover, and weight telemetry."""

    def __init__(
        self,
        *,
        cell_name: str,
        regroup_model: Optional[torch.nn.Module],
        combat_model: torch.nn.Module,
        specialist_model: Optional[torch.nn.Module],
        weight_digests: Dict[str, Optional[str]],
        regroup_on_spread: bool,
        regroup_on_compact: bool = False,
        regroup_min_dist: float = 7.0,
        regroup_max_dist: float = 12.0,
        goal_mode: str = "clipped_west",
        early_contact_handover: bool = True,
        use_specialist_on_weak: bool = False,
        n_envs: int = 16,
        device: torch.device = torch.device("cpu"),
    ):
        if goal_mode not in ("clipped_west", "team_centroid"):
            raise ValueError(f"Unsupported goal_mode: {goal_mode}")
        self.cell_name = cell_name
        self.rg_model = regroup_model.eval() if regroup_model is not None else None
        self.cb_model = combat_model.eval()
        self.sp_model = specialist_model.eval() if specialist_model is not None else None
        self.weight_digests = dict(weight_digests)
        self.regroup_on_spread = bool(regroup_on_spread)
        self.regroup_on_compact = bool(regroup_on_compact)
        self.regroup_min_dist = float(regroup_min_dist)
        self.regroup_max_dist = float(regroup_max_dist)
        self.goal_mode = str(goal_mode)
        self.early_contact_handover = bool(early_contact_handover)
        self.use_specialist_on_weak = bool(use_specialist_on_weak)
        self.n_envs = int(n_envs)
        self.device = device
        self.race = "protoss"
        self.n_agents = 5
        self.n_actions = 11
        self._init_buf(5, 11)
        self.ep_state: List[Optional[Dict[str, Any]]] = [None] * self.n_envs

    def _init_buf(self, n_a: int, n_act: int) -> None:
        self.n_agents, self.n_actions = n_a, n_act
        self.h_cb = torch.zeros(1, self.n_envs, n_a, self.cb_model.hidden_dim, device=self.device)
        self.h_sp = torch.zeros(1, self.n_envs, n_a, self.sp_model.hidden_dim, device=self.device) if self.sp_model is not None else None
        self.h_rg = torch.zeros(1, self.n_envs, n_a, self.rg_model.hidden_dim, device=self.device) if self.rg_model is not None else None
        self.last = torch.zeros(self.n_envs, n_a, n_act, device=self.device)
        self.ids = torch.eye(n_a, device=self.device)

    @staticmethod
    def _mean_vit(obs: np.ndarray, race: str = "protoss") -> float:
        _, vit, alive = extract_ally_xy_vit(obs, race)
        return float(vit[alive].mean()) if np.any(alive) else 0.0

    @staticmethod
    def _real_distances(obs: np.ndarray, race: str = "protoss") -> Tuple[float, float]:
        xy, _, alive = extract_ally_xy_vit(obs, race)
        live_xy = xy[alive] if np.any(alive) else xy
        d_west = float(np.linalg.norm(live_xy - rally_goal_from_xy(live_xy), axis=1).max())
        centroid = live_xy.mean(axis=0)
        d_cent = float(np.linalg.norm(live_xy - centroid, axis=1).max())
        return d_west, d_cent

    def reset_envs(self, env_indices: Sequence[int], obs_batch: np.ndarray, avail_batch: np.ndarray) -> None:
        n_a, n_act = int(obs_batch.shape[-2]), int(avail_batch.shape[-1])
        if (n_a, n_act) != (self.n_agents, self.n_actions):
            self._init_buf(n_a, n_act)
        for b_i, w in enumerate(env_indices):
            self.h_cb[:, w].zero_()
            if self.h_sp is not None:
                self.h_sp[:, w].zero_()
            if self.h_rg is not None:
                self.h_rg[:, w].zero_()
            self.last[w].zero_()

            o0, a0 = obs_batch[b_i], avail_batch[b_i]
            op = classify_opening_regime(extract_public_step_info(o0, a0, self.race))
            layout = op["spawn_layout"]
            d_west, d_cent = self._real_distances(o0, self.race)
            active_dist = d_west if self.goal_mode == "clipped_west" else d_cent
            init_vit = self._mean_vit(o0, self.race)

            permit = (layout == "spread" and self.regroup_on_spread) or (
                layout == "compact" and self.regroup_on_compact
            )
            eligible = bool(
                self.rg_model is not None
                and permit
                and (self.regroup_min_dist <= active_dist <= self.regroup_max_dist)
            )
            rg_task = regroup_task(o0, self.goal_mode, race=self.race) if eligible else None
            use_sp = bool(
                self.use_specialist_on_weak
                and self.sp_model is not None
                and (op["melee_bucket"] != "melee_heavy" or op["rare_count"] >= 1)
            )
            self.ep_state[w] = dict(
                op=op,
                d_west=round(d_west, 4),
                d_cent=round(d_cent, 4),
                active_dist=round(active_dist, 4),
                init_vit=round(init_vit, 4),
                eligible=eligible,
                rg_task=rg_task,
                use_sp=use_sp,
                step=0,
                beats={"regroup": 0, "combat": 0, "specialist": 0},
                actions=hashlib.sha256(),
                rg_rec=None,
                handover_step=None,
                handover_vit=None,
                handover_reason=None,
                closed=False,
            )

    @torch.no_grad()
    def act(self, obs_batch: np.ndarray, avail_batch: np.ndarray, env_indices: Sequence[int], deterministic: bool = True) -> np.ndarray:
        out = np.zeros((len(env_indices), self.n_agents), dtype=np.int64)
        for b_i, w in enumerate(env_indices):
            st = self.ep_state[w]
            o, a = obs_batch[b_i], avail_batch[b_i]
            av = torch.as_tensor(a, dtype=torch.float32, device=self.device)

            if st["step"] > 0 and st["rg_task"] is not None:
                _, done, rec = st["rg_task"].advance(o, native_done=False)
                if (not done) and self.early_contact_handover:
                    if rec["max_distance"] <= 5.0 and extract_public_step_info(o, a, self.race)["shootable_ally_frac"] >= 0.4:
                        done = True
                        rec["reason"] = "early_contact_handover"
                if done:
                    st["rg_rec"] = rec
                    st["rg_task"] = None
                    st["handover_step"] = int(st["step"])
                    st["handover_vit"] = round(self._mean_vit(o, self.race), 4)
                    st["handover_reason"] = str(rec.get("reason", "unknown"))
                    h_succ = self.h_sp[:, w] if st["use_sp"] else self.h_cb[:, w]
                    handover(h_succ, self.last[w], "reset")

            if st["rg_task"] is not None and self.rg_model is not None:
                go = torch.as_tensor(st["rg_task"].observe(o), dtype=torch.float32, device=self.device)
                acts, _, _, h_n, _ = self.rg_model.act_step(go, av, self.last[w], self.ids, self.h_rg[:, w], deterministic=True)
                self.h_rg[:, w].copy_(h_n)
                st["beats"]["regroup"] += 1
            elif st["use_sp"] and self.sp_model is not None:
                ot = torch.as_tensor(o, dtype=torch.float32, device=self.device)
                acts, _, _, h_n, _ = self.sp_model.act_step(ot, av, self.last[w], self.ids, self.h_sp[:, w], deterministic=True)
                self.h_sp[:, w].copy_(h_n)
                st["beats"]["specialist"] += 1
            else:
                ot = torch.as_tensor(o, dtype=torch.float32, device=self.device)
                acts, _, _, h_n, _ = self.cb_model.act_step(ot, av, self.last[w], self.ids, self.h_cb[:, w], deterministic=True)
                self.h_cb[:, w].copy_(h_n)
                st["beats"]["combat"] += 1

            aa = acts.cpu().numpy()
            out[b_i] = aa
            self.last[w].copy_(F.one_hot(acts, num_classes=self.n_actions).float())
            st["actions"].update(aa.astype("uint8").tobytes())
            st["step"] += 1
        return out

    def on_terminal(self, env_idx: int, obs: Optional[np.ndarray], avail: Optional[np.ndarray] = None) -> None:
        st = self.ep_state[env_idx]
        if st is not None and not st["closed"]:
            if st["rg_task"] is not None and obs is not None:
                _, _, rec = st["rg_task"].advance(obs, native_done=True)
                st["rg_rec"] = rec
                st["rg_task"] = None
                st["handover_step"] = int(st["step"])
                st["handover_vit"] = round(self._mean_vit(obs, self.race), 4)
                st["handover_reason"] = str(rec.get("reason", "episode_end"))
            st["closed"] = True

    def get_env_telemetry(self, env_idx: int) -> Dict[str, Any]:
        st = self.ep_state[env_idx]
        rec = st["rg_rec"]
        vit_loss = round(st["init_vit"] - st["handover_vit"], 4) if st["handover_vit"] is not None else 0.0
        return dict(
            cell_name=self.cell_name,
            weight_sha256=dict(self.weight_digests),
            goal_mode=self.goal_mode,
            regroup_max_dist=self.regroup_max_dist,
            opening_regime=st["op"],
            real_init_dist_clipped_west=st["d_west"],
            real_init_dist_centroid=st["d_cent"],
            real_init_dist_active=st["active_dist"],
            init_vit_mean=st["init_vit"],
            regroup_eligible=bool(st["eligible"]),
            regroup_triggered=bool(st["beats"]["regroup"] > 0),
            regroup_steps=int(st["beats"]["regroup"]),
            regroup_local_success=(bool(rec["skill_success"]) if rec is not None else None),
            handover_step=st["handover_step"],
            handover_reason=st["handover_reason"],
            handover_vit_mean=st["handover_vit"],
            handover_vit_loss=vit_loss,
            handover_max_dist=(round(float(rec["max_distance"]), 4) if rec is not None else None),
            specialist_routed=bool(st["use_sp"]),
            skill_beats=dict(st["beats"]),
            option_result=rec,
            actions_sha256=st["actions"].hexdigest(),
            step_count=int(st["step"]),
        )


def summarize_cell(res: Dict[str, Any]) -> Dict[str, Any]:
    eps = res["episodes"]
    n = len(eps)
    wins = sum(int(e["won"]) for e in eps)
    lo, hi = wilson_ci(wins, n)
    out: Dict[str, Any] = dict(
        n=n,
        wins=wins,
        win_rate=round(wins / max(1, n), 4),
        ci95=[round(lo, 4), round(hi, 4)],
        by_layout={},
        by_spread_dist={},
    )
    for lay in ("compact", "spread"):
        sub = [e for e in eps if e["opening_regime"]["spawn_layout"] == lay]
        sw = sum(int(e["won"]) for e in sub)
        tr = [e for e in sub if e["planner_telemetry"]["regroup_triggered"]]
        loc_succ = sum(int(bool(e["planner_telemetry"]["regroup_local_success"])) for e in tr)
        avg_steps = float(np.mean([e["planner_telemetry"]["regroup_steps"] for e in tr])) if tr else 0.0
        avg_vloss = float(np.mean([e["planner_telemetry"]["handover_vit_loss"] for e in tr])) if tr else 0.0
        reasons: Dict[str, int] = {}
        for e in tr:
            r = str(e["planner_telemetry"]["handover_reason"])
            reasons[r] = reasons.get(r, 0) + 1
        out["by_layout"][lay] = dict(
            n=len(sub),
            wins=sw,
            win_rate=round(sw / max(1, len(sub)), 4),
            triggered=len(tr),
            local_success=loc_succ,
            local_success_rate=round(loc_succ / max(1, len(tr)), 4) if tr else None,
            avg_rg_steps=round(avg_steps, 2),
            avg_vit_loss=round(avg_vloss, 4),
            handover_reasons=reasons,
        )
    # Real in-game distance stratification for spread openings
    spread_eps = [e for e in eps if e["opening_regime"]["spawn_layout"] == "spread"]
    buckets = [
        ("lt_7", lambda d: d < 7.0),
        ("7_to_12", lambda d: 7.0 <= d <= 12.0),
        ("gt_12", lambda d: d > 12.0),
    ]
    for bname, fn in buckets:
        sub = [e for e in spread_eps if fn(float(e["planner_telemetry"]["real_init_dist_clipped_west"]))]
        sw = sum(int(e["won"]) for e in sub)
        tr = [e for e in sub if e["planner_telemetry"]["regroup_triggered"]]
        loc_succ = sum(int(bool(e["planner_telemetry"]["regroup_local_success"])) for e in tr)
        avg_steps = float(np.mean([e["planner_telemetry"]["regroup_steps"] for e in tr])) if tr else 0.0
        avg_vloss = float(np.mean([e["planner_telemetry"]["handover_vit_loss"] for e in tr])) if tr else 0.0
        out["by_spread_dist"][bname] = dict(
            n=len(sub),
            wins=sw,
            win_rate=round(sw / max(1, len(sub)), 4) if sub else None,
            triggered=len(tr),
            local_success=loc_succ,
            local_success_rate=round(loc_succ / max(1, len(tr)), 4) if tr else None,
            avg_rg_steps=round(avg_steps, 2),
            avg_vit_loss=round(avg_vloss, 4),
        )
    return out


def paired_subset(res_a: Dict[str, Any], res_b: Dict[str, Any], mask: Sequence[bool]) -> Dict[str, Any]:
    """Paired stats of res_a vs res_b restricted to episodes where mask[i] is True."""
    assert_paired(res_a, res_b)
    ea = [e for e, m in zip(res_a["episodes"], mask) if m]
    eb = [e for e, m in zip(res_b["episodes"], mask) if m]
    if not ea:
        return dict(n=0, wins_a=0, wins_b=0, net=0, delta_pp=0.0, saved=0, lost=0, p_value=1.0)
    wa = [int(e["won"]) for e in ea]
    wb = [int(e["won"]) for e in eb]
    saved = sum(1 for a, b in zip(wa, wb) if a == 1 and b == 0)
    lost = sum(1 for a, b in zip(wa, wb) if a == 0 and b == 1)
    ps = paired_stats(dict(episodes=ea), dict(episodes=eb))
    return dict(
        n=len(ea),
        wins_a=sum(wa),
        wins_b=sum(wb),
        net=sum(wa) - sum(wb),
        delta_pp=round(100.0 * (sum(wa) - sum(wb)) / len(ea), 2),
        saved=saved,
        lost=lost,
        p_value=round(float(ps["p_value"]), 6),
    )


def render_report(summary: Dict[str, Any]) -> str:
    L: List[str] = []
    L.append("# BiCoSkill V5.1 Stage 1：零新增训练技能相容性与几何门槛验证报告\n")
    L.append(f"- **运行目录**：`{summary['run_dir']}`")
    L.append(f"- **开发面板**：`v51_dev_compat_120` (`sha256={summary['panel_sha256'][:12]}`, `n={summary['n_episodes']}`，已与全部历史面板严格去重)")
    L.append(f"- **原生环境步总账本**：`{summary['native_steps']}`（确认零新增训练步：`demo=skill_train=pre_option=combat=0`）")
    dist_counts = summary["spread_real_dist_counts"]
    L.append(f"- **真实开局分布**：compact `{summary['n_compact']}` 局，spread `{summary['n_spread']}` 局（其中真实距离 `<7`: `{dist_counts['lt_7']}`，`[7,12]`: `{dist_counts['7_to_12']}`，`>12`: `{dist_counts['gt_12']}`）\n")

    L.append("## 1. 实验 1A：F11 3×2 技能版本 × 后继路由相容性矩阵（6 × 120 = 720 局，门槛 `dist∈[7,12]`）")
    L.append("| 单元 | 前置技能 | 后继控制器 | 总胜局 (120) | 胜率 (95% CI) | Compact | Spread | Spread `[7,12]` (可触发组) | 触发/局部达标 | 集结均步 / 血损 |")
    L.append("|---|---|---|---:|---|---|---|---|---|---|")
    a_labels = [
        ("A1_no_rg__general", "无集结", "F11 R2 通用"),
        ("A2_no_rg__gen_spec", "无集结", "R2 通用 + R3 专精"),
        ("B1_r2_rg__general", "F11 R2 集结", "F11 R2 通用"),
        ("B2_r2_rg__gen_spec", "F11 R2 集结", "R2 通用 + R3 专精"),
        ("C1_r3_rg__general", "F11 R3 集结", "F11 R2 通用"),
        ("C2_r3_rg__gen_spec", "F11 R3 集结", "R2 通用 + R3 专精"),
    ]
    for cid, rg_lbl, cb_lbl in a_labels:
        s = summary["cells"][cid]
        c = s["by_layout"]["compact"]
        sp = s["by_layout"]["spread"]
        d712 = s["by_spread_dist"]["7_to_12"]
        trig_str = f"{sp['triggered']} / {sp['local_success']} ({sp['local_success_rate']*100:.1f}%)" if sp["triggered"] else "0"
        cost_str = f"{sp['avg_rg_steps']:.1f} / {sp['avg_vit_loss']*100:.1f}%" if sp["triggered"] else "—"
        L.append(
            f"| `{cid}` | {rg_lbl} | {cb_lbl} | **{s['wins']}/{s['n']}** | "
            f"**{s['win_rate']*100:.1f}%** ({s['ci95'][0]*100:.1f}–{s['ci95'][1]*100:.1f}%) | "
            f"{c['wins']}/{c['n']} ({c['win_rate']*100:.1f}%) | "
            f"{sp['wins']}/{sp['n']} ({sp['win_rate']*100:.1f}%) | "
            f"{d712['wins']}/{d712['n']} ({(d712['win_rate'] or 0)*100:.1f}%) | {trig_str} | {cost_str} |"
        )
    L.append("\n**1A 关键配对检验与交互项（全 120 局 / Spread `[7,12]` 可触发子集）：**")
    for k, v in summary["contrasts_1A"].items():
        if "percentile95_pp" in v:
            L.append(f"- `{k}`: **{v['delta_pp']:+.2f} pp** (net `{v['net']:+d}`, 95% CI `[{v['percentile95_pp'][0]:+.2f}, {v['percentile95_pp'][1]:+.2f}] pp`)")
        else:
            L.append(f"- `{k}`: **{v['delta_pp']:+.2f} pp** (`{v['wins_a']}/{v['n']}` vs `{v['wins_b']}/{v['n']}`, `+{v['saved']}/−{v['lost']}`, McNemar `p={v['p_value']}`)")

    L.append("\n## 2. 实验 1B：同一 R1 集结权重 × 不同后继（F00 R3 vs F10 R3，4 × 120 = 480 局，门槛 `dist∈[7,12]`）")
    L.append("| 单元 | 前置技能 | 后继控制器 | 总胜局 (120) | 胜率 (95% CI) | Compact | Spread | Spread `[7,12]` | 触发/局部达标 |")
    L.append("|---|---|---|---:|---|---|---|---|---|")
    b_labels = [
        ("S0_f00_r3__no_rg", "无集结", "F00 R3 通用"),
        ("S1_f00_r3__r1_rg", "Shared R1 集结", "F00 R3 通用"),
        ("S2_f10_r3__no_rg", "无集结", "F10 R3 通用"),
        ("S3_f10_r3__r1_rg", "Shared R1 集结", "F10 R3 通用"),
    ]
    for cid, rg_lbl, cb_lbl in b_labels:
        s = summary["cells"][cid]
        c = s["by_layout"]["compact"]
        sp = s["by_layout"]["spread"]
        d712 = s["by_spread_dist"]["7_to_12"]
        trig_str = f"{sp['triggered']} / {sp['local_success']} ({sp['local_success_rate']*100:.1f}%)" if sp["triggered"] else "0"
        L.append(
            f"| `{cid}` | {rg_lbl} | {cb_lbl} | **{s['wins']}/{s['n']}** | "
            f"**{s['win_rate']*100:.1f}%** ({s['ci95'][0]*100:.1f}–{s['ci95'][1]*100:.1f}%) | "
            f"{c['wins']}/{c['n']} ({c['win_rate']*100:.1f}%) | "
            f"{sp['wins']}/{sp['n']} ({sp['win_rate']*100:.1f}%) | "
            f"{d712['wins']}/{d712['n']} ({(d712['win_rate'] or 0)*100:.1f}%) | {trig_str} |"
        )
    L.append("\n**1B 关键配对检验与后继×集结交互项：**")
    for k, v in summary["contrasts_1B"].items():
        if "percentile95_pp" in v:
            L.append(f"- `{k}`: **{v['delta_pp']:+.2f} pp** (net `{v['net']:+d}`, 95% CI `[{v['percentile95_pp'][0]:+.2f}, {v['percentile95_pp'][1]:+.2f}] pp`)")
        else:
            L.append(f"- `{k}`: **{v['delta_pp']:+.2f} pp** (`{v['wins_a']}/{v['n']}` vs `{v['wins_b']}/{v['n']}`, `+{v['saved']}/−{v['lost']}`, McNemar `p={v['p_value']}`)")

    if summary.get("block_1C"):
        L.append("\n## 3. 实验 1C：宽门槛 (`dist≤99`) 与几何先验 (`clipped_west` vs `team_centroid`) 诊断（仅 Spread 子集）")
        L.append("| 单元 | 集结权重 | 几何 / 上限 | Spread 总胜 | `dist∈[7,12]` | `dist>12` | 触发/达标 | 均步 / 血损 |")
        L.append("|---|---|---|---:|---:|---:|---|---|")
        for cid, row in summary["block_1C"]["cells"].items():
            sp = row["by_layout"]["spread"]
            d712 = row["by_spread_dist"]["7_to_12"]
            dgt12 = row["by_spread_dist"]["gt_12"]
            trig_str = f"{sp['triggered']} / {sp['local_success']} ({(sp['local_success_rate'] or 0)*100:.1f}%)" if sp["triggered"] else "0"
            cost_str = f"{sp['avg_rg_steps']:.1f} / {sp['avg_vit_loss']*100:.1f}%" if sp["triggered"] else "—"
            L.append(
                f"| `{cid}` | {row['rg_label']} | {row['geo_label']} | "
                f"**{sp['wins']}/{sp['n']} ({sp['win_rate']*100:.1f}%)** | "
                f"{d712['wins']}/{d712['n']} ({(d712['win_rate'] or 0)*100:.1f}%) | "
                f"{dgt12['wins']}/{dgt12['n']} ({(dgt12['win_rate'] or 0)*100:.1f}%) | "
                f"{trig_str} | {cost_str} |"
            )
        L.append("\n**1C 配对对比（相对 `A1_no_rg__general` Spread 子集 & R2 vs R3）：**")
        for k, v in summary["block_1C"]["contrasts"].items():
            L.append(f"- `{k}`: **{v['delta_pp']:+.2f} pp** (`{v['wins_a']}/{v['n']}` vs `{v['wins_b']}/{v['n']}`, `+{v['saved']}/−{v['lost']}`, McNemar `p={v['p_value']}`)")

    return "\n".join(L) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="BiCoSkill V5.1 Stage 1 (Steps 1A, 1B, 1C) zero-training audit")
    ap.add_argument("--run", default="bicoskill_v51_stage1_s1310")
    ap.add_argument("--seed", type=int, default=13100000)
    ap.add_argument("--n-episodes", type=int, default=120)
    ap.add_argument("--n-envs", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--from-cache", action="store_true", help="Recompute summary & report strictly from cached evals/ & native journals without launching SC2")
    args = ap.parse_args(argv)

    t0 = time.time()
    run_dir = ROOT / "paper_coev" / "runs" / args.run
    eval_dir = run_dir / "evals"
    panel_dir = run_dir / "panels"
    eval_dir.mkdir(parents=True, exist_ok=True)
    panel_dir.mkdir(parents=True, exist_ok=True)

    meta = verify_frozen_inputs()
    panel, history_manifest = build_fresh_dev_panel(panel_dir / f"v51_dev_compat_{args.n_episodes}.json", args.n_episodes, args.seed)
    save_json(run_dir / "protocol_stage1.json", dict(meta=meta, panel_sha256=panel["sha256"], history_files=len(history_manifest)))
    print(f"[V5.1 Stage 1] Fresh panel ready: {panel['n_episodes']} eps, sha256={panel['sha256'][:12]}", flush=True)

    specs_1A = [
        ("A1_no_rg__general", None, "F11_R2_general", None, False, False),
        ("A2_no_rg__gen_spec", None, "F11_R2_general", "F11_R3_specialist", False, True),
        ("B1_r2_rg__general", "F11_R2_regroup", "F11_R2_general", None, True, False),
        ("B2_r2_rg__gen_spec", "F11_R2_regroup", "F11_R2_general", "F11_R3_specialist", True, True),
        ("C1_r3_rg__general", "F11_R3_regroup", "F11_R2_general", None, True, False),
        ("C2_r3_rg__gen_spec", "F11_R3_regroup", "F11_R2_general", "F11_R3_specialist", True, True),
    ]
    specs_1B = [
        ("S0_f00_r3__no_rg", None, "F00_R3_general", False),
        ("S1_f00_r3__r1_rg", "shared_R1_regroup", "F00_R3_general", True),
        ("S2_f10_r3__no_rg", None, "F10_R3_general", False),
        ("S3_f10_r3__r1_rg", "shared_R1_regroup", "F10_R3_general", True),
    ]
    specs_1C = [
        ("G1_r2_rg__d99_west", "F11_R2_regroup", "F11 R2", "clipped_west, d≤99", 99.0, "clipped_west"),
        ("G2_r3_rg__d99_west", "F11_R3_regroup", "F11 R3", "clipped_west, d≤99", 99.0, "clipped_west"),
        ("G3_r2_rg__d99_centroid", "F11_R2_regroup", "F11 R2", "team_centroid, d≤99", 99.0, "team_centroid"),
        ("G4_r3_rg__d99_centroid", "F11_R3_regroup", "F11 R3", "team_centroid, d≤99", 99.0, "team_centroid"),
        ("G5_f00_r1__d99_west", "shared_R1_regroup", "R1+F00", "clipped_west, d≤99", 99.0, "clipped_west"),
        ("G6_f10_r1__d99_west", "shared_R1_regroup", "R1+F10", "clipped_west, d≤99", 99.0, "clipped_west"),
    ]

    results: Dict[str, Dict[str, Any]] = {}
    res_1C: Dict[str, Dict[str, Any]] = {}

    if args.from_cache:
        for cname, *_ in specs_1A:
            results[cname] = json.loads((eval_dir / f"{cname}.json").read_text())
        for cname, *_ in specs_1B:
            results[cname] = json.loads((eval_dir / f"{cname}.json").read_text())
        ref_res = results["A1_no_rg__general"]
        for cname, r in results.items():
            assert_paired(ref_res, r)
        spread_indices = [i for i, e in enumerate(ref_res["episodes"]) if e["opening_regime"]["spawn_layout"] == "spread"]
        spread_panel = validate_panel(json.loads((panel_dir / "v51_dev_compat_spread_subset.json").read_text()))
        for cname, *_ in specs_1C:
            res_1C[cname] = json.loads((eval_dir / f"{cname}.json").read_text())
        native_steps = dict.fromkeys(COLUMNS, 0)
        for jf in sorted((run_dir / "native").glob("*/worker_*.steps")):
            c = read_journal(jf)
            for k in COLUMNS:
                native_steps[k] += c[k]
    else:
        device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
        models: Dict[str, torch.nn.Module] = {}
        for k, p in FROZEN_V5_P3_WEIGHTS.items():
            m, _ = load_v41_model(p, device)
            models[k] = m.eval()
        digests = {k: v["sha256"] for k, v in meta["weights"].items()}

        native_dir = run_dir / "native" / f"s_{int(time.time())}"
        vec = LedgerEnv(
            n_envs=args.n_envs,
            directory=native_dir,
            base_seed=args.seed + 7,
        )

        def _run_cell(cell_name: str, sub_panel: Dict[str, Any], runner: V51CompatRunner) -> Dict[str, Any]:
            out_p = eval_dir / f"{cell_name}.json"
            if out_p.exists():
                res = json.loads(out_p.read_text())
                if res.get("panel_sha256") == sub_panel["sha256"] and len(res.get("episodes", [])) == sub_panel["n_episodes"]:
                    print(f"[V5.1 Stage 1] CACHED {cell_name}: {res['wins']}/{sub_panel['n_episodes']} ({res['win_rate']*100:.1f}%)", flush=True)
                    return res
            res = vec.evaluate_panel(sub_panel, runner, column="dev_eval")
            save_json(out_p, res)
            print(f"[V5.1 Stage 1] DONE   {cell_name}: {res['wins']}/{sub_panel['n_episodes']} ({res['win_rate']*100:.1f}%)", flush=True)
            return res

        try:
            for cname, rg_k, cb_k, sp_k, rg_on, sp_on in specs_1A:
                runner = V51CompatRunner(
                    cell_name=cname,
                    regroup_model=models[rg_k] if rg_k else None,
                    combat_model=models[cb_k],
                    specialist_model=models[sp_k] if sp_k else None,
                    weight_digests=dict(
                        regroup=digests[rg_k] if rg_k else None,
                        combat=digests[cb_k],
                        specialist=digests[sp_k] if sp_k else None,
                    ),
                    regroup_on_spread=rg_on,
                    regroup_on_compact=False,
                    regroup_min_dist=7.0,
                    regroup_max_dist=12.0,
                    goal_mode="clipped_west",
                    early_contact_handover=True,
                    use_specialist_on_weak=sp_on,
                    n_envs=args.n_envs,
                    device=device,
                )
                results[cname] = _run_cell(cname, panel, runner)

            for cname, rg_k, cb_k, rg_on in specs_1B:
                runner = V51CompatRunner(
                    cell_name=cname,
                    regroup_model=models[rg_k] if rg_k else None,
                    combat_model=models[cb_k],
                    specialist_model=None,
                    weight_digests=dict(
                        regroup=digests[rg_k] if rg_k else None,
                        combat=digests[cb_k],
                        specialist=None,
                    ),
                    regroup_on_spread=rg_on,
                    regroup_on_compact=False,
                    regroup_min_dist=7.0,
                    regroup_max_dist=12.0,
                    goal_mode="clipped_west",
                    early_contact_handover=True,
                    use_specialist_on_weak=False,
                    n_envs=args.n_envs,
                    device=device,
                )
                results[cname] = _run_cell(cname, panel, runner)

            ref_res = results["A1_no_rg__general"]
            for cname, r in results.items():
                assert_paired(ref_res, r)

            spread_indices = [i for i, e in enumerate(ref_res["episodes"]) if e["opening_regime"]["spawn_layout"] == "spread"]
            spread_cases = []
            for new_i, old_i in enumerate(spread_indices):
                c_copy = json.loads(json.dumps(panel["cases"][old_i]))
                c_copy["ep_idx"] = new_i
                spread_cases.append(c_copy)
            spread_panel = validate_panel(
                dict(
                    schema="paired-smacv2-panels-v1",
                    study="bicoskill_v51",
                    suite="v51_dev_compat_spread_subset",
                    race="protoss",
                    regime="in_dist",
                    n_units=5,
                    seed=args.seed,
                    n_episodes=len(spread_cases),
                    cases=spread_cases,
                    sha256=digest(spread_cases),
                )
            )
            save_json(panel_dir / "v51_dev_compat_spread_subset.json", spread_panel)

            for cname, rg_k, _, _, mdist, gmode in specs_1C:
                cb_k = "F00_R3_general" if cname == "G5_f00_r1__d99_west" else (
                    "F10_R3_general" if cname == "G6_f10_r1__d99_west" else "F11_R2_general"
                )
                runner = V51CompatRunner(
                    cell_name=cname,
                    regroup_model=models[rg_k],
                    combat_model=models[cb_k],
                    specialist_model=None,
                    weight_digests=dict(regroup=digests[rg_k], combat=digests[cb_k], specialist=None),
                    regroup_on_spread=True,
                    regroup_on_compact=False,
                    regroup_min_dist=7.0,
                    regroup_max_dist=mdist,
                    goal_mode=gmode,
                    early_contact_handover=True,
                    use_specialist_on_weak=False,
                    n_envs=args.n_envs,
                    device=device,
                )
                res_1C[cname] = _run_cell(cname, spread_panel, runner)

            native_steps = vec.counts()
        finally:
            vec.close()

    # Check zero training steps strictly
    for col in ("demo", "skill_train", "pre_option", "combat"):
        if native_steps.get(col, 0) != 0:
            raise RuntimeError(f"Non-zero training step detected in Stage 1: {native_steps}")

    # Build paired masks on the 120-episode panel
    all_mask = [True] * args.n_episodes
    spread_mask = [e["opening_regime"]["spawn_layout"] == "spread" for e in ref_res["episodes"]]
    d712_mask = [
        (e["opening_regime"]["spawn_layout"] == "spread")
        and (7.0 <= float(e["planner_telemetry"]["real_init_dist_clipped_west"]) <= 12.0)
        for e in ref_res["episodes"]
    ]

    def _wins(r: Dict[str, Any], m: Sequence[bool]) -> List[int]:
        return [int(e["won"]) for e, keep in zip(r["episodes"], m) if keep]

    contrasts_1A = {
        "A2_spec_vs_A1_gen (all 120)": paired_subset(results["A2_no_rg__gen_spec"], results["A1_no_rg__general"], all_mask),
        "B1_R2rg_vs_A1_norg (all 120)": paired_subset(results["B1_r2_rg__general"], results["A1_no_rg__general"], all_mask),
        "C1_R3rg_vs_A1_norg (all 120)": paired_subset(results["C1_r3_rg__general"], results["A1_no_rg__general"], all_mask),
        "B1_R2rg_vs_C1_R3rg (all 120)": paired_subset(results["B1_r2_rg__general"], results["C1_r3_rg__general"], all_mask),
        "B2_R2rg+spec_vs_A2_norg+spec (all 120)": paired_subset(results["B2_r2_rg__gen_spec"], results["A2_no_rg__gen_spec"], all_mask),
        "B2_R2rg+spec_vs_C2_R3rg+spec (all 120)": paired_subset(results["B2_r2_rg__gen_spec"], results["C2_r3_rg__gen_spec"], all_mask),
        "B1_R2rg_vs_A1_norg (spread [7,12])": paired_subset(results["B1_r2_rg__general"], results["A1_no_rg__general"], d712_mask),
        "C1_R3rg_vs_A1_norg (spread [7,12])": paired_subset(results["C1_r3_rg__general"], results["A1_no_rg__general"], d712_mask),
        "B1_R2rg_vs_C1_R3rg (spread [7,12])": paired_subset(results["B1_r2_rg__general"], results["C1_r3_rg__general"], d712_mask),
        "Interaction_(R2_vs_R3)x(spec_vs_gen) [all 120]": bootstrap_interaction_ci(
            _wins(results["C1_r3_rg__general"], all_mask),
            _wins(results["C2_r3_rg__gen_spec"], all_mask),
            _wins(results["B1_r2_rg__general"], all_mask),
            _wins(results["B2_r2_rg__gen_spec"], all_mask),
        ),
        "Interaction_(R2_vs_norg)x(spec_vs_gen) [all 120]": bootstrap_interaction_ci(
            _wins(results["A1_no_rg__general"], all_mask),
            _wins(results["A2_no_rg__gen_spec"], all_mask),
            _wins(results["B1_r2_rg__general"], all_mask),
            _wins(results["B2_r2_rg__gen_spec"], all_mask),
        ),
    }

    contrasts_1B = {
        "S1_F00+R1rg_vs_S0_F00_norg (all 120)": paired_subset(results["S1_f00_r3__r1_rg"], results["S0_f00_r3__no_rg"], all_mask),
        "S3_F10+R1rg_vs_S2_F10_norg (all 120)": paired_subset(results["S3_f10_r3__r1_rg"], results["S2_f10_r3__no_rg"], all_mask),
        "S2_F10_vs_S0_F00_norg (all 120)": paired_subset(results["S2_f10_r3__no_rg"], results["S0_f00_r3__no_rg"], all_mask),
        "S1_F00+R1rg_vs_S0_F00_norg (spread [7,12])": paired_subset(results["S1_f00_r3__r1_rg"], results["S0_f00_r3__no_rg"], d712_mask),
        "S3_F10+R1rg_vs_S2_F10_norg (spread [7,12])": paired_subset(results["S3_f10_r3__r1_rg"], results["S2_f10_r3__no_rg"], d712_mask),
        "Interaction_(F10_vs_F00)x(R1rg_vs_norg) [all 120]": bootstrap_interaction_ci(
            _wins(results["S0_f00_r3__no_rg"], all_mask),
            _wins(results["S1_f00_r3__r1_rg"], all_mask),
            _wins(results["S2_f10_r3__no_rg"], all_mask),
            _wins(results["S3_f10_r3__r1_rg"], all_mask),
        ),
        "Interaction_(F10_vs_F00)x(R1rg_vs_norg) [spread 7..12]": bootstrap_interaction_ci(
            _wins(results["S0_f00_r3__no_rg"], d712_mask),
            _wins(results["S1_f00_r3__r1_rg"], d712_mask),
            _wins(results["S2_f10_r3__no_rg"], d712_mask),
            _wins(results["S3_f10_r3__r1_rg"], d712_mask),
        ) if sum(d712_mask) > 0 else dict(n=0, net=0, delta_pp=0.0, percentile95_pp=[0.0, 0.0]),
    }

    # Build spread-only reference wrappers for 1C paired comparisons
    def _slice_spread(r: Dict[str, Any]) -> Dict[str, Any]:
        eps = []
        for new_i, old_i in enumerate(spread_indices):
            ec = dict(r["episodes"][old_i])
            ec["ep_idx"] = new_i
            eps.append(ec)
        return dict(episodes=eps, panel_sha256=spread_panel["sha256"])

    a1_sp = _slice_spread(results["A1_no_rg__general"])
    s0_sp = _slice_spread(results["S0_f00_r3__no_rg"])
    s2_sp = _slice_spread(results["S2_f10_r3__no_rg"])
    sp_all = [True] * len(spread_indices)
    sp_gt12 = [float(e["planner_telemetry"]["real_init_dist_clipped_west"]) > 12.0 for e in a1_sp["episodes"]]

    cells_1C_summary = {}
    for cname, _, rg_lbl, geo_lbl, _, _ in specs_1C:
        s = summarize_cell(res_1C[cname])
        s["rg_label"] = rg_lbl
        s["geo_label"] = geo_lbl
        cells_1C_summary[cname] = s

    contrasts_1C = {
        "G1_R2_d99_west vs A1_norg (all spread)": paired_subset(res_1C["G1_r2_rg__d99_west"], a1_sp, sp_all),
        "G2_R3_d99_west vs A1_norg (all spread)": paired_subset(res_1C["G2_r3_rg__d99_west"], a1_sp, sp_all),
        "G1_R2_d99_west vs G2_R3_d99_west (all spread)": paired_subset(res_1C["G1_r2_rg__d99_west"], res_1C["G2_r3_rg__d99_west"], sp_all),
        "G1_R2_d99_west vs G2_R3_d99_west (dist>12)": paired_subset(res_1C["G1_r2_rg__d99_west"], res_1C["G2_r3_rg__d99_west"], sp_gt12),
        "G3_R2_centroid vs A1_norg (all spread)": paired_subset(res_1C["G3_r2_rg__d99_centroid"], a1_sp, sp_all),
        "G4_R3_centroid vs A1_norg (all spread)": paired_subset(res_1C["G4_r3_rg__d99_centroid"], a1_sp, sp_all),
        "G3_R2_centroid vs G4_R3_centroid (all spread)": paired_subset(res_1C["G3_r2_rg__d99_centroid"], res_1C["G4_r3_rg__d99_centroid"], sp_all),
        "G5_F00+R1_d99 vs S0_F00_norg (all spread)": paired_subset(res_1C["G5_f00_r1__d99_west"], s0_sp, sp_all),
        "G6_F10+R1_d99 vs S2_F10_norg (all spread)": paired_subset(res_1C["G6_f10_r1__d99_west"], s2_sp, sp_all),
    }

    ref_sum = summarize_cell(ref_res)
    summary = dict(
        run_dir=str(run_dir),
        panel_sha256=panel["sha256"],
        n_episodes=args.n_episodes,
        n_compact=ref_sum["by_layout"]["compact"]["n"],
        n_spread=ref_sum["by_layout"]["spread"]["n"],
        spread_real_dist_counts={k: v["n"] for k, v in ref_sum["by_spread_dist"].items()},
        native_steps=native_steps,
        elapsed_sec=round(time.time() - t0, 1),
        cells={k: summarize_cell(v) for k, v in results.items()},
        contrasts_1A=contrasts_1A,
        contrasts_1B=contrasts_1B,
        block_1C=dict(
            spread_panel_sha256=spread_panel["sha256"],
            n_spread=len(spread_indices),
            cells=cells_1C_summary,
            contrasts=contrasts_1C,
        ),
    )
    save_json(run_dir / "stage1_summary.json", summary)
    report_p = run_dir / "V51_STAGE1_REPORT.md"
    report_p.write_text(render_report(summary))
    print(f"[V5.1 Stage 1 COMPLETE] Report written to {report_p} ({summary['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
