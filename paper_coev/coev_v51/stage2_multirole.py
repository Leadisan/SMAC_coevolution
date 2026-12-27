"""BiCoSkill V5.1 Stage 2 (Steps 2A, 2B, 2C): Clean Verifier + Cross-Role Support-Size Co-Evolution.

Implements GPT's 2026-12-13 causal audit (REVIEW.md Sections 3.2, 4.1, 5 & next_experiments.csv 2A/2B/2C):
  - Step 2A (Verifier Fix): Tracks per-enemy-slot vitality ONLY when enemy slot j is continuously visible
    at both t-1 and t. Vanished enemies are logged as `unknown_disappear_events` and NEVER counted as
    enemy damage. Passes GPT's exact synthetic visibility counterexample. Supports b in {0, 1, 'all'}
    supporters without coercing non-triggered episodes into fallback targets or requiring forced cover.
  - Step 2B (2x3 Support-Size Matrix on `dev_measure_120`):
    Fixed frozen successor (`F10_R3_general` by default) + fixed frozen supporter weights (`P2 D1`),
    varying ONLY Role A (`A_old = P2 parent_r1`, `A_new = P2 D1`) x support count `b in {0, 1, all}`
    plus `base_none` baseline (7 x 120 = 840 games). Computes exact H(v, b, x), I(x), supporter
    person-steps, clean local metrics, and 5-step post-handover recovery.
  - Step 2C (Blinded Real LLM Role-Division Adaptation & 2x2 Cross-Eval on disjoint `dev_select_120`):
    Gives real frozen `gemini-4-neon-medium` (zero tools, audited) blinded cards for K_old, K_new,
    and local-only ablation, plus a matched-information empirical shrinkage selector. Evaluates the
    2x2 `{P_old, P_new} x {K_old, K_new}` on a completely untouched selection panel (`dev_select_120`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from jsonschema import Draft202012Validator

from paper_coev.coev_options.options import extract_ally_xy_vit
from paper_coev.coev_v41.networks_v41 import load_v41_model
from paper_coev.coev_v5.coordinator_v5 import resolve_roles
from paper_coev.coev_v5.ledger_env import COLUMNS, LedgerEnv
from paper_coev.coev_v5 import llm_driver as cli
from paper_coev.coev_v5.protocol_v5 import FROZEN, Exclusions, _identity, candidates, sha
from paper_coev.coev_v51.stage1_compatibility import (
    bootstrap_interaction_ci,
    paired_subset,
    save_json,
    wilson_ci,
)
from paper_coev.coev_v5_loop.p2_multirole import (
    _extract_unit_types,
    _nearest_visible_enemy_per_agent,
    detect_peel_trigger,
)
from paper_coev.config import ROOT
from paper_coev.networks import get_obs_layout
from paper_coev.protocol import assert_paired, case_to_spec, digest, validate_panel
from paper_coev.vec_env import classify_opening_regime, extract_public_step_info

P2_RUN = ROOT / "paper_coev" / "runs" / "bicoskill_v5_p2_s1230"
P3_RUN = ROOT / "paper_coev" / "runs" / "bicoskill_v5_p3_s1230"
V41_RUN = ROOT / "paper_coev" / "runs" / "bicoskill_v41_s101"

DEFAULT_WEIGHTS: Dict[str, Path] = {
    "successor_f10_r3": P3_RUN / "branches" / "F10" / "combat_r3" / "model_final.pt",
    "successor_v41_gen": V41_RUN / "skills" / "combat_general" / "model_best_train.pt",
    "peel_A_old": P2_RUN / "skills" / "parent_r1" / "model_final.pt",
    "peel_A_new": P2_RUN / "skills" / "fork_llm_revised_D1" / "model_final.pt",
    "supporter_B": P2_RUN / "skills" / "fork_llm_revised_D1" / "model_final.pt",
}

ROSTER_BUCKETS = ("melee_heavy", "balanced", "ranged_only")
SUPPORT_MODES = ("none", "peel_b0", "peel_b1", "peel_ball")


# ---------------------------------------------------------------------------
# 1. Fixed Per-Enemy-Slot Continuous Visibility Tracker (Zero Fake Damage!)
# ---------------------------------------------------------------------------

def per_enemy_visibility_and_vitality(obs: np.ndarray, race: str = "protoss") -> Tuple[np.ndarray, np.ndarray]:
    """Return (visible[n_enemies], vitality[n_enemies]) tracked strictly per enemy slot j."""
    n = obs.shape[0]
    lay = get_obs_layout(race, n)
    en_s, ef, has_sh = lay["enemy_start"], lay["enemy_feat"], lay["has_shield"]
    en = obs[:, en_s : en_s + n * ef].reshape(n, n, ef)
    vis_any = (en[:, :, 1] > 1e-6) | (en[:, :, 4] > 1e-6) | (en[:, :, 0] > 0.5)
    vis = np.zeros(n, dtype=bool)
    vit = np.zeros(n, dtype=np.float32)
    for j in range(n):
        viewers = np.where(vis_any[:, j])[0]
        if len(viewers) > 0:
            vis[j] = True
            vit[j] = float(np.mean(en[viewers, j, 4] + (en[viewers, j, 5] if has_sh else 0.0)))
    return vis, vit


def select_supporters(
    obs: np.ndarray,
    peel_id: int,
    support_count: str,
    race: str = "protoss",
) -> List[int]:
    """Deterministic, observable, version-invariant supporter eligibility rule.

    - support_count == '0': [] (all non-peel allies stay on base combat controller)
    - support_count == '1': single alive non-peel ally closest to the peel unit (tie-break: highest vitality, then lowest id)
    - support_count == 'all': all alive non-peel allies
    """
    if support_count not in ("0", "1", "all"):
        raise ValueError(f"Unsupported support_count: {support_count}")
    xy, vit, alive = extract_ally_xy_vit(obs, race)
    others = [i for i in range(obs.shape[0]) if i != peel_id and bool(alive[i])]
    if support_count == "0" or not others:
        return []
    if support_count == "all":
        return others
    # Deterministic closest alive ally to peel_id
    peel_xy = xy[peel_id]
    def _rank(idx: int) -> Tuple[float, float, int]:
        d = float(np.linalg.norm(xy[idx] - peel_xy))
        return (round(d, 4), -round(float(vit[idx]), 4), idx)
    others.sort(key=_rank)
    return [others[0]]


# ---------------------------------------------------------------------------
# 2. Clean Frozen Verifier: StrictPeelSupportTaskV51 (Step 2A)
# ---------------------------------------------------------------------------

class StrictPeelSupportTaskV51:
    """10-step finite-horizon multi-role peel task with fixed continuous-visibility verifier.

    Fixes ALL defects identified in GPT's 2026-12-13 audit:
      1. Enemy damage is counted ONLY on enemy slots j visible at BOTH t-1 and t.
         Enemies vanishing from sight contribute 0.0 damage and increment `unknown_disappear_events`.
      2. Does NOT coerce non-triggered states into fallback peel IDs (`peel_id` must be explicitly verified).
      3. Allows b=0 (no extra supporter) to succeed cleanly without forcing teammates off base combat.
      4. When enemy disappears from Role A's sight, `sep_prog` is NOT given fake positive distance progress.
      5. Independent frozen acceptance: peel survives, zero extra casualty, continuous safety, bounded team loss.
    """

    FROZEN_HORIZON = 10
    FROZEN_SAFE_DIST = 0.68
    FROZEN_SEP_GAIN = 0.16
    FROZEN_MAX_TEAM_VIT_LOSS = 0.18

    def __init__(
        self,
        obs: np.ndarray,
        peel_id: int,
        support_count: str = "0",
        race: str = "protoss",
        horizon: int = FROZEN_HORIZON,
    ):
        self.race = race
        self.n_agents = int(obs.shape[0])
        self.horizon = int(horizon)
        self.support_count = str(support_count)
        self.t = 0

        _xy, vit, alive = extract_ally_xy_vit(obs, race)
        if not (0 <= peel_id < self.n_agents and bool(alive[peel_id])):
            raise ValueError(f"Invalid or dead peel_id={peel_id}")

        self.peel_id = int(peel_id)
        self.supporter_ids = select_supporters(obs, self.peel_id, self.support_count, race=race)

        self.peel_mask = np.zeros(self.n_agents, dtype=bool)
        self.peel_mask[self.peel_id] = True
        self.support_mask = np.zeros(self.n_agents, dtype=bool)
        for sid in self.supporter_ids:
            self.support_mask[sid] = True
        self.base_mask = ~(self.peel_mask | self.support_mask)
        resolve_roles(
            {
                "peel": [bool(x) for x in self.peel_mask],
                "support": [bool(x) for x in self.support_mask],
                "base": [bool(x) for x in self.base_mask],
            },
            self.n_agents,
        )

        self.non_peel_ids = [i for i in range(self.n_agents) if i != self.peel_id and bool(alive[i])]
        self.init_alive_count = int(alive.sum())

        min_d, _, _ = _nearest_visible_enemy_per_agent(obs, race)
        self.init_peel_enemy_visible = bool(min_d[self.peel_id] < 1.99)
        self.init_peel_sep = float(min_d[self.peel_id]) if self.init_peel_enemy_visible else 1.2
        self.prev_peel_sep = self.init_peel_sep
        self.prev_peel_enemy_visible = self.init_peel_enemy_visible
        self.init_peel_vit = float(vit[self.peel_id])
        self.prev_peel_vit = self.init_peel_vit
        self.init_team_vit = float(vit[self.non_peel_ids].mean()) if self.non_peel_ids else 1.0
        self.prev_team_vit = self.init_team_vit

        self.prev_e_vis, self.prev_e_vit = per_enemy_visibility_and_vitality(obs, race)
        self.cum_tracked_enemy_dmg = 0.0
        self.unknown_disappear_events = 0
        self.safe_streak = 0
        self.peel_enemy_unseen_steps = 0
        self.supporter_person_steps = 0
        self.non_peel_atk_sum = 0.0
        self.non_peel_atk_steps = 0
        self.peel_vit_loss_total = 0.0
        self.team_vit_loss_total = 0.0

    def observe_for_skill(self, obs: np.ndarray) -> np.ndarray:
        """Build 6-dim role-conditioned skill observation matching P2 peel_and_cover checkpoints."""
        _xy, vit, _alive = extract_ally_xy_vit(obs, self.race)
        min_d, rx, ry = _nearest_visible_enemy_per_agent(obs, self.race)
        n = obs.shape[0]
        role = self.peel_mask.astype(np.float32)
        sign = np.where(self.peel_mask, -1.0, 1.0)
        extra = np.column_stack([
            sign * rx,
            sign * ry,
            np.minimum(min_d, 1.5),
            vit,
            np.full(n, max(0.0, (self.horizon - self.t) / max(1, self.horizon))),
            role,
        ]).astype(np.float32)
        return np.concatenate([obs, extra], axis=-1)

    def state_for_skill(self, state: np.ndarray) -> np.ndarray:
        extra = np.array(
            [
                float(self.peel_id) / max(1, self.n_agents),
                self.prev_peel_vit,
                max(0.0, (self.horizon - self.t) / max(1, self.horizon)),
            ],
            dtype=np.float32,
        )
        return np.concatenate([state, extra], axis=-1)

    def advance(
        self,
        obs: np.ndarray,
        actions: Optional[np.ndarray] = None,
        native_done: bool = False,
        reward_weights: Optional[Dict[str, float]] = None,
    ) -> Tuple[float, bool, Dict[str, Any]]:
        self.t += 1
        _xy, vit, alive = extract_ally_xy_vit(obs, self.race)
        min_d, _, _ = _nearest_visible_enemy_per_agent(obs, self.race)

        peel_alive = bool(alive[self.peel_id])
        cur_alive = int(alive.sum())
        extra_casualty = cur_alive < self.init_alive_count

        # Count active supporter person-steps this step
        alive_sup = [i for i in self.supporter_ids if bool(alive[i])]
        self.supporter_person_steps += len(alive_sup)

        # Non-peel attack rate (across all alive teammates, regardless of supporter vs base)
        alive_non_peel = [i for i in self.non_peel_ids if bool(alive[i])]
        non_peel_atk = 0.0
        if actions is not None and alive_non_peel:
            non_peel_atk = float(np.mean([int(actions[i]) >= 6 for i in alive_non_peel]))
            self.non_peel_atk_sum += non_peel_atk
            self.non_peel_atk_steps += 1

        # STRICT per-enemy-slot continuous visibility damage (zero fake damage on disappearance!)
        cur_e_vis, cur_e_vit = per_enemy_visibility_and_vitality(obs, self.race)
        step_edmg = 0.0
        for j in range(self.n_agents):
            if self.prev_e_vis[j] and cur_e_vis[j]:
                step_edmg += max(0.0, float(self.prev_e_vit[j] - cur_e_vit[j]))
            elif self.prev_e_vis[j] and not cur_e_vis[j]:
                self.unknown_disappear_events += 1
        self.cum_tracked_enemy_dmg += step_edmg
        self.prev_e_vis, self.prev_e_vit = cur_e_vis, cur_e_vit

        # Peel separation progress: NEVER award fake separation progress when enemy vanishes from sight!
        cur_enemy_visible = bool(min_d[self.peel_id] < 1.99)
        if not cur_enemy_visible:
            self.peel_enemy_unseen_steps += 1
        cur_sep = min(float(min_d[self.peel_id]), 1.2) if (peel_alive and cur_enemy_visible) else self.prev_peel_sep
        sep_prog = (cur_sep - self.prev_peel_sep) if (peel_alive and self.prev_peel_enemy_visible and cur_enemy_visible) else 0.0

        cur_pvit = float(vit[self.peel_id]) if peel_alive else 0.0
        cur_tvit = float(vit[alive_non_peel].mean()) if alive_non_peel else 0.0
        pvit_loss = max(0.0, self.prev_peel_vit - cur_pvit)
        tvit_loss = max(0.0, self.prev_team_vit - cur_tvit)
        self.peel_vit_loss_total += pvit_loss
        self.team_vit_loss_total += tvit_loss

        self.prev_peel_sep = cur_sep
        self.prev_peel_enemy_visible = cur_enemy_visible
        self.prev_peel_vit = cur_pvit
        self.prev_team_vit = cur_tvit

        # Frozen strict acceptance:
        #   - Role A survives, no extra casualty, bounded team vit loss,
        #   - Verified safety: visible distance >= SAFE_DIST or gain >= SEP_GAIN,
        #     OR enemy no longer visible to A with zero HP drop on A (recorded transparently).
        sep_ok = peel_alive and (
            (cur_enemy_visible and (cur_sep >= self.FROZEN_SAFE_DIST or (cur_sep - self.init_peel_sep) >= self.FROZEN_SEP_GAIN))
            or ((not cur_enemy_visible) and pvit_loss < 1e-4)
        )
        self.safe_streak = (self.safe_streak + 1) if sep_ok else 0

        team_loss_ok = (self.init_team_vit - cur_tvit) <= self.FROZEN_MAX_TEAM_VIT_LOSS
        failed = (not peel_alive) or extra_casualty
        safe_done = (not failed) and (self.safe_streak >= 2) and (self.t >= 3) and team_loss_ok
        window_end = (self.t >= self.horizon) or native_done
        success = (not failed) and (safe_done or (window_end and self.safe_streak >= 1 and team_loss_ok))
        done = failed or success or window_end

        # Constrained local reward (zero native win reward!)
        w = reward_weights or {}
        reward = (
            float(w.get("w_sep", 1.5)) * sep_prog
            + float(w.get("w_enemy_dmg", 0.5)) * min(step_edmg, 1.0)
            - float(w.get("w_peel_loss", 2.0)) * pvit_loss
            - float(w.get("w_team_loss", 1.0)) * tvit_loss
            - float(w.get("w_time", 0.04))
            + (float(w.get("w_success", 2.0)) if success else 0.0)
            - (float(w.get("w_fail", 2.0)) if (done and not success) else 0.0)
        )

        if success:
            reason = "success"
        elif not peel_alive:
            reason = "peel_died"
        elif extra_casualty:
            reason = "team_casualty"
        elif window_end and not team_loss_ok:
            reason = "excess_team_loss"
        elif window_end:
            reason = "unsafe_timeout"
        else:
            reason = "active"

        return float(reward), bool(done), dict(
            skill_success=bool(success),
            peel_alive=bool(peel_alive),
            extra_casualty=bool(extra_casualty),
            support_count=self.support_count,
            n_supporters=len(self.supporter_ids),
            supporter_person_steps=int(self.supporter_person_steps),
            peel_sep=round(cur_sep, 4),
            sep_gain=round(cur_sep - self.init_peel_sep, 4),
            peel_vit_loss=round(self.peel_vit_loss_total, 4),
            team_vit_loss=round(max(0.0, self.init_team_vit - cur_tvit), 4),
            cum_tracked_enemy_dmg=round(self.cum_tracked_enemy_dmg, 4),
            unknown_disappear_events=int(self.unknown_disappear_events),
            peel_enemy_unseen_steps=int(self.peel_enemy_unseen_steps),
            non_peel_attack_rate=round(self.non_peel_atk_sum / max(1, self.non_peel_atk_steps), 4),
            skill_steps=int(self.t),
            reason=reason,
        )


# ---------------------------------------------------------------------------
# 3. Role-Split Evaluation Runner (Supports Global or Per-Regime Role Plans)
# ---------------------------------------------------------------------------

class MultiRoleDivisionRunner:
    """Executes frozen successor + Role A peel policy + fixed Role B supporter policy.

    Supports either:
      - a fixed support_mode across all regimes (for Step 2B 2x3 matrix), OR
      - a per-roster-regime plan mapping {melee_heavy, balanced, ranged_only} -> support_mode (for Step 2C).
    Records strict first-trigger prefix action hash, trigger coverage, supporter person-steps,
    clean verifier metrics, and 5-step post-handover recovery!
    """

    def __init__(
        self,
        *,
        cell_name: str,
        successor_model: torch.nn.Module,
        peel_model: Optional[torch.nn.Module],
        supporter_model: Optional[torch.nn.Module],
        regime_plan: Dict[str, str],
        hp_thresh: float = 0.55,
        dist_thresh: float = 0.55,
        max_triggers: int = 1,
        cooldown: int = 8,
        horizon: int = 10,
        n_envs: int = 16,
        device: torch.device = torch.device("cpu"),
    ):
        for k in ROSTER_BUCKETS:
            if regime_plan.get(k) not in SUPPORT_MODES:
                raise ValueError(f"Invalid mode for {k}: {regime_plan.get(k)}")
        self.cell_name = cell_name
        self.cb_model = successor_model.eval()
        self.peel_model = peel_model.eval() if peel_model is not None else None
        self.sup_model = supporter_model.eval() if supporter_model is not None else None
        self.regime_plan = dict(regime_plan)
        self.hp_th = float(hp_thresh)
        self.dist_th = float(dist_thresh)
        self.max_triggers = int(max_triggers)
        self.cooldown = int(cooldown)
        self.horizon = int(horizon)
        self.n_envs = int(n_envs)
        self.device = device
        self.race = "protoss"
        self.n_agents = 5
        self.n_actions = 11

        self.h_cb = torch.zeros(1, n_envs, 5, self.cb_model.hidden_dim, device=device)
        self.h_peel = torch.zeros(1, n_envs, 5, self.peel_model.hidden_dim, device=device) if self.peel_model is not None else None
        self.h_sup = torch.zeros(1, n_envs, 5, self.sup_model.hidden_dim, device=device) if self.sup_model is not None else None
        self.last = torch.zeros(n_envs, 5, 11, device=device)
        self.ids = torch.eye(5, device=device)
        self.state_buf: List[Optional[Dict[str, Any]]] = [None] * n_envs

    def reset_envs(self, env_indices: Sequence[int], obs_batch: np.ndarray, avail_batch: np.ndarray) -> None:
        for b_i, w in enumerate(env_indices):
            self.h_cb[:, w].zero_()
            if self.h_peel is not None:
                self.h_peel[:, w].zero_()
            if self.h_sup is not None:
                self.h_sup[:, w].zero_()
            self.last[w].zero_()
            o0, a0 = obs_batch[b_i], avail_batch[b_i]
            op = classify_opening_regime(extract_public_step_info(o0, a0, self.race))
            mode = self.regime_plan[op["melee_bucket"]]
            self.state_buf[w] = dict(
                op=op,
                planned_mode=mode,
                task=None,
                step=0,
                triggers=0,
                cooldown_until=0,
                first_trigger_meta=None,
                records=[],
                recovery_left=0,
                recovery_peel_id=None,
                recovery_alive_steps=0,
                recovery_atk_sum=0.0,
                recovery_steps=0,
                supporter_person_steps_total=0,
                peel_steps_total=0,
                actions=hashlib.sha256(),
                last_act_np=None,
                closed=False,
            )

    @torch.no_grad()
    def act(self, obs_batch: np.ndarray, avail_batch: np.ndarray, env_indices: Sequence[int], deterministic: bool = True) -> np.ndarray:
        out = np.zeros((len(env_indices), 5), dtype=np.int64)
        for b_i, w in enumerate(env_indices):
            st = self.state_buf[w]
            o, a = obs_batch[b_i], avail_batch[b_i]
            av = torch.as_tensor(a, dtype=torch.float32, device=self.device)

            # 1. Advance post-handover 5-step recovery tracker
            if st["recovery_left"] > 0 and st["last_act_np"] is not None:
                _, _, alive = extract_ally_xy_vit(o, self.race)
                pid = st["recovery_peel_id"]
                if pid is not None and bool(alive[pid]):
                    st["recovery_alive_steps"] += 1
                alive_ids = [i for i in range(5) if bool(alive[i])]
                if alive_ids:
                    st["recovery_atk_sum"] += float(np.mean([int(st["last_act_np"][i]) >= 6 for i in alive_ids]))
                st["recovery_steps"] += 1
                st["recovery_left"] -= 1

            # 2. Advance active peel window
            if st["step"] > 0 and st["task"] is not None:
                _, pdone, prec = st["task"].advance(o, st["last_act_np"], native_done=False)
                if pdone:
                    st["records"].append(prec)
                    st["supporter_person_steps_total"] += int(prec["supporter_person_steps"])
                    st["recovery_left"] = 5
                    st["recovery_peel_id"] = st["task"].peel_id
                    st["task"] = None
                    st["cooldown_until"] = st["step"] + self.cooldown

            # 3. Check strict first-trigger condition (recorded even for mode='none' to verify exact prefix!)
            if st["task"] is None and st["step"] >= st["cooldown_until"] and st["triggers"] < self.max_triggers:
                pid = detect_peel_trigger(o, self.hp_th, self.dist_th, self.race)
                if pid is not None:
                    mode = st["planned_mode"]
                    if st["first_trigger_meta"] is None:
                        st["first_trigger_meta"] = dict(
                            trigger_step=int(st["step"]),
                            peel_id=int(pid),
                            prefix_actions_sha256=st["actions"].hexdigest(),
                            obs_sha256=hashlib.sha256(o.astype(np.float32).tobytes()).hexdigest(),
                            planned_mode=mode,
                        )
                    st["triggers"] += 1
                    if mode != "none" and self.peel_model is not None:
                        sup_cnt = {"peel_b0": "0", "peel_b1": "1", "peel_ball": "all"}[mode]
                        st["task"] = StrictPeelSupportTaskV51(o, peel_id=pid, support_count=sup_cnt, race=self.race, horizon=self.horizon)
                        st["first_trigger_meta"]["supporter_ids"] = list(st["task"].supporter_ids)
                        self.h_peel[:, w].zero_()
                        if self.h_sup is not None:
                            self.h_sup[:, w].zero_()

            # 4. Compute base combat actions (always updated cleanly)
            ot = torch.as_tensor(o, dtype=torch.float32, device=self.device)
            cb_acts, _, _, h_cb_n, _ = self.cb_model.act_step(ot, av, self.last[w], self.ids, self.h_cb[:, w], deterministic=True)
            self.h_cb[:, w].copy_(h_cb_n)
            aa = cb_acts.cpu().numpy()

            # 5. Apply strict per-agent role mask if peel task is active
            if st["task"] is not None and self.peel_model is not None:
                pt = st["task"]
                go = torch.as_tensor(pt.observe_for_skill(o), dtype=torch.float32, device=self.device)
                p_acts, _, _, h_p_n, _ = self.peel_model.act_step(go, av, self.last[w], self.ids, self.h_peel[:, w], deterministic=True)
                self.h_peel[:, w].copy_(h_p_n)
                pa = p_acts.cpu().numpy()

                sa = aa
                if pt.supporter_ids and self.sup_model is not None:
                    s_acts, _, _, h_s_n, _ = self.sup_model.act_step(go, av, self.last[w], self.ids, self.h_sup[:, w], deterministic=True)
                    self.h_sup[:, w].copy_(h_s_n)
                    sa = s_acts.cpu().numpy()

                owners = resolve_roles(
                    {
                        "peel": [bool(x) for x in pt.peel_mask],
                        "support": [bool(x) for x in pt.support_mask],
                        "base": [bool(x) for x in pt.base_mask],
                    },
                    5,
                )
                for i in range(5):
                    if owners[i] == "peel":
                        aa[i] = pa[i]
                    elif owners[i] == "support":
                        aa[i] = sa[i]
                st["peel_steps_total"] += 1

            out[b_i] = aa
            st["last_act_np"] = aa.copy()
            self.last[w].copy_(F.one_hot(torch.as_tensor(aa, dtype=torch.long, device=self.device), num_classes=11).float())
            st["actions"].update(aa.astype("uint8").tobytes())
            st["step"] += 1
        return out

    def on_terminal(self, w: int, obs: np.ndarray, avail: np.ndarray) -> None:
        st = self.state_buf[w]
        if st is None or st["closed"]:
            return
        if st["task"] is not None:
            _, _, prec = st["task"].advance(obs, st["last_act_np"], native_done=True)
            st["records"].append(prec)
            st["supporter_person_steps_total"] += int(prec["supporter_person_steps"])
            st["task"] = None
        st["closed"] = True

    def get_env_telemetry(self, w: int) -> Dict[str, Any]:
        st = self.state_buf[w]
        first_rec = st["records"][0] if st["records"] else None
        rec_steps = st["recovery_steps"]
        return dict(
            cell_name=self.cell_name,
            opening_regime=st["op"],
            planned_mode=st["planned_mode"],
            triggered=bool(st["first_trigger_meta"] is not None),
            first_trigger_meta=st["first_trigger_meta"],
            first_window=first_rec,
            peel_steps_total=int(st["peel_steps_total"]),
            supporter_person_steps_total=int(st["supporter_person_steps_total"]),
            post_handover_recovery=dict(
                steps=int(rec_steps),
                peel_alive_frac=round(st["recovery_alive_steps"] / max(1, rec_steps), 4) if rec_steps > 0 else None,
                team_attack_rate=round(st["recovery_atk_sum"] / max(1, rec_steps), 4) if rec_steps > 0 else None,
            ),
            actions_sha256=st["actions"].hexdigest(),
            step_count=int(st["step"]),
        )


# ---------------------------------------------------------------------------
# 4. Blinded Capability Card, Statistical Selector & LLM Role-Plan Schema
# ---------------------------------------------------------------------------

def role_plan_schema() -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "rationale": {"type": "string"},
            "cited_evidence": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 6},
            "expected_supporter_shift": {"type": "string"},
            "melee_heavy": {"type": "string", "enum": list(SUPPORT_MODES)},
            "balanced": {"type": "string", "enum": list(SUPPORT_MODES)},
            "ranged_only": {"type": "string", "enum": list(SUPPORT_MODES)},
        },
        "required": [
            "rationale",
            "cited_evidence",
            "expected_supporter_shift",
            "melee_heavy",
            "balanced",
            "ranged_only",
        ],
        "additionalProperties": False,
    }


def build_stage2_card(
    version_tag: str,
    base_res: Dict[str, Any],
    mode_results: Dict[str, Dict[str, Any]],
    *,
    local_only: bool = False,
) -> Dict[str, Any]:
    """Construct an anonymized capability card for one Role-A version across modes {none, peel_b0, peel_b1, peel_ball}."""
    all_res = {"none": base_res, **mode_results}
    for r in all_res.values():
        assert_paired(base_res, r)

    card: Dict[str, Any] = dict(
        library_version_id=version_tag,
        n_dev_episodes=len(base_res["episodes"]),
        modes=list(SUPPORT_MODES),
        overall={},
        by_roster={},
    )
    # Global stats first (for shrinkage & summary)
    for mode in SUPPORT_MODES:
        r = all_res[mode]
        eps = r["episodes"]
        n = len(eps)
        w = sum(int(e["won"]) for e in eps)
        tr = [e for e in eps if e["planner_telemetry"]["triggered"]]
        fw = [e["planner_telemetry"]["first_window"] for e in tr if e["planner_telemetry"]["first_window"] is not None]
        loc_succ = sum(int(bool(x["skill_success"])) for x in fw)
        peel_alive = sum(int(bool(x["peel_alive"])) for x in fw)
        avg_sup_steps = float(np.mean([e["planner_telemetry"]["supporter_person_steps_total"] for e in eps]))
        avg_win_steps = float(np.mean([x["skill_steps"] for x in fw])) if fw else 0.0
        avg_team_vloss = float(np.mean([x["team_vit_loss"] for x in fw])) if fw else 0.0
        rec_vals = [
            e["planner_telemetry"]["post_handover_recovery"]["peel_alive_frac"]
            for e in tr
            if e["planner_telemetry"]["post_handover_recovery"]["peel_alive_frac"] is not None
        ]
        entry: Dict[str, Any] = dict(
            n=n,
            trigger_coverage=round(len(tr) / max(1, n), 4),
            local_success_rate=round(loc_succ / max(1, len(fw)), 4) if fw else None,
            peel_alive_rate=round(peel_alive / max(1, len(fw)), 4) if fw else None,
            avg_window_steps=round(avg_win_steps, 2),
            avg_team_vit_loss=round(avg_team_vloss, 4),
            avg_supporter_person_steps=round(avg_sup_steps, 2),
            post_handover_5_peel_alive=round(float(np.mean(rec_vals)), 4) if rec_vals else None,
        )
        if not local_only:
            lo, hi = wilson_ci(w, n)
            ps = paired_subset(r, base_res, [True] * n)
            entry.update(
                wins=w,
                win_rate=round(w / max(1, n), 4),
                ci95=[round(lo, 4), round(hi, 4)],
                handover_H_vs_none_pp=ps["delta_pp"],
                saved_vs_none=ps["saved"],
                lost_vs_none=ps["lost"],
                mcnemar_p_vs_none=ps["p_value"],
            )
        card["overall"][mode] = entry

    for rb in ROSTER_BUCKETS:
        mask = [e["opening_regime"]["melee_bucket"] == rb for e in base_res["episodes"]]
        n_rb = sum(mask)
        rb_dict: Dict[str, Any] = {}
        for mode in SUPPORT_MODES:
            r = all_res[mode]
            sub = [e for e, m in zip(r["episodes"], mask) if m]
            tr = [e for e in sub if e["planner_telemetry"]["triggered"]]
            fw = [e["planner_telemetry"]["first_window"] for e in tr if e["planner_telemetry"]["first_window"] is not None]
            loc_succ = sum(int(bool(x["skill_success"])) for x in fw)
            avg_sup = float(np.mean([e["planner_telemetry"]["supporter_person_steps_total"] for e in sub])) if sub else 0.0
            entry = dict(
                n=n_rb,
                n_triggered=len(tr),
                local_success_rate=round(loc_succ / max(1, len(fw)), 4) if fw else None,
                avg_supporter_person_steps=round(avg_sup, 2),
            )
            if not local_only:
                w = sum(int(e["won"]) for e in sub)
                ps = paired_subset(r, base_res, mask)
                entry.update(
                    wins=w,
                    win_rate=round(w / max(1, n_rb), 4) if n_rb > 0 else None,
                    handover_H_vs_none_pp=ps["delta_pp"],
                    saved_vs_none=ps["saved"],
                    lost_vs_none=ps["lost"],
                    mcnemar_p_vs_none=ps["p_value"],
                )
            rb_dict[mode] = entry
        card["by_roster"][rb] = rb_dict
    return card


def statistical_shrinkage_selector(card: Dict[str, Any], prior_strength: float = 12.0) -> Dict[str, str]:
    """Matched-information non-LLM shrinkage baseline: shrinks per-roster win rate toward global mean."""
    plan: Dict[str, str] = {}
    for rb in ROSTER_BUCKETS:
        best_m, best_score = "none", -1e9
        for m in SUPPORT_MODES:
            g = card["overall"][m]
            r = card["by_roster"][rb][m]
            n_r = r["n"]
            g_wr = float(g["win_rate"])
            r_wr = float(r["win_rate"]) if (n_r > 0 and r["win_rate"] is not None) else g_wr
            shrunk = (n_r * r_wr + prior_strength * g_wr) / (n_r + prior_strength)
            # Tiny tie-break preferring fewer supporter person-steps when shrunk win rate is tied
            score = shrunk - 1e-5 * float(r["avg_supporter_person_steps"])
            if score > best_score:
                best_score = score
                best_m = m
        plan[rb] = best_m
    return plan


def build_disjoint_panel(panel_path: Path, suite: str, n_episodes: int, seed: int) -> Dict[str, Any]:
    if panel_path.exists():
        panel = validate_panel(json.loads(panel_path.read_text()))
        if panel["n_episodes"] == n_episodes:
            return panel
    excl = Exclusions.historical(active=panel_path.parent)
    seen_local = set()
    cases: List[Dict[str, Any]] = []
    for c in candidates(suite, seed, n_episodes * 40):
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
        raise RuntimeError(f"Could not sample {n_episodes} unique cases for {suite}")
    panel = validate_panel(
        dict(
            schema="paired-smacv2-panels-v1",
            study="bicoskill_v51",
            suite=suite,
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
    return panel


def render_stage2_report(summary: Dict[str, Any]) -> str:
    L: List[str] = []
    L.append(f"# BiCoSkill V5.1 Stage 2：净验收器 + 跨角色支援人数协同演化报告（Model: `{summary['model']}`）\n")
    L.append(f"- **运行目录**：`{summary['run_dir']}`")
    L.append(f"- **固定后继控制器**：`{summary['successor_name']}` (`sha256={summary['weights'][summary['successor_name']]['sha256'][:12]}`)")
    L.append(f"- **独立开发测量面板**：`v51_s2_measure_120` (`{summary['measure_panel_sha'][:12]}`)；**独立选择交叉面板**：`v51_s2_select_120` (`{summary['select_panel_sha'][:12]}`)")
    L.append(f"- **原生环境步账本**：`{summary['native_steps']}`（零新增训练步）\n")

    L.append("## 1. 步骤 2B：2×3 角色 A 版本 × 队友支援人数矩阵（`v51_s2_measure_120`，120 局严格配对）")
    L.append("| 单元 | Role A 技能 | 支援人数 $b$ | 胜局 (120) | 胜率 (95% CI) | $H(v,b)$ vs `none` | McNemar $p$ | 触发覆盖 | 净验收成功率 | 支援人步/局 | 交接后5步存活 |")
    L.append("|---|---|---|---:|---|---|---|---|---|---|---|")
    for cid, row in summary["step2B_table"].items():
        loc_str = f"{row['local_success_rate']*100:.1f}%" if row["local_success_rate"] is not None else "—"
        rec_str = f"{row['post_handover_5_peel_alive']*100:.1f}%" if row["post_handover_5_peel_alive"] is not None else "—"
        L.append(
            f"| `{cid}` | {row['role_a']} | `{row['support']}` | **{row['wins']}/{row['n']}** | "
            f"**{row['win_rate']*100:.1f}%** ({row['ci95'][0]*100:.1f}–{row['ci95'][1]*100:.1f}%) | "
            f"{row['h_vs_none_pp']:+.2f} pp (`+{row['saved']}/−{row['lost']}`) | {row['p_vs_none']} | "
            f"{row['trigger_coverage']*100:.1f}% | {loc_str} | "
            f"{row['avg_supporter_person_steps']:.2f} | {rec_str} |"
        )
    L.append("\n**版本 × 支援交互项 $I(x)$（50,000 次配对重采样）：**")
    for k, v in summary["step2B_interactions"].items():
        L.append(f"- `{k}`: **{v['delta_pp']:+.2f} pp** (net `{v['net']:+d}`, 95% CI `[{v['percentile95_pp'][0]:+.2f}, {v['percentile95_pp'][1]:+.2f}] pp`)")

    L.append("\n## 2. 步骤 2C：真实盲化 LLM 分工决策与独立选择集 2×2 交叉实测（`v51_s2_select_120`）")
    L.append("### 2.1 生成的角色分工计划（每类阵容选择 `none / peel_b0 / peel_b1 / peel_ball`）")
    L.append("| 规划来源 | `melee_heavy` | `balanced` | `ranged_only` |")
    L.append("|---|---|---|---|")
    for pname, pdict in summary["step2C_plans"].items():
        L.append(f"| `{pname}` | `{pdict['melee_heavy']}` | `{pdict['balanced']}` | `{pdict['ranged_only']}` |")

    L.append("\n### 2.2 独立选择面板 `v51_s2_select_120` 实跑结果（120/120 严格配对）")
    L.append("| 评估组合 | 胜局 (120) | 胜率 (95% CI) | vs `base_none` | 支援人步/局 |")
    L.append("|---|---:|---|---|---:|")
    for cname, row in summary["step2C_evals"].items():
        L.append(
            f"| `{cname}` | **{row['wins']}/{row['n']}** | "
            f"**{row['win_rate']*100:.1f}%** ({row['ci95'][0]*100:.1f}–{row['ci95'][1]*100:.1f}%) | "
            f"{row['delta_vs_none_pp']:+.2f} pp (`+{row['saved']}/−{row['lost']}`, `p={row['p_vs_none']}`) | "
            f"{row['avg_supporter_person_steps']:.2f} |"
        )
    L.append("\n**2C 关键配对对照：**")
    for k, v in summary["step2C_contrasts"].items():
        if "percentile95_pp" in v:
            L.append(f"- `{k}`: **{v['delta_pp']:+.2f} pp** (net `{v['net']:+d}`, 95% CI `[{v['percentile95_pp'][0]:+.2f}, {v['percentile95_pp'][1]:+.2f}] pp`)")
        else:
            L.append(f"- `{k}`: **{v['delta_pp']:+.2f} pp** (`{v['wins_a']}/{v['n']}` vs `{v['wins_b']}/{v['n']}`, `+{v['saved']}/−{v['lost']}`, McNemar `p={v['p_value']}`)")
    return "\n".join(L) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="BiCoSkill V5.1 Stage 2: Clean Verifier & Cross-Role Support Co-Evolution")
    ap.add_argument("--run", default="bicoskill_v51_stage2_s1320")
    ap.add_argument("--seed", type=int, default=13200000)
    ap.add_argument("--n-episodes", type=int, default=120)
    ap.add_argument("--n-envs", type=int, default=16)
    ap.add_argument("--successor", choices=["successor_f10_r3", "successor_v41_gen"], default="successor_f10_r3")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--backend", default="agy")
    ap.add_argument("--model", default="gemini-4-neon-medium")
    args = ap.parse_args(argv)

    t0 = time.time()
    for p, expected in FROZEN.items():
        if sha(p) != expected:
            raise RuntimeError(f"Frozen file changed: {p}")

    weights_meta: Dict[str, Dict[str, str]] = {}
    for k, p in DEFAULT_WEIGHTS.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing weight {k}: {p}")
        weights_meta[k] = dict(path=str(p), sha256=sha(p))

    run_dir = ROOT / "paper_coev" / "runs" / args.run
    eval_dir = run_dir / "evals"
    panel_dir = run_dir / "panels"
    calls_dir = run_dir / "calls"
    for d in (eval_dir, panel_dir, calls_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Strictly disjoint measurement panel and selection panel!
    p_measure = build_disjoint_panel(panel_dir / f"v51_s2_measure_{args.n_episodes}.json", "v51_s2_measure", args.n_episodes, args.seed)
    p_select = build_disjoint_panel(panel_dir / f"v51_s2_select_{args.n_episodes}.json", "v51_s2_select", args.n_episodes, args.seed + 50000)
    print(f"[V5.1 Stage 2] Disjoint panels ready: measure={p_measure['sha256'][:12]}, select={p_select['sha256'][:12]}", flush=True)

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    m_succ, _ = load_v41_model(DEFAULT_WEIGHTS[args.successor], device)
    m_a_old, _ = load_v41_model(DEFAULT_WEIGHTS["peel_A_old"], device)
    m_a_new, _ = load_v41_model(DEFAULT_WEIGHTS["peel_A_new"], device)
    m_sup_b, _ = load_v41_model(DEFAULT_WEIGHTS["supporter_B"], device)

    native_dir = run_dir / "native" / f"s_{int(time.time())}"
    vec = LedgerEnv(n_envs=args.n_envs, directory=native_dir, base_seed=args.seed + 13)

    def _run_eval(name: str, panel: Dict[str, Any], peel_m: Optional[torch.nn.Module], sup_m: Optional[torch.nn.Module], plan: Dict[str, str]) -> Dict[str, Any]:
        out_p = eval_dir / f"{name}.json"
        if out_p.exists():
            res = json.loads(out_p.read_text())
            if res.get("panel_sha256") == panel["sha256"] and len(res.get("episodes", [])) == panel["n_episodes"]:
                print(f"[V5.1 Stage 2] CACHED {name}: {res['wins']}/{panel['n_episodes']} ({res['win_rate']*100:.1f}%)", flush=True)
                return res
        runner = MultiRoleDivisionRunner(
            cell_name=name,
            successor_model=m_succ,
            peel_model=peel_m,
            supporter_model=sup_m,
            regime_plan=plan,
            hp_thresh=0.55,
            dist_thresh=0.55,
            max_triggers=1,
            cooldown=8,
            horizon=10,
            n_envs=args.n_envs,
            device=device,
        )
        res = vec.evaluate_panel(panel, runner, column="dev_eval")
        save_json(out_p, res)
        print(f"[V5.1 Stage 2] DONE   {name}: {res['wins']}/{panel['n_episodes']} ({res['win_rate']*100:.1f}%)", flush=True)
        return res

    try:
        # ---- Step 2B: 2x3 Role-A version x support count on `v51_s2_measure_120` ----
        def _uniform(mode: str) -> Dict[str, str]:
            return {rb: mode for rb in ROSTER_BUCKETS}

        res_m_none = _run_eval("m__base_none", p_measure, None, None, _uniform("none"))
        res_m = {
            "A_old__b0": _run_eval("m__A_old__b0", p_measure, m_a_old, m_sup_b, _uniform("peel_b0")),
            "A_old__b1": _run_eval("m__A_old__b1", p_measure, m_a_old, m_sup_b, _uniform("peel_b1")),
            "A_old__ball": _run_eval("m__A_old__ball", p_measure, m_a_old, m_sup_b, _uniform("peel_ball")),
            "A_new__b0": _run_eval("m__A_new__b0", p_measure, m_a_new, m_sup_b, _uniform("peel_b0")),
            "A_new__b1": _run_eval("m__A_new__b1", p_measure, m_a_new, m_sup_b, _uniform("peel_b1")),
            "A_new__ball": _run_eval("m__A_new__ball", p_measure, m_a_new, m_sup_b, _uniform("peel_ball")),
        }

        # Build blinded capability cards for K_old (v1) and K_new (v2) + local-only card for K_new
        card_old = build_stage2_card(
            "skill_library_alpha",
            res_m_none,
            {"peel_b0": res_m["A_old__b0"], "peel_b1": res_m["A_old__b1"], "peel_ball": res_m["A_old__ball"]},
            local_only=False,
        )
        card_new = build_stage2_card(
            "skill_library_beta",
            res_m_none,
            {"peel_b0": res_m["A_new__b0"], "peel_b1": res_m["A_new__b1"], "peel_ball": res_m["A_new__ball"]},
            local_only=False,
        )
        card_new_local = build_stage2_card(
            "skill_library_beta_local_only",
            res_m_none,
            {"peel_b0": res_m["A_new__b0"], "peel_b1": res_m["A_new__b1"], "peel_ball": res_m["A_new__ball"]},
            local_only=True,
        )
        save_json(run_dir / "cards" / "card_K_old.json", card_old)
        save_json(run_dir / "cards" / "card_K_new.json", card_new)
        save_json(run_dir / "cards" / "card_K_new_local_only.json", card_new_local)

        # ---- Step 2C: Blinded real LLM calls (identical prompt template, ONLY card changes!) ----
        def _ask_llm_plan(call_name: str, card_obj: Dict[str, Any]) -> Dict[str, Any]:
            cdir = calls_dir / call_name
            if (cdir / "response.json").exists():
                return json.loads((cdir / "response.json").read_text())
            prompt = (
                "BiCoSkill Multi-Agent Role Division Planner.\n"
                "You are choosing a mid-battle role-division mode for each observable roster regime "
                "(melee_heavy, balanced, ranged_only) when a threatened ranged ally triggers a finite-horizon peel option.\n"
                "Available modes:\n"
                "  - 'none': keep all 5 units on the base combat controller (0 supporter person-steps)\n"
                "  - 'peel_b0': ONLY Role A executes the peel skill; all 4 teammates stay on base combat\n"
                "  - 'peel_b1': Role A peels + 1 closest teammate switches to support; 3 stay on base combat\n"
                "  - 'peel_ball': Role A peels + all 4 teammates switch to support\n"
                "Goal: maximize team win rate on unseen episodes while avoiding wasteful teammate disruption "
                "(prefer fewer supporter person-steps when expected team win rates are tied or uncertain).\n"
                "Note small sample sizes in some buckets (shrink noisy bucket estimates toward overall H).\n"
                "No tools, files, history, commands, or web. Output strictly valid JSON matching schema.\n"
                + json.dumps(card_obj, sort_keys=True)
            )
            return cli.request(prompt, role_plan_schema(), cdir, provider=args.backend, model=args.model)

        resp_old = _ask_llm_plan("llm_plan_K_old", card_old)
        resp_new = _ask_llm_plan("llm_plan_K_new", card_new)
        resp_local = _ask_llm_plan("llm_plan_K_new_local_only", card_new_local)

        p_llm_old = {rb: resp_old[rb] for rb in ROSTER_BUCKETS}
        p_llm_new = {rb: resp_new[rb] for rb in ROSTER_BUCKETS}
        p_llm_local = {rb: resp_local[rb] for rb in ROSTER_BUCKETS}
        p_stat_old = statistical_shrinkage_selector(card_old)
        p_stat_new = statistical_shrinkage_selector(card_new)

        plans_2c = dict(
            llm_P_old=p_llm_old,
            llm_P_new=p_llm_new,
            llm_P_local_only=p_llm_local,
            stat_P_old=p_stat_old,
            stat_P_new=p_stat_new,
        )
        save_json(run_dir / "plans_2C.json", dict(plans=plans_2c, responses=dict(old=resp_old, new=resp_new, local=resp_local)))

        # Evaluate full 2x2 + baselines on COMPLETELY DISJOINT `v51_s2_select_120`!
        s_none = _run_eval("s__base_none", p_select, None, None, _uniform("none"))
        s_evals = {
            "base_none": s_none,
            "P_old__on__K_old": _run_eval("s__P_old__on__K_old", p_select, m_a_old, m_sup_b, p_llm_old),
            "P_new__on__K_old": _run_eval("s__P_new__on__K_old", p_select, m_a_old, m_sup_b, p_llm_new),
            "P_old__on__K_new": _run_eval("s__P_old__on__K_new", p_select, m_a_new, m_sup_b, p_llm_old),
            "P_new__on__K_new": _run_eval("s__P_new__on__K_new", p_select, m_a_new, m_sup_b, p_llm_new),
            "P_local__on__K_new": _run_eval("s__P_local__on__K_new", p_select, m_a_new, m_sup_b, p_llm_local),
            "stat_P_new__on__K_new": _run_eval("s__stat_P_new__on__K_new", p_select, m_a_new, m_sup_b, p_stat_new),
        }
        for r in s_evals.values():
            assert_paired(s_none, r)

        native_steps = vec.counts()
    finally:
        vec.close()

    # Verify zero training steps
    for col in ("demo", "skill_train", "pre_option", "combat"):
        if native_steps.get(col, 0) != 0:
            raise RuntimeError(f"Non-zero training step in Stage 2: {native_steps}")

    # Assemble Step 2B summary table & interactions
    all_m_mask = [True] * args.n_episodes
    def _w(res: Dict[str, Any]) -> List[int]:
        return [int(e["won"]) for e in res["episodes"]]

    step2B_table = {}
    for cid, role_a, sup_lbl, res in [
        ("base_none", "— (base)", "0", res_m_none),
        ("A_old__b0", "A_old (parent)", "0", res_m["A_old__b0"]),
        ("A_old__b1", "A_old (parent)", "1", res_m["A_old__b1"]),
        ("A_old__ball", "A_old (parent)", "all", res_m["A_old__ball"]),
        ("A_new__b0", "A_new (D1)", "0", res_m["A_new__b0"]),
        ("A_new__b1", "A_new (D1)", "1", res_m["A_new__b1"]),
        ("A_new__ball", "A_new (D1)", "all", res_m["A_new__ball"]),
    ]:
        eps = res["episodes"]
        w = sum(int(e["won"]) for e in eps)
        lo, hi = wilson_ci(w, len(eps))
        ps = paired_subset(res, res_m_none, all_m_mask)
        tr = [e for e in eps if e["planner_telemetry"]["triggered"]]
        fw = [e["planner_telemetry"]["first_window"] for e in tr if e["planner_telemetry"]["first_window"] is not None]
        loc_succ = sum(int(bool(x["skill_success"])) for x in fw)
        rec_vals = [
            e["planner_telemetry"]["post_handover_recovery"]["peel_alive_frac"]
            for e in tr
            if e["planner_telemetry"]["post_handover_recovery"]["peel_alive_frac"] is not None
        ]
        step2B_table[cid] = dict(
            role_a=role_a,
            support=sup_lbl,
            n=len(eps),
            wins=w,
            win_rate=round(w / len(eps), 4),
            ci95=[round(lo, 4), round(hi, 4)],
            h_vs_none_pp=ps["delta_pp"],
            saved=ps["saved"],
            lost=ps["lost"],
            p_vs_none=ps["p_value"],
            trigger_coverage=round(len(tr) / len(eps), 4),
            local_success_rate=round(loc_succ / len(fw), 4) if fw else None,
            avg_supporter_person_steps=round(float(np.mean([e["planner_telemetry"]["supporter_person_steps_total"] for e in eps])), 2),
            post_handover_5_peel_alive=round(float(np.mean(rec_vals)), 4) if rec_vals else None,
        )

    step2B_interactions = {
        "I_support1: (A_new_b1 - A_new_b0) - (A_old_b1 - A_old_b0)": bootstrap_interaction_ci(
            _w(res_m["A_old__b0"]), _w(res_m["A_old__b1"]), _w(res_m["A_new__b0"]), _w(res_m["A_new__b1"])
        ),
        "I_supportAll: (A_new_ball - A_new_b0) - (A_old_ball - A_old_b0)": bootstrap_interaction_ci(
            _w(res_m["A_old__b0"]), _w(res_m["A_old__ball"]), _w(res_m["A_new__b0"]), _w(res_m["A_new__ball"])
        ),
    }

    # Assemble Step 2C summary
    step2C_evals = {}
    for cname, res in s_evals.items():
        eps = res["episodes"]
        w = sum(int(e["won"]) for e in eps)
        lo, hi = wilson_ci(w, len(eps))
        ps = paired_subset(res, s_none, all_m_mask)
        step2C_evals[cname] = dict(
            n=len(eps),
            wins=w,
            win_rate=round(w / len(eps), 4),
            ci95=[round(lo, 4), round(hi, 4)],
            delta_vs_none_pp=ps["delta_pp"],
            saved=ps["saved"],
            lost=ps["lost"],
            p_vs_none=ps["p_value"],
            avg_supporter_person_steps=round(float(np.mean([e["planner_telemetry"]["supporter_person_steps_total"] for e in eps])), 2),
        )

    step2C_contrasts = {
        "Fixed K_new: P_new vs P_old": paired_subset(s_evals["P_new__on__K_new"], s_evals["P_old__on__K_new"], all_m_mask),
        "Fixed K_new: P_new vs P_local_only": paired_subset(s_evals["P_new__on__K_new"], s_evals["P_local__on__K_new"], all_m_mask),
        "Fixed K_new: P_new vs stat_P_new": paired_subset(s_evals["P_new__on__K_new"], s_evals["stat_P_new__on__K_new"], all_m_mask),
        "2x2 Interaction (P_new-P_old)x(K_new-K_old)": bootstrap_interaction_ci(
            _w(s_evals["P_old__on__K_old"]),
            _w(s_evals["P_new__on__K_old"]),
            _w(s_evals["P_old__on__K_new"]),
            _w(s_evals["P_new__on__K_new"]),
        ),
    }

    summary = dict(
        run_dir=str(run_dir),
        model=args.model,
        backend=args.backend,
        successor_name=args.successor,
        weights=weights_meta,
        measure_panel_sha=p_measure["sha256"],
        select_panel_sha=p_select["sha256"],
        native_steps=native_steps,
        elapsed_sec=round(time.time() - t0, 1),
        step2B_table=step2B_table,
        step2B_interactions=step2B_interactions,
        step2C_plans=plans_2c,
        step2C_evals=step2C_evals,
        step2C_contrasts=step2C_contrasts,
    )
    save_json(run_dir / "stage2_summary.json", summary)
    report_p = run_dir / "V51_STAGE2_REPORT.md"
    report_p.write_text(render_stage2_report(summary))
    print(f"[V5.1 Stage 2 COMPLETE] Report written to {report_p} ({summary['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
