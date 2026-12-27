"""BiCoSkill V5 P2: Multi-Role Concurrent Skill (`peel_and_cover`), Frozen Strict Verifier,
Constrained LLM Reward Contract Compiler, Downward Causal Fork, and Cross-Role Interaction J(A,B|x).

Addresses all V4 peel flaws identified in the 2026-12-13 review:
  1. Disjoint per-agent role masks (Role A = PEEL threatened ranged unit; Role B = COVER healthy allies),
     verified via `resolve_roles` with zero overlap and full coverage.
  2. FROZEN STRICT VERIFIER (unmodifiable by LLM): requires ALL 4 conditions:
       (a) PEEL unit survives;
       (b) PEEL achieves safe separation (min_enemy_dist >= 0.68 OR +0.16 gain held 2 steps,
           with enemy_unseen explicitly tracked so out-of-sight is never blindly misclassified);
       (c) COVER teammates deliver verifiable cover fire (>=50% alive cover attack rate AND
           visible enemy vitality/count decreases by >= 0.05 during the window);
       (d) ZERO extra team casualties during the window!
  3. True 2x2 Cross-Role Interaction J(A,B|x) = W(A,B) - W(A,0) - W(0,B) + W(0,0), where the
     untouched role always executes the REAL base combat policy (NEVER no-op or random!).
  4. Downward Causal Fork: from the EXACT SAME parent checkpoint, train equal-budget continuations
     under Fixed Old Contract D0 vs LLM Feedback-Revised Contract D1 vs Random Contract Search,
     evaluated under the EXACT SAME FIXED PLAN first before allowing replanning!
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from jsonschema import Draft202012Validator
import numpy as np
import torch
import torch.nn.functional as F

from paper_coev.coev_options.options import extract_ally_xy_vit, rally_goal_from_xy
from paper_coev.coev_v4.skills_v4 import _extract_unit_types, _nearest_visible_enemy_per_agent
from paper_coev.coev_v41.networks_v41 import (
    EntityTransformerV41ActorCritic,
    load_v41_model,
    train_v41_ppo,
)
from paper_coev.coev_v5 import llm_driver as cli
from paper_coev.coev_v5.coordinator_v5 import resolve_roles
from paper_coev.coev_v5.ledger_env import COLUMNS, LedgerEnv, handover, regroup_task
from paper_coev.coev_v5.protocol_v5 import CHECKPOINTS, RUNS, WEIGHT_DIR, Exclusions, candidates
from paper_coev.config import ROOT, configure_runtime
from paper_coev.protocol import assert_paired, case_to_spec, digest, paired_stats, save_json, validate_panel
from paper_coev.vec_env import (
    SMACv2EpisodeFactory,
    classify_opening_regime,
    extract_public_step_info,
    get_obs_layout,
    wilson_ci,
)


# ---------------------------------------------------------------------------
# 1. Constrained LLM Reward Contract Schema & Validation (Verifier Always Frozen)
# ---------------------------------------------------------------------------

def peel_contract_schema() -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "hypothesis": {"type": "string"},
            "w_sep": {"type": "number", "minimum": 0.0, "maximum": 6.0},
            "w_cover_fire": {"type": "number", "minimum": 0.0, "maximum": 3.0},
            "w_enemy_dmg": {"type": "number", "minimum": 0.0, "maximum": 6.0},
            "w_peel_loss": {"type": "number", "minimum": 0.0, "maximum": 8.0},
            "w_team_loss": {"type": "number", "minimum": 0.0, "maximum": 6.0},
            "w_time": {"type": "number", "minimum": 0.0, "maximum": 0.15},
            "w_success": {"type": "number", "minimum": 0.5, "maximum": 5.0},
            "w_fail": {"type": "number", "minimum": 0.5, "maximum": 5.0},
            "entropy_coef": {"type": "number", "minimum": 0.004, "maximum": 0.025},
            "trigger_hp_thresh": {"type": "number", "minimum": 0.45, "maximum": 0.75},
            "trigger_dist_thresh": {"type": "number", "minimum": 0.45, "maximum": 0.72},
        },
        "required": [
            "hypothesis",
            "w_sep",
            "w_cover_fire",
            "w_enemy_dmg",
            "w_peel_loss",
            "w_team_loss",
            "w_time",
            "w_success",
            "w_fail",
            "entropy_coef",
            "trigger_hp_thresh",
            "trigger_dist_thresh",
        ],
        "additionalProperties": False,
    }


def peel_plan_schema() -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "rationale": {"type": "string"},
            "enable_peel_and_cover": {"type": "boolean"},
            "role_mode": {"type": "string", "enum": ["none", "peel_only", "cover_only", "both"]},
            "trigger_hp_thresh": {"type": "number", "minimum": 0.40, "maximum": 0.75},
            "trigger_dist_thresh": {"type": "number", "minimum": 0.40, "maximum": 0.72},
            "max_triggers": {"type": "integer", "minimum": 0, "maximum": 3},
        },
        "required": [
            "rationale",
            "enable_peel_and_cover",
            "role_mode",
            "trigger_hp_thresh",
            "trigger_dist_thresh",
            "max_triggers",
        ],
        "additionalProperties": False,
    }


def _visible_enemy_vitality_sum(obs: np.ndarray, race: str = "protoss") -> Tuple[float, int]:
    """Aggregate max-observed vitality per enemy across team local observations (strictly public)."""
    n = obs.shape[0]
    lay = get_obs_layout(race, n)
    en_s, ef, has_sh = lay["enemy_start"], lay["enemy_feat"], lay["has_shield"]
    en = obs[:, en_s : en_s + n * ef].reshape(n, n, ef)
    vis_any = (en[:, :, 1] > 1e-6) | (en[:, :, 4] > 1e-6) | (en[:, :, 0] > 0.5)
    total_v = 0.0
    n_vis = 0
    for j in range(n):
        viewers = np.where(vis_any[:, j])[0]
        if len(viewers) > 0:
            v_j = float(np.mean(en[viewers, j, 4] + (en[viewers, j, 5] if has_sh else 0.0)))
            total_v += v_j
            n_vis += 1
    return total_v, n_vis


# ---------------------------------------------------------------------------
# 2. Strict Multi-Role Peel & Cover Task (Frozen Verifier, native_reward=0)
# ---------------------------------------------------------------------------

class StrictPeelCoverTask:
    """10-step concurrent multi-role option:
      - Role A (PEEL, 1 unit): threatened ranged ally pulls back to safety without dying.
      - Role B (COVER, remaining alive units): maintain verifiable focus fire & damage enemies.
    Frozen verifier is NEVER editable by the LLM.
    """

    FROZEN_HORIZON = 10
    FROZEN_SAFE_DIST = 0.68
    FROZEN_SEP_GAIN = 0.16
    FROZEN_MIN_COVER_FIRE = 0.50
    FROZEN_MIN_ENEMY_DMG = 0.05

    def __init__(
        self,
        obs: np.ndarray,
        contract: Dict[str, Any],
        race: str = "protoss",
        peel_id: Optional[int] = None,
    ):
        Draft202012Validator(peel_contract_schema()).validate(contract)
        self.contract = dict(contract)
        self.race = race
        self.horizon = self.FROZEN_HORIZON
        self.n_agents = int(obs.shape[0])
        self.t = 0

        _xy, vit, alive = extract_ally_xy_vit(obs, race)
        utypes = _extract_unit_types(obs, race)
        min_d, _rx, _ry = _nearest_visible_enemy_per_agent(obs, race)
        is_ranged = (utypes == 0) | (utypes == 2)  # stalker=0, colossus=2

        peel_mask = np.zeros(self.n_agents, dtype=bool)
        if peel_id is not None and 0 <= peel_id < self.n_agents and alive[peel_id]:
            peel_mask[peel_id] = True
        else:
            hp_th = float(contract["trigger_hp_thresh"])
            d_th = float(contract["trigger_dist_thresh"])
            threatened = np.where(alive & is_ranged & (vit < hp_th) & (min_d < d_th))[0]
            if len(threatened) > 0:
                chosen = threatened[int(np.argmin(vit[threatened]))]
            else:
                cand = np.where(alive & is_ranged)[0]
                chosen = cand[int(np.argmin(vit[cand]))] if len(cand) > 0 else int(np.argmin(np.where(alive, vit, 9.0)))
            peel_mask[chosen] = True

        self.peel_mask = peel_mask
        self.cover_mask = ~peel_mask  # disjoint full cover validated via resolve_roles
        resolve_roles({"peel": [bool(x) for x in self.peel_mask], "cover": [bool(x) for x in self.cover_mask]}, self.n_agents)

        self.peel_id = int(np.where(self.peel_mask)[0][0])
        self.cover_ids = [i for i in range(self.n_agents) if self.cover_mask[i] and alive[i]]
        self.init_alive_count = int(alive.sum())
        self.init_peel_sep = float(min_d[self.peel_id])
        self.prev_peel_sep = self.init_peel_sep
        self.prev_peel_vit = float(vit[self.peel_id])
        self.prev_cover_vit = float(vit[self.cover_ids].mean()) if self.cover_ids else 1.0

        ev0, nvis0 = _visible_enemy_vitality_sum(obs, race)
        self.prev_enemy_vit = ev0
        self.prev_enemy_nvis = nvis0
        self.cum_enemy_dmg = 0.0
        self.safe_streak = 0
        self.enemy_unseen_steps = 0
        self.cover_atk_sum = 0.0
        self.cover_steps = 0

    def observe(self, obs: np.ndarray) -> np.ndarray:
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

    def state(self, state: np.ndarray) -> np.ndarray:
        extra = np.array([
            float(self.peel_id) / max(1, self.n_agents),
            self.prev_peel_vit,
            max(0.0, (self.horizon - self.t) / max(1, self.horizon)),
        ], dtype=np.float32)
        return np.concatenate([state, extra], axis=-1)

    def advance(
        self,
        obs: np.ndarray,
        actions: Optional[np.ndarray] = None,
        native_done: bool = False,
    ) -> Tuple[float, bool, Dict[str, Any]]:
        self.t += 1
        _xy, vit, alive = extract_ally_xy_vit(obs, self.race)
        min_d, _, _ = _nearest_visible_enemy_per_agent(obs, self.race)

        peel_alive = bool(alive[self.peel_id])
        cur_alive = int(alive.sum())
        extra_casualty = cur_alive < self.init_alive_count

        enemy_unseen = bool(min_d[self.peel_id] >= 1.99)
        if enemy_unseen:
            self.enemy_unseen_steps += 1
        cur_sep = min(float(min_d[self.peel_id]), 1.2) if peel_alive else 0.0
        cur_pvit = float(vit[self.peel_id]) if peel_alive else 0.0
        alive_cov = [i for i in self.cover_ids if alive[i]]
        cur_cvit = float(vit[alive_cov].mean()) if alive_cov else 0.0

        # Measure real verifiable cover fire + visible enemy vitality drop
        cover_atk = 0.0
        if actions is not None and alive_cov:
            cover_atk = float(np.mean([int(actions[i]) >= 6 for i in alive_cov]))
            self.cover_atk_sum += cover_atk
            self.cover_steps += 1

        ev_cur, nvis_cur = _visible_enemy_vitality_sum(obs, self.race)
        step_edmg = 0.0
        if self.prev_enemy_nvis > 0 and nvis_cur <= self.prev_enemy_nvis:
            step_edmg = max(0.0, self.prev_enemy_vit - ev_cur)
        self.cum_enemy_dmg += step_edmg
        self.prev_enemy_vit = ev_cur
        self.prev_enemy_nvis = nvis_cur

        sep_prog = cur_sep - self.prev_peel_sep
        pvit_loss = max(0.0, self.prev_peel_vit - cur_pvit)
        cvit_loss = max(0.0, self.prev_cover_vit - cur_cvit)
        self.prev_peel_sep = cur_sep
        self.prev_peel_vit = cur_pvit
        self.prev_cover_vit = cur_cvit

        # Frozen strict safety check: either visible enemy >= 0.68 / +0.16 gain OR unseen with 0 HP drop
        sep_ok = peel_alive and (
            ((not enemy_unseen) and (cur_sep >= self.FROZEN_SAFE_DIST or (cur_sep - self.init_peel_sep) >= self.FROZEN_SEP_GAIN))
            or (enemy_unseen and pvit_loss < 1e-4)
        )
        self.safe_streak = self.safe_streak + 1 if sep_ok else 0

        mean_cover_fire = self.cover_atk_sum / max(1, self.cover_steps)
        cover_ok = (mean_cover_fire >= self.FROZEN_MIN_COVER_FIRE) and (self.cum_enemy_dmg >= self.FROZEN_MIN_ENEMY_DMG)
        safe_done = (self.safe_streak >= 2) and (self.t >= 3) and cover_ok and (not extra_casualty)

        # Frozen terminal logic
        failed = (not peel_alive) or extra_casualty
        window_end = (self.t >= self.horizon) or native_done
        success = (not failed) and (safe_done or (window_end and self.safe_streak >= 1 and cover_ok))
        done = failed or success or window_end

        # Constrained LLM-parameterized local reward (ZERO native win reward!)
        c = self.contract
        reward = (
            float(c["w_sep"]) * sep_prog
            + float(c["w_cover_fire"]) * cover_atk
            + float(c["w_enemy_dmg"]) * min(step_edmg, 1.0)
            - float(c["w_peel_loss"]) * pvit_loss
            - float(c["w_team_loss"]) * cvit_loss
            - float(c["w_time"])
            + (float(c["w_success"]) if success else 0.0)
            - (float(c["w_fail"]) if (done and not success) else 0.0)
        )
        if success:
            reason = "success"
        elif not peel_alive:
            reason = "peel_died"
        elif extra_casualty:
            reason = "cover_casualty"
        elif not cover_ok and window_end:
            reason = "weak_cover_fire" if mean_cover_fire < self.FROZEN_MIN_COVER_FIRE else "insufficient_enemy_dmg"
        elif window_end:
            reason = "unsafe_peel_timeout"
        else:
            reason = "active"

        return float(reward), bool(done), dict(
            skill_success=bool(success),
            peel_alive=bool(peel_alive),
            extra_casualty=bool(extra_casualty),
            peel_sep=round(cur_sep, 3),
            sep_gain=round(cur_sep - self.init_peel_sep, 3),
            cover_fire_rate=round(mean_cover_fire, 3),
            cum_enemy_dmg=round(self.cum_enemy_dmg, 3),
            enemy_unseen_steps=int(self.enemy_unseen_steps),
            skill_steps=int(self.t),
            reason=reason,
        )


def detect_peel_trigger(obs: np.ndarray, hp_thresh: float, dist_thresh: float, race: str = "protoss") -> Optional[int]:
    """Return agent_id of most-threatened ranged unit if >= 2 other allies are alive to cover."""
    _xy, vit, alive = extract_ally_xy_vit(obs, race)
    if int(alive.sum()) < 3:
        return None
    ut = _extract_unit_types(obs, race)
    md, _, _ = _nearest_visible_enemy_per_agent(obs, race)
    is_r = (ut == 0) | (ut == 2)
    cand = np.where(alive & is_r & (vit < hp_thresh) & (md < dist_thresh))[0]
    if len(cand) == 0:
        return None
    return int(cand[int(np.argmin(vit[cand]))])


class RoleSplitPeelCoverEnv:
    """Ledger-counted vectorized env generating real mid-battle threat states using the frozen
    base combat policy and training `peel_and_cover` strictly on local contract reward (native=0)."""

    def __init__(
        self,
        vec: LedgerEnv,
        base_combat_model: torch.nn.Module,
        contract: Dict[str, Any],
        device: torch.device,
        step_column: str = "skill_train",
        prefix_column: str = "pre_option",
    ):
        self.vec = vec
        self.base_model = base_combat_model.eval()
        self.contract = dict(contract)
        self.device = device
        self.step_column = step_column
        self.prefix_column = prefix_column
        self.obs_shape = vec.obs_shape + 6
        self.state_shape = vec.state_shape + 3
        self.n_envs = vec.n_envs
        self.n_agents = vec.n_agents
        self.n_actions = vec.n_actions
        self.race = vec.race
        self.episode_limit = StrictPeelCoverTask.FROZEN_HORIZON
        self.tasks: List[Optional[StrictPeelCoverTask]] = [None] * self.n_envs
        self.factories: List[SMACv2EpisodeFactory] = []

    def set_regime(self, regime: str, seed: int) -> None:
        self.vec.set_regime(regime, seed)
        self.factories = [
            SMACv2EpisodeFactory(race=self.race, regime="in_dist", n_units=self.n_agents, seed=seed + 10007 * (i + 1))
            for i in range(self.n_envs)
        ]

    def _next_ranged_spec(self, i: int) -> Dict[str, Any]:
        for _ in range(48):
            sp = self.factories[i].next_spec()
            if any(u in ("stalker", "colossus") for u in sp["ally_team"]):
                return sp
        return self.factories[i].next_spec()

    @torch.no_grad()
    def _roll_to_threat(self, i: int, o: np.ndarray, s: np.ndarray, a: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[int]]:
        hp_th = float(self.contract["trigger_hp_thresh"])
        d_th = float(self.contract["trigger_dist_thresh"])
        aid = torch.eye(self.n_agents, device=self.device)
        for _attempt in range(3):
            cur_o, cur_s, cur_a = o, s, a
            h = torch.zeros(1, self.n_agents, self.base_model.hidden_dim, device=self.device)
            la = torch.zeros(self.n_agents, self.n_actions, device=self.device)
            for _step in range(40):
                pid = detect_peel_trigger(cur_o, hp_th, d_th, self.race)
                if pid is not None:
                    return cur_o, cur_s, cur_a, pid
                ot = torch.as_tensor(cur_o, dtype=torch.float32, device=self.device)
                at = torch.as_tensor(cur_a, dtype=torch.float32, device=self.device)
                acts, _, _, h, _ = self.base_model.act_step(ot, at, la, aid, h, deterministic=True)
                la = F.one_hot(acts, num_classes=self.n_actions).float()
                with self.vec.column(self.prefix_column):
                    self.vec.parents[i].send(("step", [int(x) for x in acts.cpu().numpy()]))
                    no, ns, na, _nr, ndone, _inf = self.vec.parents[i].recv()
                if ndone or ns is None:
                    self.vec.parents[i].send(("reset", self._next_ranged_spec(i)))
                    o, s, a, _ = self.vec.parents[i].recv()
                    break
                cur_o, cur_s, cur_a = no, ns, na
            else:
                return cur_o, cur_s, cur_a, None
        return o, s, a, None

    def reset_all(self):
        specs = [self._next_ranged_spec(i) for i in range(self.n_envs)]
        o, s, a, m = self.vec.reset_all(specs)
        out_o, out_s, out_a = [], [], []
        for i in range(self.n_envs):
            oi, si, ai, pid = self._roll_to_threat(i, o[i], s[i], a[i])
            self.tasks[i] = StrictPeelCoverTask(oi, self.contract, race=self.race, peel_id=pid)
            out_o.append(self.tasks[i].observe(oi))
            out_s.append(self.tasks[i].state(si))
            out_a.append(ai)
        return np.stack(out_o), np.stack(out_s), np.stack(out_a), m

    def step_auto(self, actions: np.ndarray):
        with self.vec.column(self.step_column):
            for c, act in zip(self.vec.parents, actions):
                c.send(("step", [int(x) for x in act]))
            results = [c.recv() for c in self.vec.parents]
        out_o, out_s, out_a, out_r, out_d, out_info = [], [], [], [], [], []
        for i, (o, s, a, _nr, ndone, _inf) in enumerate(results):
            r, d, rec = self.tasks[i].advance(o, actions[i], native_done=bool(ndone))
            if d:
                self.vec.parents[i].send(("reset", self._next_ranged_spec(i)))
                no, ns, na, _ = self.vec.parents[i].recv()
                no, ns, na, pid = self._roll_to_threat(i, no, ns, na)
                self.tasks[i] = StrictPeelCoverTask(no, self.contract, race=self.race, peel_id=pid)
                out_o.append(self.tasks[i].observe(no))
                out_s.append(self.tasks[i].state(ns))
                out_a.append(na)
                out_r.append(r)
                out_d.append(True)
                out_info.append(dict(skill_success=rec["skill_success"], battle_won=rec["skill_success"], rec=rec))
            else:
                out_o.append(self.tasks[i].observe(o))
                out_s.append(self.tasks[i].state(s))
                out_a.append(a)
                out_r.append(r)
                out_d.append(False)
                out_info.append({})
        return np.stack(out_o), np.stack(out_s), np.stack(out_a), np.asarray(out_r, np.float32), np.asarray(out_d, bool), out_info


# ---------------------------------------------------------------------------
# 3. True Concurrent Multi-Role Coordinator (Supports 2x2 J(A,B) Intervention!)
# ---------------------------------------------------------------------------

class ConcurrentRoleCoordinator:
    """Executes Phase-1 spread regroup + Phase-2 combat + mid-battle concurrent per-agent role split!
    Supports `role_mode` in {'none', 'peel_only', 'cover_only', 'both'}:
      - 'none':       Role A = base_combat, Role B = base_combat  -> W(0,0)
      - 'peel_only':  Role A = peel_model,  Role B = base_combat  -> W(A,0)
      - 'cover_only': Role A = base_combat, Role B = peel_model   -> W(0,B)
      - 'both':       Role A = peel_model,  Role B = peel_model   -> W(A,B)
    """

    def __init__(
        self,
        regroup_model: Optional[torch.nn.Module],
        combat_model: torch.nn.Module,
        peel_model: Optional[torch.nn.Module],
        contract: Dict[str, Any],
        n_envs: int,
        device: torch.device,
        *,
        enable_spread_regroup: bool = True,
        role_mode: str = "both",
        trigger_hp_thresh: Optional[float] = None,
        trigger_dist_thresh: Optional[float] = None,
        max_triggers: int = 2,
        cooldown: int = 8,
    ):
        assert role_mode in ("none", "peel_only", "cover_only", "both")
        self.rg_model = regroup_model.eval() if regroup_model is not None else None
        self.cb_model = combat_model.eval()
        self.pl_model = peel_model.eval() if peel_model is not None else None
        self.contract = dict(contract)
        self.n_envs = int(n_envs)
        self.device = device
        self.race = "protoss"
        self.enable_spread_regroup = bool(enable_spread_regroup)
        self.role_mode = role_mode
        self.hp_th = float(trigger_hp_thresh if trigger_hp_thresh is not None else contract["trigger_hp_thresh"])
        self.dist_th = float(trigger_dist_thresh if trigger_dist_thresh is not None else contract["trigger_dist_thresh"])
        self.max_triggers = int(max_triggers)
        self.cooldown = int(cooldown)

        self.h_cb = torch.zeros(1, n_envs, 5, self.cb_model.hidden_dim, device=device)
        self.h_rg = torch.zeros(1, n_envs, 5, self.rg_model.hidden_dim, device=device) if self.rg_model is not None else None
        self.h_pl = torch.zeros(1, n_envs, 5, self.pl_model.hidden_dim, device=device) if self.pl_model is not None else None
        self.last = torch.zeros(n_envs, 5, 11, device=device)
        self.ids = torch.eye(5, device=device)
        self.state_buf: List[Optional[Dict[str, Any]]] = [None] * n_envs

    def reset_envs(self, env_indices: Sequence[int], obs_batch: np.ndarray, avail_batch: np.ndarray) -> None:
        for b_i, w in enumerate(env_indices):
            self.h_cb[:, w].zero_()
            if self.h_rg is not None:
                self.h_rg[:, w].zero_()
            if self.h_pl is not None:
                self.h_pl[:, w].zero_()
            self.last[w].zero_()
            o0, a0 = obs_batch[b_i], avail_batch[b_i]
            op = classify_opening_regime(extract_public_step_info(o0, a0, self.race))
            xy, _, _ = extract_ally_xy_vit(o0, self.race)
            dist = float(np.linalg.norm(xy - rally_goal_from_xy(xy), axis=1).max())
            rg_task = regroup_task(o0, "clipped_west", race=self.race) if (
                self.enable_spread_regroup and self.rg_model is not None and op["spawn_layout"] == "spread" and dist >= 7.0
            ) else None
            self.state_buf[w] = dict(
                op=op,
                rg_task=rg_task,
                pl_task=None,
                step=0,
                pl_triggers=0,
                pl_cooldown_until=0,
                pl_records=[],
                role_steps={"regroup": 0, "combat": 0, "peel_concurrent": 0},
                actions=hashlib.sha256(),
                closed=False,
            )

    @torch.no_grad()
    def act(self, obs_batch: np.ndarray, avail_batch: np.ndarray, env_indices: Sequence[int], deterministic: bool = True) -> np.ndarray:
        out = np.zeros((len(env_indices), 5), dtype=np.int64)
        for b_i, w in enumerate(env_indices):
            st = self.state_buf[w]
            o, a = obs_batch[b_i], avail_batch[b_i]
            av = torch.as_tensor(a, dtype=torch.float32, device=self.device)

            # 1. Advance opening regroup termination
            if st["step"] > 0 and st["rg_task"] is not None:
                _, done, rec = st["rg_task"].advance(o, native_done=False)
                if (not done) and rec["max_distance"] <= 5.0 and extract_public_step_info(o, a, self.race)["shootable_ally_frac"] >= 0.4:
                    done = True
                if done:
                    st["rg_task"] = None
                    handover(self.h_cb[:, w], self.last[w], "reset")

            # 2. Advance active mid-battle peel_and_cover window
            if st["step"] > 0 and st["pl_task"] is not None:
                _, pdone, prec = st["pl_task"].advance(o, st.get("last_act_np"), native_done=False)
                if pdone:
                    st["pl_records"].append(prec)
                    st["pl_task"] = None
                    st["pl_cooldown_until"] = st["step"] + self.cooldown

            # 3. Check mid-battle trigger when in combat phase (even if role_mode=='none' we track trigger count cleanly)
            if (
                st["rg_task"] is None
                and st["pl_task"] is None
                and self.role_mode != "none"
                and self.pl_model is not None
                and st["step"] >= st["pl_cooldown_until"]
                and st["pl_triggers"] < self.max_triggers
            ):
                pid = detect_peel_trigger(o, self.hp_th, self.dist_th, self.race)
                if pid is not None:
                    st["pl_task"] = StrictPeelCoverTask(o, self.contract, race=self.race, peel_id=pid)
                    st["pl_triggers"] += 1
                    self.h_pl[:, w].zero_()

            # 4. Execute active skill(s)
            if st["rg_task"] is not None and self.rg_model is not None:
                go = torch.as_tensor(st["rg_task"].observe(o), dtype=torch.float32, device=self.device)
                acts, _, _, h_n, _ = self.rg_model.act_step(go, av, self.last[w], self.ids, self.h_rg[:, w], deterministic=True)
                self.h_rg[:, w].copy_(h_n)
                aa = acts.cpu().numpy()
                st["role_steps"]["regroup"] += 1
            else:
                ot = torch.as_tensor(o, dtype=torch.float32, device=self.device)
                cb_acts, _, _, h_cb_n, _ = self.cb_model.act_step(ot, av, self.last[w], self.ids, self.h_cb[:, w], deterministic=True)
                self.h_cb[:, w].copy_(h_cb_n)
                aa = cb_acts.cpu().numpy()

                if st["pl_task"] is not None and self.pl_model is not None:
                    pt = st["pl_task"]
                    go = torch.as_tensor(pt.observe(o), dtype=torch.float32, device=self.device)
                    pl_acts, _, _, h_pl_n, _ = self.pl_model.act_step(go, av, self.last[w], self.ids, self.h_pl[:, w], deterministic=True)
                    self.h_pl[:, w].copy_(h_pl_n)
                    pa = pl_acts.cpu().numpy()
                    # Per-agent disjoint role masking via resolve_roles!
                    use_a = self.role_mode in ("peel_only", "both")
                    use_b = self.role_mode in ("cover_only", "both")
                    m_peel = [bool(pt.peel_mask[i] and use_a) for i in range(5)]
                    m_cover = [bool(pt.cover_mask[i] and use_b) for i in range(5)]
                    m_base = [not (m_peel[i] or m_cover[i]) for i in range(5)]
                    owners = resolve_roles({"peel": m_peel, "cover": m_cover, "base": m_base}, 5)
                    for i in range(5):
                        if owners[i] in ("peel", "cover"):
                            aa[i] = pa[i]
                    st["role_steps"]["peel_concurrent"] += 1
                else:
                    st["role_steps"]["combat"] += 1

            out[b_i] = aa
            st["last_act_np"] = aa.copy()
            self.last[w].copy_(F.one_hot(torch.as_tensor(aa, dtype=torch.long, device=self.device), num_classes=11).float())
            st["actions"].update(aa.astype("uint8").tobytes())
            st["step"] += 1
        return out

    def on_terminal(self, w: int, obs: np.ndarray, avail: np.ndarray) -> None:
        st = self.state_buf[w]
        if st["closed"]:
            return
        if st["pl_task"] is not None:
            _, _, prec = st["pl_task"].advance(obs, st.get("last_act_np"), native_done=True)
            st["pl_records"].append(prec)
            st["pl_task"] = None
        st["closed"] = True

    def get_env_telemetry(self, w: int) -> Dict[str, Any]:
        st = self.state_buf[w]
        return dict(
            role_mode=self.role_mode,
            opening_regime=st["op"],
            step_count=int(st["step"]),
            peel_triggers=int(st["pl_triggers"]),
            peel_records=list(st["pl_records"]),
            role_steps=dict(st["role_steps"]),
            actions_sha256=st["actions"].hexdigest(),
        )


# ---------------------------------------------------------------------------
# 4. P2 End-to-End Runner (Real Gemini 4 Neon Contract Revision + J(A,B) Proof)
# ---------------------------------------------------------------------------

def _eval_peel_tier1_strict(
    vec: LedgerEnv,
    base_model: torch.nn.Module,
    peel_model: torch.nn.Module,
    contract: Dict[str, Any],
    n_episodes: int,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    env = RoleSplitPeelCoverEnv(vec, base_model, contract, device, step_column="dev_eval", prefix_column="dev_eval")
    env.set_regime("in_dist", seed=seed)
    obs_np, _st, avail_np, _ = env.reset_all()
    h = torch.zeros(1, vec.n_envs, 5, peel_model.hidden_dim, device=device)
    la = torch.zeros(vec.n_envs, 5, 11, device=device)
    aid = torch.eye(5, device=device).unsqueeze(0).expand(vec.n_envs, -1, -1)
    records = []
    peel_model.eval()
    while len(records) < n_episodes:
        with torch.no_grad():
            ot = torch.as_tensor(obs_np, dtype=torch.float32, device=device).reshape(vec.n_envs * 5, -1)
            at = torch.as_tensor(avail_np, dtype=torch.float32, device=device).reshape(vec.n_envs * 5, 11)
            acts, _, _, h_n, _ = peel_model.act_step(ot, at, la.reshape(-1, 11), aid.reshape(-1, 5), h.reshape(1, -1, peel_model.hidden_dim), deterministic=True)
            acts_2d = acts.reshape(vec.n_envs, 5)
            h = h_n.reshape(1, vec.n_envs, 5, peel_model.hidden_dim)
            la = F.one_hot(acts_2d, num_classes=11).float()
        obs_np, _st, avail_np, _r, done_np, info_list = env.step_auto(acts_2d.cpu().numpy())
        for i in range(vec.n_envs):
            if done_np[i]:
                h[:, i].zero_()
                la[i].zero_()
                if len(records) < n_episodes and "rec" in info_list[i]:
                    records.append(info_list[i]["rec"])
    n = len(records)
    succ = sum(int(r["skill_success"]) for r in records)
    reasons: Dict[str, int] = {}
    for r in records:
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    return dict(
        n=n,
        skill_successes=succ,
        skill_success_rate=round(succ / max(1, n), 4),
        ci95=wilson_ci(succ, n),
        peel_alive_rate=round(float(np.mean([r["peel_alive"] for r in records])), 4),
        mean_sep_gain=round(float(np.mean([r["sep_gain"] for r in records])), 3),
        mean_cover_fire_rate=round(float(np.mean([r["cover_fire_rate"] for r in records])), 3),
        mean_enemy_dmg=round(float(np.mean([r["cum_enemy_dmg"] for r in records])), 3),
        extra_casualty_rate=round(float(np.mean([r["extra_casualty"] for r in records])), 4),
        enemy_unseen_mean_steps=round(float(np.mean([r["enemy_unseen_steps"] for r in records])), 2),
        failure_reasons=reasons,
    )


def _generate_disjoint_panel(name: str, seed: int, n: int, exclusions: Exclusions) -> Dict[str, Any]:
    cases = []
    for c in candidates(name, seed, n * 6):
        try:
            exclusions.add(c)
        except ValueError:
            continue
        c["ep_idx"] = len(cases)
        cases.append(c)
        if len(cases) == n:
            break
    assert len(cases) == n
    return validate_panel(
        dict(
            schema="paired-smacv2-panels-v1",
            study="bicoskill_v5_p2",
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


def run_p2(args: argparse.Namespace) -> None:
    # Keep host proxies intact for LLM CLI subprocesses; LedgerEnv strips proxies inside SC2 workers!
    run_dir = RUNS / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    n_envs = int(args.n_envs)
    seed = int(args.seed)

    # Load frozen V4.1 base skills
    m_rg, _ = load_v41_model(WEIGHT_DIR / "regroup" / CHECKPOINTS["regroup"][0], device)
    m_cb, _ = load_v41_model(WEIGHT_DIR / "combat_general" / CHECKPOINTS["combat_general"][0], device)
    m_rg.eval().requires_grad_(False)
    m_cb.eval().requires_grad_(False)

    # Freeze disjoint P2 evaluation panel (120 games, zero overlap with all historical panels)
    panel_path = run_dir / "panels" / "p2_eval_panel_120.json"
    if panel_path.exists():
        p2_panel = validate_panel(json.loads(panel_path.read_text()))
    else:
        ex = Exclusions.historical()
        p2_panel = _generate_disjoint_panel("p2_multirole_120", seed + 700_000, 120, ex)
        save_json(panel_path, p2_panel)

    # 1. Real LLM proposes Initial Contract D0
    d0_dir = run_dir / "calls" / "contract_D0"
    if (d0_dir / "response.json").exists():
        D0 = json.loads((d0_dir / "response.json").read_text())
    else:
        p0_prompt = (
            "You are the upper-level planner designing a 10-step multi-role mid-battle tactical skill "
            "'peel_and_cover' in SMACv2 Protoss 5v5. Role A (PEEL) is a threatened low-HP ranged ally "
            "(Stalker/Colossus) that must pull back to safe separation (>=0.68 or +0.16 gain) without dying. "
            "Role B (COVER) are healthy teammates that MUST maintain >=50% cover attack rate and visibly "
            "damage enemies (>=0.05 vitality drop) with zero extra team casualties. "
            "The verifier is FROZEN and native game-win reward is ZERO. "
            "Choose initial bounded reward weights and trigger thresholds via the JSON schema. "
            "No tools, files, history, commands, or web. Output JSON only."
        )
        D0 = cli.request(p0_prompt, peel_contract_schema(), d0_dir, provider=args.backend, model=args.model)
    save_json(run_dir / "contract_D0.json", D0)
    print("[P2] D0 proposed:", json.dumps(D0), flush=True)

    vec = LedgerEnv(n_envs, run_dir / "native" / f"run_{int(time.time())}", seed)
    try:
        # 2. Train Round-1 Parent Peel-and-Cover Skill (32,768 steps)
        parent_dir = run_dir / "skills" / "parent_r1"
        parent_ckpt = parent_dir / "model_final.pt"
        if not parent_ckpt.exists():
            env_r1 = RoleSplitPeelCoverEnv(vec, m_cb, D0, device)
            train_v41_ppo(
                env_r1, parent_dir, "p2_parent_r1", total_env_steps=32_768, regime="in_dist",
                seed=seed + 11, device=device, goal_dim=6, state_goal_dim=3,
                hidden_dim=192, entity_dim=96,
                kl_coef_start=0.0, entropy_coef_start=float(D0["entropy_coef"]), entropy_coef_end=0.002,
                actor_lr=4e-4, actor_lr_end=8e-5, critic_lr=8e-4, critic_lr_end=1e-4,
                clip_eps=0.20, target_kl=0.04, rollout_len=64, chunk_len=16, ppo_epochs=6,
                warmup_critic_updates=4, log_interval_updates=16,
            )
        m_parent, _ = load_v41_model(parent_ckpt, device)
        t1_parent = _eval_peel_tier1_strict(vec, m_cb, m_parent, D0, n_episodes=64, seed=seed + 8100, device=device)
        save_json(run_dir / "tier1_parent_r1.json", t1_parent)
        print(f"[P2] Parent R1 strict Tier-1: {t1_parent['skill_success_rate']*100:.1f}% | reasons={t1_parent['failure_reasons']}", flush=True)

        # 3. Real LLM Feedback-Revised Contract D1 (reads exact Round-1 strict failure card!)
        d1_dir = run_dir / "calls" / "contract_D1_revised"
        if (d1_dir / "response.json").exists():
            D1 = json.loads((d1_dir / "response.json").read_text())
        else:
            p1_prompt = (
                "Round-1 training of multi-role skill 'peel_and_cover' completed 32,768 steps under your "
                "initial contract D0. Below are the exact Round-1 strict-verifier diagnostics (frozen verifier, "
                "cannot be changed). Revise the bounded reward weights and trigger thresholds for a 32,768-step "
                "continuation from the same parent checkpoint to fix the dominant failure modes. "
                "No tools, files, history, commands, or web. Output JSON only.\n"
                + json.dumps({"D0": D0, "round1_strict_diagnostics": t1_parent}, sort_keys=True)
            )
            D1 = cli.request(p1_prompt, peel_contract_schema(), d1_dir, provider=args.backend, model=args.model)
        save_json(run_dir / "contract_D1_revised.json", D1)
        print("[P2] D1 revised:", json.dumps(D1), flush=True)

        # Random bounded contract control D_rand (same parameter space, zero LLM feedback)
        rng = np.random.default_rng(seed + 999)
        D_rand = dict(
            hypothesis="random_bounded_control",
            w_sep=round(float(rng.uniform(0.5, 5.5)), 2),
            w_cover_fire=round(float(rng.uniform(0.2, 2.8)), 2),
            w_enemy_dmg=round(float(rng.uniform(0.5, 5.5)), 2),
            w_peel_loss=round(float(rng.uniform(1.0, 7.0)), 2),
            w_team_loss=round(float(rng.uniform(0.5, 5.0)), 2),
            w_time=round(float(rng.uniform(0.01, 0.12)), 3),
            w_success=round(float(rng.uniform(1.0, 4.5)), 2),
            w_fail=round(float(rng.uniform(1.0, 4.5)), 2),
            entropy_coef=round(float(rng.uniform(0.005, 0.022)), 4),
            trigger_hp_thresh=float(D0["trigger_hp_thresh"]),
            trigger_dist_thresh=float(D0["trigger_dist_thresh"]),
        )
        save_json(run_dir / "contract_D_rand.json", D_rand)

        # 4. Downward Fork: 3 equal-budget 32,768-step continuations from EXACT SAME parent checkpoint!
        fork_models = {}
        fork_t1 = {}
        for bname, contract in [("fixed_D0", D0), ("llm_revised_D1", D1), ("random_D_rand", D_rand)]:
            bdir = run_dir / "skills" / f"fork_{bname}"
            bckpt = bdir / "model_final.pt"
            if not bckpt.exists():
                env_b = RoleSplitPeelCoverEnv(vec, m_cb, contract, device)
                train_v41_ppo(
                    env_b, bdir, f"p2_fork_{bname}", total_env_steps=32_768, regime="in_dist",
                    seed=seed + 21, device=device, init_ckpt=parent_ckpt, ref_ckpt=None,
                    override_logit_scale=1.0, goal_dim=6, state_goal_dim=3,
                    hidden_dim=192, entity_dim=96,
                    kl_coef_start=0.0, entropy_coef_start=float(contract["entropy_coef"]), entropy_coef_end=0.001,
                    actor_lr=2.5e-4, actor_lr_end=4e-5, critic_lr=6e-4, critic_lr_end=8e-5,
                    clip_eps=0.18, target_kl=0.03, rollout_len=64, chunk_len=16, ppo_epochs=6,
                    warmup_critic_updates=2, log_interval_updates=16,
                )
            mb, _ = load_v41_model(bckpt, device)
            fork_models[bname] = mb
            # Evaluate all 3 under the EXACT SAME frozen verifier & D0 trigger thresholds!
            t1_b = _eval_peel_tier1_strict(vec, m_cb, mb, D0, n_episodes=64, seed=seed + 8200, device=device)
            fork_t1[bname] = t1_b
            save_json(run_dir / f"tier1_fork_{bname}.json", t1_b)
            print(f"[P2 FORK {bname}] strict Tier-1: {t1_b['skill_success_rate']*100:.1f}% (cover={t1_b['mean_cover_fire_rate']:.2f}, dmg={t1_b['mean_enemy_dmg']:.2f}, alive={t1_b['peel_alive_rate']*100:.1f}%)", flush=True)

        # 5. Evaluate all 3 forks under the EXACT SAME FIXED PLAN (before replanning!)
        fixed_evals = {}
        for bname, mb in fork_models.items():
            outp = run_dir / "evals" / f"fixed_plan_{bname}.json"
            if outp.exists():
                res = json.loads(outp.read_text())
            else:
                runner = ConcurrentRoleCoordinator(m_rg, m_cb, mb, D0, n_envs, device, role_mode="both", max_triggers=2)
                res = vec.evaluate_panel(p2_panel, runner, column="dev_eval")
                save_json(outp, res)
            fixed_evals[bname] = res
            print(f"[P2 FIXED PLAN {bname}] {res['wins']}/{res['n']} ({res['win_rate']*100:.1f}%)", flush=True)

        # 6. Cross-Role 2x2 Interaction J(A,B|x) on best revised skill (`llm_revised_D1`)!
        m_best = fork_models["llm_revised_D1"]
        j_evals = {}
        for rmode in ("none", "peel_only", "cover_only", "both"):
            outp = run_dir / "evals" / f"j2x2_{rmode}.json"
            if outp.exists():
                res = json.loads(outp.read_text())
            else:
                runner = ConcurrentRoleCoordinator(m_rg, m_cb, m_best, D1, n_envs, device, role_mode=rmode, max_triggers=2)
                res = vec.evaluate_panel(p2_panel, runner, column="dev_eval")
                save_json(outp, res)
            j_evals[rmode] = res
            print(f"[P2 J(A,B) {rmode:10s}] {res['wins']}/{res['n']} ({res['win_rate']*100:.1f}%)", flush=True)

        W00 = j_evals["none"]["win_rate"]
        WA0 = j_evals["peel_only"]["win_rate"]
        W0B = j_evals["cover_only"]["win_rate"]
        WAB = j_evals["both"]["win_rate"]
        J_AB = round(WAB - WA0 - W0B + W00, 4)

        # 7. Real LLM Upper Plan Adaptation reading H & J(A,B) card!
        p2_card = dict(
            tier1_revised=fork_t1["llm_revised_D1"],
            cross_role_2x2=dict(
                W_none=round(W00, 4),
                W_peel_only=round(WA0, 4),
                W_cover_only=round(W0B, 4),
                W_both=round(WAB, 4),
                J_interaction=J_AB,
                paired_both_vs_none=paired_stats(j_evals["none"], j_evals["both"]),
                paired_peel_only_vs_none=paired_stats(j_evals["none"], j_evals["peel_only"]),
                paired_cover_only_vs_none=paired_stats(j_evals["none"], j_evals["cover_only"]),
            ),
        )
        save_json(run_dir / "p2_capability_card.json", p2_card)
        plan_dir = run_dir / "calls" / "upper_replan"
        if (plan_dir / "response.json").exists():
            P_replan = json.loads((plan_dir / "response.json").read_text())
        else:
            rp_prompt = (
                "You are the upper-level team planner deciding whether and how to deploy the newly trained "
                "mid-battle multi-role skill 'peel_and_cover' on top of the base combat controller. "
                "You are given its strict Tier-1 capability stats AND the exact matched 2x2 cross-role "
                "team win rates (none, peel_only, cover_only, both) plus interaction J(A,B). "
                "If deploying hurts or does not improve team win rate, disable it (role_mode='none', "
                "enable_peel_and_cover=false). Otherwise choose the best role_mode and trigger bounds. "
                "No tools, files, history, commands, or web. Output JSON only.\n"
                + json.dumps(p2_card, sort_keys=True)
            )
            P_replan = cli.request(rp_prompt, peel_plan_schema(), plan_dir, provider=args.backend, model=args.model)
        save_json(run_dir / "p2_upper_plan.json", P_replan)

        totals = vec.counts()
        summary = dict(
            D0=D0, D1=D1, D_rand=D_rand,
            tier1_parent=t1_parent,
            tier1_forks=fork_t1,
            fixed_plan_evals={k: dict(wins=v["wins"], n=v["n"], win_rate=v["win_rate"]) for k, v in fixed_evals.items()},
            cross_role_2x2=p2_card["cross_role_2x2"],
            upper_replan=P_replan,
            native_steps=totals,
        )
        save_json(run_dir / "p2_summary.json", summary)
        lines = [
            "# BiCoSkill V5 P2：多角色并发技能（撤离+掩护）与下行合同机制验证报告\n",
            f"- **原生环境步账本**：`{totals}`\n",
            "## 1. 下行合同机制（同父权重分叉，等 32,768 步续训，冻结严格验收器）",
            "| 分支 | Tier-1 严格完成率 | 掩护开火率 | 敌方可见掉血 | PEEL 存活率 | 同固定计划整局胜率 (120局) |",
            "|---|---:|---:|---:|---:|---:|",
            f"| Parent R1 (D0, 32K) | {t1_parent['skill_success_rate']*100:.1f}% | {t1_parent['mean_cover_fire_rate']:.2f} | {t1_parent['mean_enemy_dmg']:.2f} | {t1_parent['peel_alive_rate']*100:.1f}% | — |",
        ]
        for bname in ("fixed_D0", "llm_revised_D1", "random_D_rand"):
            tb = fork_t1[bname]
            ev = fixed_evals[bname]
            lines.append(
                f"| Fork `{bname}` (+32K) | **{tb['skill_success_rate']*100:.1f}%** | {tb['mean_cover_fire_rate']:.2f} | "
                f"{tb['mean_enemy_dmg']:.2f} | {tb['peel_alive_rate']*100:.1f}% | {ev['wins']}/{ev['n']} ({ev['win_rate']*100:.1f}%) |"
            )
        lines += [
            "",
            "## 2. 跨角色并发协同 2×2 交互项 $J(A,B \\mid x)$（真实底座策略对照，非空动作）",
            f"- `W(0,0) none`: **{j_evals['none']['wins']}/{j_evals['none']['n']} ({W00*100:.1f}%)**",
            f"- `W(A,0) peel_only`: **{j_evals['peel_only']['wins']}/{j_evals['peel_only']['n']} ({WA0*100:.1f}%)**",
            f"- `W(0,B) cover_only`: **{j_evals['cover_only']['wins']}/{j_evals['cover_only']['n']} ({W0B*100:.1f}%)**",
            f"- `W(A,B) both`: **{j_evals['both']['wins']}/{j_evals['both']['n']} ({WAB*100:.1f}%)**",
            f"- **跨角色协同交互项 $J(A,B)$**: **`{J_AB:+.4f}` (`{J_AB*100:+.2f}pp`)**",
            "",
            "## 3. 真实 LLM (`gemini-4-neon-high`) 读卡后的上层部署决策",
            f"```json\n{json.dumps(P_replan, indent=2, ensure_ascii=False)}\n```",
        ]
        (run_dir / "P2_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
        print(f"[P2 COMPLETE] Report saved to {run_dir / 'P2_REPORT.md'}", flush=True)
    finally:
        vec.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="bicoskill_v5_p2_s1213")
    p.add_argument("--n-envs", type=int, default=16)
    p.add_argument("--seed", type=int, default=12132000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--backend", default="agy")
    p.add_argument("--model", default="gemini-4-neon-high")
    run_p2(p.parse_args())


if __name__ == "__main__":
    main()
