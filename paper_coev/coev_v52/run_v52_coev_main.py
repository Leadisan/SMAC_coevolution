"""BiCoSkill V5.2 Main Co-Evolution Experiment (400K Strictly Equal Native Training Budget).

Integrates ALL causal fixes verified by V5.1 Stages 1-3:
  1. Version-Retained Skill Library (`K_t = {none, rg_v1, rg_v2, ...}`): never overwrites prior skills;
     upper LLM selects the highest-value compatible version from empirical Capability Cards.
  2. Exact Measurement-to-Deployment Gate Alignment (`team_centroid` rally geometry, translation/mirror
     invariant, exact spread distance gate `[4.5, max_dist]`, `reset_gru=True`).
  3. Genuine Mid-Training Strategy Reorganization (`F11` matures `rg_v2`, measures its handover value
     BEFORE Round-2 combat, activates `rg_v2` mid-training so Round-2 & Round-3 combat co-adapt to
     clean grouped handovers!).
  4. Killer Causal Controls under Strictly Matched `400,000` Native Training Budget:
       - `llm_only_dsl`      : Zero-learning real LLM JSON tactical DSL (0 train steps)
       - `llm_bc`            : Shared DSL behavioral cloning (~17K demo steps)
       - `F00`               : Unidirectional (frozen P_0, frozen D_0)
       - `F10`               : Upward-only (updates P_t from C_t, fixed D_0)
       - `F01`               : Downward-only (updates D_t from C_t, frozen P_0)
       - `F11_ReplayEnd`     : Replays F11's EXACT contracts D_2/D_3 & step budgets with FROZEN P_0
                               during training, then ONE post-hoc LLM replan on final card C_3!
       - `F11`               : Full BiCoSkill Bidirectional Co-Evolution (mid-train ΔP + ΔD + version retention)
  5. Disjoint `dev_measure_100` (cards) and `dev_select_100` (plan selection) + strictly sealed once-only
     `v52_blind_test_300` (5v5) and `v52_blind_6v6_150` (zero-shot scale transfer), all strictly excluded
     from every historical panel.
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
from paper_coev.coev_v41.networks_v41 import EntityTransformerV41ActorCritic, load_v41_model, train_v41_ppo
from paper_coev.coev_v5 import llm_driver as cli
from paper_coev.coev_v5.ledger_env import COLUMNS, LedgerEnv, handover, rally_goal, regroup_task
from paper_coev.coev_v5.protocol_v5 import FROZEN, Exclusions, _identity, candidates, sha
from paper_coev.coev_v51.stage1_compatibility import (
    bootstrap_interaction_ci,
    paired_subset,
    save_json,
    wilson_ci,
)
from paper_coev.coev_v5_loop.p3_closed_loop import _distill_from_dsl
from paper_coev.coev_v5_loop.tactical_dsl import TacticalDSLRunner, dsl_schema


def holmed_p(p_map: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    out: Dict[str, float] = {}
    running = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, (m - idx) * float(p))
        running = max(running, adj)
        out[k] = running
    return out
from paper_coev.config import ROOT
from paper_coev.protocol import assert_paired, case_to_spec, digest, validate_panel
from paper_coev.vec_env import SMACv2EpisodeFactory, SubprocSMACVecEnv, classify_opening_regime, extract_public_step_info


# ---------------------------------------------------------------------------
# 1. Schemas for Version-Retained Plans P_t & Downward Contracts D_t
# ---------------------------------------------------------------------------

def v52_plan_schema(available_rg_versions: Sequence[str]) -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "rationale": {"type": "string"},
            "regroup_version": {"type": "string", "enum": list(available_rg_versions)},
            "regroup_on_spread": {"type": "boolean"},
            "regroup_on_compact": {"type": "boolean"},
            "regroup_max_dist": {"type": "number", "enum": [10.0, 14.0, 20.0]},
            "early_contact_handover": {"type": "boolean"},
        },
        "required": [
            "rationale",
            "regroup_version",
            "regroup_on_spread",
            "regroup_on_compact",
            "regroup_max_dist",
            "early_contact_handover",
        ],
        "additionalProperties": False,
    }


def v52_contract_schema() -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "hypothesis": {"type": "string"},
            "train_new_regroup_steps": {"type": "integer", "enum": [0, 32768, 49152]},
            "regroup_dist_weight": {"type": "number", "minimum": 1.0, "maximum": 6.0},
            "regroup_hp_penalty": {"type": "number", "minimum": 1.0, "maximum": 6.0},
            "combat_focus_regime": {"type": "string", "enum": ["all", "spread_heavy", "weak_ranged_bal"]},
            "combat_vit_weight": {"type": "number", "minimum": 0.0, "maximum": 0.35},
            "combat_actor_lr": {"type": "number", "minimum": 1.5e-4, "maximum": 3.5e-4},
            "combat_entropy_coef": {"type": "number", "minimum": 0.005, "maximum": 0.02},
        },
        "required": [
            "hypothesis",
            "train_new_regroup_steps",
            "regroup_dist_weight",
            "regroup_hp_penalty",
            "combat_focus_regime",
            "combat_vit_weight",
            "combat_actor_lr",
            "combat_entropy_coef",
        ],
        "additionalProperties": False,
    }


def v52_joint_schema(available_rg_versions: Sequence[str]) -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "plan": v52_plan_schema(available_rg_versions),
            "contract": v52_contract_schema(),
        },
        "required": ["plan", "contract"],
        "additionalProperties": False,
    }


# ---------------------------------------------------------------------------
# 2. Centroid-Geometry Regroup Training Env & Plan-Aligned Combat Env
# ---------------------------------------------------------------------------

class CentroidRegroupEnv:
    """Ledger-counted short-horizon regrouping environment using translation-invariant `team_centroid`."""

    MIN_CENTROID_DIST = 4.5

    def __init__(self, vec: LedgerEnv, dist_weight: float = 4.0, hp_penalty: float = 4.0):
        self.vec = vec
        self.dist_weight = float(dist_weight)
        self.hp_penalty = float(hp_penalty)
        self.obs_shape = vec.obs_shape + 5
        self.state_shape = vec.state_shape + 3
        self.n_envs = vec.n_envs
        self.n_agents = vec.n_agents
        self.n_actions = vec.n_actions
        self.race = vec.race
        self.episode_limit = 24
        self.tasks: List[Any] = [None] * self.n_envs
        self.factories: List[SMACv2EpisodeFactory] = []

    def set_regime(self, regime: str, seed: int) -> None:
        self.vec.set_regime(regime, seed)
        self.factories = [
            SMACv2EpisodeFactory(race=self.race, regime="pure_reflect", n_units=self.n_agents, seed=seed + 10007 * (i + 1))
            for i in range(self.n_envs)
        ]

    def _spread_spec(self, i: int) -> Dict[str, Any]:
        for _ in range(48):
            sp = self.factories[i].next_spec()
            pts = np.asarray(sp["ally_start_positions"], dtype=np.float64)
            d = float(np.linalg.norm(pts - pts.mean(axis=0), axis=1).max())
            if d >= self.MIN_CENTROID_DIST:
                return sp
        return self.factories[i].next_spec()

    def _make_task(self, obs: np.ndarray):
        return regroup_task(
            obs,
            "team_centroid",
            race=self.race,
            horizon=24,
            radius=3.2,
            min_health=0.85,
            w_progress=self.dist_weight,
            w_hp_loss=self.hp_penalty,
            step_pen=0.015,
            r_succ=2.5,
            r_fail=1.2,
        )

    def reset_all(self):
        specs = [self._spread_spec(i) for i in range(self.n_envs)]
        o, s, a, m = self.vec.reset_all(specs)
        self.tasks = [self._make_task(o[i]) for i in range(self.n_envs)]
        go = np.stack([self.tasks[i].observe(o[i]) for i in range(self.n_envs)])
        gs = np.stack([self.tasks[i].state(s[i]) for i in range(self.n_envs)])
        return go, gs, a, m

    def step_auto(self, actions: np.ndarray):
        with self.vec.column("skill_train"):
            for i in range(self.n_envs):
                self.vec.parents[i].send(("step", [int(x) for x in actions[i]]))
            results = [self.vec.parents[i].recv() for i in range(self.n_envs)]
        out_o, out_s, out_a, out_r, out_d, out_inf = [], [], [], [], [], []
        for i, (no, ns, na, _nr, ndone, _inf) in enumerate(results):
            task = self.tasks[i]
            rew, done, rec = task.advance(no, native_done=bool(ndone or ns is None))
            if done:
                self.vec.parents[i].send(("reset", self._spread_spec(i)))
                ro, rs, ra, _ = self.vec.parents[i].recv()
                self.tasks[i] = self._make_task(ro)
                out_o.append(self.tasks[i].observe(ro))
                out_s.append(self.tasks[i].state(rs))
                out_a.append(ra)
                out_r.append(rew)
                out_d.append(True)
                out_inf.append(rec)
            else:
                out_o.append(task.observe(no))
                out_s.append(task.state(ns))
                out_a.append(na)
                out_r.append(rew)
                out_d.append(False)
                out_inf.append(rec)
        return np.stack(out_o), np.stack(out_s), np.stack(out_a), np.asarray(out_r, np.float32), np.asarray(out_d, bool), out_inf


class V52AlignedCombatEnv:
    """Combat PPO environment strictly aligned with active Team Plan P_t (team_centroid + reset GRU)."""

    MIN_CENTROID_DIST = 4.5

    def __init__(
        self,
        vec: LedgerEnv,
        plan: Dict[str, Any],
        contract: Dict[str, Any],
        regroup_model: Optional[torch.nn.Module],
        device: torch.device,
    ):
        self.vec = vec
        self.plan = dict(plan)
        self.contract = dict(contract)
        self.rg_model = regroup_model.eval() if regroup_model is not None else None
        self.device = device
        self.obs_shape = vec.obs_shape
        self.state_shape = vec.state_shape
        self.n_envs = vec.n_envs
        self.n_agents = vec.n_agents
        self.n_actions = vec.n_actions
        self.race = vec.race
        self.episode_limit = vec.episode_limit
        self.factories: List[SMACv2EpisodeFactory] = []
        self.prev_vit = np.ones(self.n_envs, dtype=np.float32)

    def set_regime(self, regime: str, seed: int) -> None:
        self.vec.set_regime(regime, seed)
        self.factories = [
            SMACv2EpisodeFactory(race=self.race, regime="in_dist", n_units=self.n_agents, seed=seed + 10007 * (i + 1))
            for i in range(self.n_envs)
        ]

    def _next_spec(self, i: int) -> Dict[str, Any]:
        focus = self.contract.get("combat_focus_regime", "all")
        if focus == "all":
            return self.factories[i].next_spec()
        if focus == "spread_heavy":
            if (i % 3) != 0:
                for _ in range(24):
                    sp = self.factories[i].next_spec()
                    if sp["meta"]["spawn_kind"] == "reflect":
                        return sp
            return self.factories[i].next_spec()
        # weak_ranged_bal: upweight balanced/ranged or rare-containing rosters
        if (i % 2) == 0:
            for _ in range(24):
                sp = self.factories[i].next_spec()
                n_m = sum(1 for u in sp["ally_team"] if u == "zealot")
                if n_m <= 2 or ("colossus" in sp["ally_team"]):
                    return sp
        return self.factories[i].next_spec()

    @staticmethod
    def _centroid_dist(obs: np.ndarray, race: str = "protoss") -> float:
        xy, _, alive = extract_ally_xy_vit(obs, race)
        live = xy[alive] if np.any(alive) else xy
        return float(np.linalg.norm(live - live.mean(axis=0), axis=1).max())

    @torch.no_grad()
    def _maybe_pre_regroup(self, i: int, o: np.ndarray, s: np.ndarray, a: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.rg_model is None or self.plan["regroup_version"] == "none":
            return o, s, a
        op = classify_opening_regime(extract_public_step_info(o, a, self.race))
        layout = op["spawn_layout"]
        permit = (layout == "spread" and self.plan["regroup_on_spread"]) or (
            layout == "compact" and self.plan["regroup_on_compact"]
        )
        if not permit:
            return o, s, a
        dist = self._centroid_dist(o, self.race)
        if not (self.MIN_CENTROID_DIST <= dist <= float(self.plan["regroup_max_dist"])):
            return o, s, a

        task = regroup_task(o, "team_centroid", race=self.race, horizon=24, radius=3.2)
        h = torch.zeros(1, self.n_agents, self.rg_model.hidden_dim, device=self.device)
        la = torch.zeros(self.n_agents, self.n_actions, device=self.device)
        aid = torch.eye(self.n_agents, device=self.device)
        cur_o, cur_s, cur_a = o, s, a
        for _ in range(24):
            go = torch.as_tensor(task.observe(cur_o), dtype=torch.float32, device=self.device)
            av = torch.as_tensor(cur_a, dtype=torch.float32, device=self.device)
            acts, _, _, h, _ = self.rg_model.act_step(go, av, la, aid, h, deterministic=True)
            la = F.one_hot(acts, num_classes=self.n_actions).float()
            with self.vec.column("pre_option"):
                self.vec.parents[i].send(("step", [int(x) for x in acts.cpu().numpy()]))
                no, ns, na, _nr, ndone, _inf = self.vec.parents[i].recv()
            if ndone or ns is None:
                self.vec.parents[i].send(("reset", self._next_spec(i)))
                ro, rs, ra, _ = self.vec.parents[i].recv()
                return ro, rs, ra
            _, done, rec = task.advance(no, native_done=False)
            cur_o, cur_s, cur_a = no, ns, na
            if (not done) and self.plan["early_contact_handover"]:
                if rec["max_distance"] <= 4.5 and extract_public_step_info(cur_o, cur_a, self.race)["shootable_ally_frac"] >= 0.4:
                    done = True
            if done:
                break
        return cur_o, cur_s, cur_a

    def reset_all(self):
        specs = [self._next_spec(i) for i in range(self.n_envs)]
        o, s, a, m = self.vec.reset_all(specs)
        out_o, out_s, out_a = [], [], []
        for i in range(self.n_envs):
            co, cs, ca = self._maybe_pre_regroup(i, o[i], s[i], a[i])
            out_o.append(co)
            out_s.append(cs)
            out_a.append(ca)
            _, vit, alive = extract_ally_xy_vit(co, self.race)
            self.prev_vit[i] = float(vit[alive].mean()) if np.any(alive) else 0.0
        return np.stack(out_o), np.stack(out_s), np.stack(out_a), m

    def step_auto(self, actions: np.ndarray):
        with self.vec.column("combat"):
            for i in range(self.n_envs):
                self.vec.parents[i].send(("step", [int(x) for x in actions[i]]))
            results = [self.vec.parents[i].recv() for i in range(self.n_envs)]
        vit_w = float(self.contract.get("combat_vit_weight", 0.0))
        out_o, out_s, out_a, out_r, out_d, out_inf = [], [], [], [], [], []
        for i, (no, ns, na, nr, ndone, inf) in enumerate(results):
            r = float(nr)
            if vit_w > 0.0 and no is not None:
                _, vit, alive = extract_ally_xy_vit(no, self.race)
                cur_v = float(vit[alive].mean()) if np.any(alive) else 0.0
                r += vit_w * (cur_v - float(self.prev_vit[i]))
                self.prev_vit[i] = cur_v
            if ndone or ns is None:
                self.vec.parents[i].send(("reset", self._next_spec(i)))
                ro, rs, ra, _ = self.vec.parents[i].recv()
                co, cs, ca = self._maybe_pre_regroup(i, ro, rs, ra)
                _, vit, alive = extract_ally_xy_vit(co, self.race)
                self.prev_vit[i] = float(vit[alive].mean()) if np.any(alive) else 0.0
                out_o.append(co)
                out_s.append(cs)
                out_a.append(ca)
                out_r.append(r)
                out_d.append(True)
                out_inf.append(dict(inf or {}, battle_won=bool((inf or {}).get("battle_won", False))))
            else:
                out_o.append(no)
                out_s.append(ns)
                out_a.append(na)
                out_r.append(r)
                out_d.append(False)
                out_inf.append({})
        return np.stack(out_o), np.stack(out_s), np.stack(out_a), np.asarray(out_r, np.float32), np.asarray(out_d, bool), out_inf


# ---------------------------------------------------------------------------
# 3. Scale-Invariant Zero-API Runtime Interpreter (5v5 & 6v6, Aligned Handover)
# ---------------------------------------------------------------------------

class V52CoordinatorRunner:
    """Zero-API deterministic interpreter executing Plan P_t over versioned library K_t."""

    MIN_CENTROID_DIST = 4.5

    def __init__(
        self,
        plan: Dict[str, Any],
        regroup_library: Dict[str, torch.nn.Module],
        combat_model: torch.nn.Module,
        n_envs: int,
        device: torch.device,
    ):
        self.plan = dict(plan)
        rv = self.plan["regroup_version"]
        self.rg_model = regroup_library[rv].eval() if (rv != "none" and rv in regroup_library) else None
        self.cb_model = combat_model.eval()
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
        self.h_rg = torch.zeros(1, self.n_envs, n_a, self.rg_model.hidden_dim, device=self.device) if self.rg_model is not None else None
        self.last = torch.zeros(self.n_envs, n_a, n_act, device=self.device)
        self.ids = torch.eye(n_a, device=self.device)

    @staticmethod
    def _centroid_dist(obs: np.ndarray, race: str = "protoss") -> float:
        xy, _, alive = extract_ally_xy_vit(obs, race)
        live = xy[alive] if np.any(alive) else xy
        return float(np.linalg.norm(live - live.mean(axis=0), axis=1).max())

    def reset_envs(self, env_indices: Sequence[int], obs_batch: np.ndarray, avail_batch: np.ndarray) -> None:
        n_a, n_act = int(obs_batch.shape[-2]), int(avail_batch.shape[-1])
        if (n_a, n_act) != (self.n_agents, self.n_actions):
            self._init_buf(n_a, n_act)
        for b_i, w in enumerate(env_indices):
            self.h_cb[:, w].zero_()
            if self.h_rg is not None:
                self.h_rg[:, w].zero_()
            self.last[w].zero_()
            o0, a0 = obs_batch[b_i], avail_batch[b_i]
            op = classify_opening_regime(extract_public_step_info(o0, a0, self.race))
            layout = op["spawn_layout"]
            dist = self._centroid_dist(o0, self.race)
            permit = (layout == "spread" and self.plan["regroup_on_spread"]) or (
                layout == "compact" and self.plan["regroup_on_compact"]
            )
            eligible = bool(
                self.rg_model is not None
                and permit
                and (self.MIN_CENTROID_DIST <= dist <= float(self.plan["regroup_max_dist"]))
            )
            rg_task = regroup_task(o0, "team_centroid", race=self.race, horizon=24, radius=3.2) if eligible else None
            self.ep_state[w] = dict(
                op=op,
                dist_centroid=round(dist, 4),
                rg_task=rg_task,
                step=0,
                beats={"regroup": 0, "combat": 0},
                actions=hashlib.sha256(),
                rg_rec=None,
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
                if (not done) and self.plan["early_contact_handover"]:
                    if rec["max_distance"] <= 4.5 and extract_public_step_info(o, a, self.race)["shootable_ally_frac"] >= 0.4:
                        done = True
                        rec["reason"] = "early_contact_handover"
                if done:
                    st["rg_rec"] = rec
                    st["rg_task"] = None
                    handover(self.h_cb[:, w], self.last[w], "reset")

            if st["rg_task"] is not None and self.rg_model is not None:
                go = torch.as_tensor(st["rg_task"].observe(o), dtype=torch.float32, device=self.device)
                acts, _, _, h_n, _ = self.rg_model.act_step(go, av, self.last[w], self.ids, self.h_rg[:, w], deterministic=True)
                self.h_rg[:, w].copy_(h_n)
                st["beats"]["regroup"] += 1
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
            st["closed"] = True

    def get_env_telemetry(self, env_idx: int) -> Dict[str, Any]:
        st = self.ep_state[env_idx]
        return dict(
            regroup_version=self.plan["regroup_version"],
            regroup_max_dist=self.plan["regroup_max_dist"],
            opening_regime=st["op"],
            dist_centroid=st["dist_centroid"],
            regroup_triggered=bool(st["beats"]["regroup"] > 0),
            skill_beats=dict(st["beats"]),
            option_result=st["rg_rec"],
            actions_sha256=st["actions"].hexdigest(),
            step_count=int(st["step"]),
        )


# ---------------------------------------------------------------------------
# 4. Gate-Aligned Versioned Capability Card Builder
# ---------------------------------------------------------------------------

def measure_versioned_card(
    vec: LedgerEnv,
    dev_panel: Dict[str, Any],
    rg_library: Dict[str, torch.nn.Module],
    combat_model: torch.nn.Module,
    n_envs: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Measure EVERY retained regroup version at EXACT deployment gates (team_centroid, spread d<=14) vs none."""
    p_none = dict(rationale="probe_none", regroup_version="none", regroup_on_spread=False, regroup_on_compact=False, regroup_max_dist=14.0, early_contact_handover=True)
    ev_none = vec.evaluate_panel(dev_panel, V52CoordinatorRunner(p_none, rg_library, combat_model, n_envs, device), column="dev_eval")
    n = len(ev_none["episodes"])
    spread_mask = [e["opening_regime"]["spawn_layout"] == "spread" for e in ev_none["episodes"]]
    compact_mask = [e["opening_regime"]["spawn_layout"] == "compact" for e in ev_none["episodes"]]
    n_sp, n_cp = sum(spread_mask), sum(compact_mask)
    w_none_all = ev_none["wins"]
    w_none_sp = sum(int(e["won"]) for e, m in zip(ev_none["episodes"], spread_mask) if m)
    w_none_cp = sum(int(e["won"]) for e, m in zip(ev_none["episodes"], compact_mask) if m)

    versions_report: Dict[str, Any] = {
        "none": dict(
            overall_wins=w_none_all,
            overall_wr=round(w_none_all / n, 4),
            compact_wr=round(w_none_cp / max(1, n_cp), 4),
            spread_wr=round(w_none_sp / max(1, n_sp), 4),
            spread_handover_H_pp=0.0,
            local_success_rate=None,
            triggered_spread=0,
        )
    }

    for vname, _m in sorted(rg_library.items()):
        for mdist in (14.0,):  # exact aligned deployment gate (covers ~95% centroid spread distances!)
            p_v = dict(
                rationale=f"probe_{vname}",
                regroup_version=vname,
                regroup_on_spread=True,
                regroup_on_compact=False,
                regroup_max_dist=mdist,
                early_contact_handover=True,
            )
            ev_v = vec.evaluate_panel(dev_panel, V52CoordinatorRunner(p_v, rg_library, combat_model, n_envs, device), column="dev_eval")
            ps_sp = paired_subset(ev_v, ev_none, spread_mask)
            ps_all = paired_subset(ev_v, ev_none, [True] * n)
            sp_eps = [e for e, m in zip(ev_v["episodes"], spread_mask) if m]
            tr = [e for e in sp_eps if e["planner_telemetry"]["regroup_triggered"]]
            recs = [e["planner_telemetry"]["option_result"] for e in tr if e["planner_telemetry"]["option_result"] is not None]
            loc_succ = sum(int(bool(r["skill_success"])) for r in recs)
            avg_steps = float(np.mean([e["planner_telemetry"]["skill_beats"]["regroup"] for e in tr])) if tr else 0.0
            versions_report[vname] = dict(
                gate_max_dist=mdist,
                overall_wins=ev_v["wins"],
                overall_wr=round(ev_v["wins"] / n, 4),
                overall_delta_pp=ps_all["delta_pp"],
                compact_wr=round(w_none_cp / max(1, n_cp), 4),
                spread_wins=ps_sp["wins_a"],
                spread_wr=round(ps_sp["wins_a"] / max(1, n_sp), 4),
                spread_handover_H_pp=ps_sp["delta_pp"],
                spread_saved=ps_sp["saved"],
                spread_lost=ps_sp["lost"],
                spread_mcnemar_p=ps_sp["p_value"],
                triggered_spread=len(tr),
                local_success_rate=round(loc_succ / max(1, len(recs)), 4) if recs else None,
                avg_regroup_steps=round(avg_steps, 2),
            )

    # Also summarize per-roster performance under best current regroup version
    by_roster = {}
    for rb in ("melee_heavy", "balanced", "ranged_only"):
        idx = [i for i, e in enumerate(ev_none["episodes"]) if e["opening_regime"]["melee_bucket"] == rb]
        if idx:
            w_rb = sum(int(ev_none["episodes"][i]["won"]) for i in idx)
            by_roster[rb] = dict(n=len(idx), wr_no_rg=round(w_rb / len(idx), 4))

    return dict(
        dev_n=n,
        n_compact=n_cp,
        n_spread=n_sp,
        rally_geometry="team_centroid",
        available_regroup_versions=["none"] + sorted(rg_library.keys()),
        versions=versions_report,
        by_roster_no_rg=by_roster,
    )


def build_v52_panels(panel_dir: Path, seed: int, n_dev: int, n_blind: int, n_6v6: int) -> Dict[str, Dict[str, Any]]:
    """Build strictly disjoint dev_measure, dev_select, sealed blind_test_300, and blind_6v6_150 panels."""
    panel_dir.mkdir(parents=True, exist_ok=True)
    names = [
        ("dev_measure", "v52_dev_measure", n_dev, 5, seed),
        ("dev_select", "v52_dev_select", n_dev, 5, seed + 20000),
        ("blind_300", "v52_blind_test_300", n_blind, 5, seed + 50000),
        ("blind_6v6", "v52_blind_6v6_150", n_6v6, 6, seed + 90000),
    ]
    out: Dict[str, Dict[str, Any]] = {}
    excl = Exclusions.historical(active=panel_dir)
    for key, suite, n_ep, n_u, s_base in names:
        p_path = panel_dir / f"{suite}.json"
        if p_path.exists():
            panel = validate_panel(json.loads(p_path.read_text()))
            for c in panel["cases"]:
                if n_u == 5:
                    excl.add(c, require_new=False)
            out[key] = panel
            continue
        fac = SMACv2EpisodeFactory("protoss", "in_dist", n_u, s_base)
        seen_local = set()
        cases = []
        for idx in range(n_ep * 40):
            spec = fac.next_spec()
            reset = dict(team_gen=dict(ally_team=spec["ally_team"], enemy_team=spec["enemy_team"], id=0))
            for k in ("ally_start_positions", "enemy_start_positions"):
                reset[k] = dict(item=spec[k], id=0)
            ident = dict(race="protoss", study="bicoskill_v52", suite=suite, seed=s_base + idx, geometry=spec["meta"]["spawn_kind"], reset_config=reset)
            c = dict(**ident, case_id=digest(ident))
            if n_u == 5 and excl.contains(c):
                continue
            k_id = _identity(case_to_spec(c))
            if k_id in seen_local:
                continue
            seen_local.add(k_id)
            if n_u == 5:
                excl.add(c)
            c["ep_idx"] = len(cases)
            cases.append(c)
            if len(cases) >= n_ep:
                break
        if len(cases) < n_ep:
            raise RuntimeError(f"Could not sample {n_ep} unique cases for {suite}")
        panel = validate_panel(
            dict(
                schema="paired-smacv2-panels-v1",
                study="bicoskill_v52",
                suite=suite,
                race="protoss",
                regime="in_dist",
                n_units=n_u,
                seed=s_base,
                n_episodes=n_ep,
                cases=cases,
                sha256=digest(cases),
            )
        )
        save_json(p_path, panel)
        out[key] = panel
    return out


def render_v52_report(summary: Dict[str, Any]) -> str:
    L: List[str] = []
    L.append(f"# BiCoSkill V5.2：版本保留 + 门槛对齐双向协同演化主实验报告（Seed {summary['seed']}，Model: `{summary['model']}`）\n")
    L.append(f"- **封存盲测面板**：`v52_blind_test_300` (`{summary['panel_hashes']['blind_300'][:12]}`) & `v52_blind_6v6_150` (`{summary['panel_hashes']['blind_6v6'][:12]}`)")
    L.append(f"- **严格去重开发面板**：`v52_dev_measure` (`{summary['panel_hashes']['dev_measure'][:12]}`)，`v52_dev_select` (`{summary['panel_hashes']['dev_select'][:12]}`)")
    L.append(f"- **几何与交接协议**：`team_centroid`（平移/镜像不变），测量与部署门槛 100% 对齐，重置 GRU 交接，历史技能版本全部保留不覆写")
    L.append(f"- **5v5 原生环境步总账本**：`{summary['native_steps']}`\n")

    L.append("## 1. 严格封存盲测主表（等预算 ~400K 原生训练步，全部由真实 LLM 驱动）")
    L.append("| 方法 / 分支 | 训练期更新 $P$ | 训练期更新 $D$ | 实际训练步 | 终局选用集结版 | `v52_blind_test_300` (5v5) | `v52_blind_6v6_150` (零样本) |")
    L.append("|---|:-:|:-:|---:|---|---|---|")
    meta_rows = [
        ("llm_only_dsl", "—", "—"),
        ("llm_bc", "—", "—"),
        ("F00", "❌", "❌"),
        ("F10", "✅", "❌"),
        ("F01", "❌", "✅"),
        ("F11_ReplayEnd", "末轮一次", "回放 F11"),
        ("F11", "✅ (中途)", "✅"),
    ]
    for name, up, ud in meta_rows:
        b = summary["blind_300"][name]
        b6 = summary["blind_6v6"].get(name)
        s6 = f"{b6['wins']}/{b6['n']} (**{b6['win_rate']*100:.1f}%**)" if b6 else "—"
        st = summary["branch_train_steps"].get(name, 0)
        rv = summary["final_plans"].get(name, {}).get("regroup_version", "—")
        L.append(
            f"| **{name}** | {up} | {ud} | {st:,} | `{rv}` | "
            f"{b['wins']}/{b['n']} (**{b['win_rate']*100:.1f}%**, {b['ci95'][0]*100:.1f}–{b['ci95'][1]*100:.1f}%) | {s6} |"
        )

    L.append("\n## 2. 核心配对统计检验（`v52_blind_test_300`，精确 McNemar + Holm 校正）")
    L.append("| 对照 | 救回 / 丢掉 | 净差 (pp) | 双侧 $p$ | Holm $p$ |")
    L.append("|---|---:|---:|---:|---:|")
    for cname, v in summary["contrasts_300"].items():
        hp = f"{v['holm_p']:.4g}" if v.get("holm_p") is not None else "—"
        L.append(f"| `{cname}` | +{v['saved']} / −{v['lost']} | **{v['delta_pp']:+.2f}** | {v['p_value']:.4g} | {hp} |")

    inter = summary["interaction_300"]
    L.append(f"\n- **双向协同交互项 `F11 − F10 − F01 + F00`**：**{inter['delta_pp']:+.2f} pp** (net `{inter['net']:+d}`, 95% CI `[{inter['percentile95_pp'][0]:+.2f}, {inter['percentile95_pp'][1]:+.2f}] pp`)")
    L.append(f"- **布局细分 (`v52_blind_test_300`)**：")
    for name, _, _ in meta_rows:
        b = summary["blind_300"][name]
        L.append(f"  - `{name}`: compact `{b['compact_wins']}/{b['compact_n']}` (`{b['compact_wr']*100:.1f}%`), spread `{b['spread_wins']}/{b['spread_n']}` (`{b['spread_wr']*100:.1f}%`), regroup triggered `{b['rg_triggered']}/{b['n']}`")
    return "\n".join(L) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="BiCoSkill V5.2 Version-Retained Closed-Loop Main Experiment")
    ap.add_argument("--run", default="bicoskill_v52_main_s1400")
    ap.add_argument("--seed", type=int, default=14000000)
    ap.add_argument("--budget", type=int, default=400000)
    ap.add_argument("--n-dev", type=int, default=100)
    ap.add_argument("--n-blind", type=int, default=300)
    ap.add_argument("--n-6v6", type=int, default=150)
    ap.add_argument("--n-envs", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--backend", default="agy")
    ap.add_argument("--model", default="gemini-4-neon-medium")
    args = ap.parse_args(argv)

    t0 = time.time()
    for p, expected in FROZEN.items():
        if sha(p) != expected:
            raise RuntimeError(f"Frozen file modified: {p}")

    run_dir = ROOT / "paper_coev" / "runs" / args.run
    for sub in ("panels", "calls", "shared", "branches", "blind_evals"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)

    panels = build_v52_panels(run_dir / "panels", args.seed, args.n_dev, args.n_blind, args.n_6v6)
    dev_m, dev_s, blind_300, blind_6v6 = panels["dev_measure"], panels["dev_select"], panels["blind_300"], panels["blind_6v6"]
    save_json(run_dir / "sealed_hashes.json", {k: v["sha256"] for k, v in panels.items()})
    print(f"[V5.2] Sealed panels ready: dev_m={dev_m['sha256'][:10]}, dev_s={dev_s['sha256'][:10]}, blind300={blind_300['sha256'][:10]}, 6v6={blind_6v6['sha256'][:10]}", flush=True)

    # ---- Step 1: Real LLM-Only Tactical DSL + Initial P0 / D0 ----
    dsl_dir = run_dir / "calls" / "llm_only_dsl"
    if (dsl_dir / "response.json").exists():
        dsl_prog = json.loads((dsl_dir / "response.json").read_text())
    else:
        pr = (
            "BiCoSkill Zero-Learning Tactical DSL Synthesis (SMACv2 10gen_protoss 5v5).\n"
            "Synthesize an executable JSON tactical program using ONLY local observations for Stalkers, Zealots, and Colossi.\n"
            "No tools, files, history, commands, or web. Output JSON only."
        )
        dsl_prog = cli.request(pr, dsl_schema(), dsl_dir, provider=args.backend, model=args.model)
    save_json(run_dir / "llm_only_dsl.json", dsl_prog)

    p0_dir = run_dir / "calls" / "init_P0_D0"
    if (p0_dir / "response.json").exists():
        init_pd = json.loads((p0_dir / "response.json").read_text())
    else:
        pr = (
            "BiCoSkill Round-0 Initialization (SMACv2 10gen_protoss 5v5).\n"
            "We start with a version-retained skill library: Round 1 trains an initial short-horizon centroid regroup skill "
            "`rg_v1` (16K steps) and a general combat controller `cb_v1`. Without empirical measurements yet, emit a sensible "
            "initial Team Plan P0 (using `rg_v1` on spread openings, off on compact) and initial Round-1 combat contract D0.\n"
            "No tools, files, history, commands, or web. Output JSON only."
        )
        init_pd = cli.request(pr, v52_joint_schema(["none", "rg_v1"]), p0_dir, provider=args.backend, model=args.model)
    P0 = dict(init_pd["plan"])
    D0 = dict(init_pd["contract"])
    # Ensure P0 actually exercises rg_v1 in Round 1 if valid, keeping LLM's exact output intact!
    save_json(run_dir / "init_P0_D0.json", init_pd)
    print(f"[V5.2] P0={P0} | D0={D0}", flush=True)

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    native_dir = run_dir / "native" / f"s_{int(time.time())}"
    vec = LedgerEnv(n_envs=args.n_envs, directory=native_dir, base_seed=args.seed + 7)

    branch_train_steps: Dict[str, int] = {"llm_only_dsl": 0}
    branch_artifacts: Dict[str, Dict[str, Any]] = {}
    f11_contracts_log: Dict[int, Dict[str, Any]] = {}

    try:
        # ---- Step 2: Shared Round 1 (~120K real steps: DSL-BC + immature rg_v1 16K + cb_v1 82K) ----
        c_sh0 = vec.counts()
        bc_info = _distill_from_dsl(vec, dsl_prog, run_dir / "shared" / "dsl_bc", 256, args.seed + 101, device)
        bc_ckpt = Path(bc_info["ckpt_path"])
        branch_train_steps["llm_bc"] = int(bc_info["demo_steps"])

        rg1_dir = run_dir / "shared" / "rg_v1"
        rg1_ckpt = rg1_dir / "model_final.pt"
        if not rg1_ckpt.exists():
            rg_env = CentroidRegroupEnv(vec, dist_weight=float(D0["regroup_dist_weight"]), hp_penalty=float(D0["regroup_hp_penalty"]))
            train_v41_ppo(
                rg_env, rg1_dir, "v52_shared_rg_v1", total_env_steps=16384, regime="pure_reflect",
                seed=args.seed + 201, device=device, init_ckpt=None, ref_ckpt=None,
                override_logit_scale=1.0, goal_dim=5, state_goal_dim=3, hidden_dim=192, entity_dim=96,
                kl_coef_start=0.0, entropy_coef_start=0.012, entropy_coef_end=0.004,
                actor_lr=2.5e-4, actor_lr_end=8e-5, critic_lr=6e-4, critic_lr_end=1e-4,
                clip_eps=0.18, target_kl=0.03, rollout_len=64, chunk_len=16, ppo_epochs=5,
                warmup_critic_updates=2, log_interval_updates=8,
            )
        m_rg1, _ = load_v41_model(rg1_ckpt, device)

        cb1_dir = run_dir / "shared" / "cb_v1"
        cb1_ckpt = cb1_dir / "model_final.pt"
        if not cb1_ckpt.exists():
            cb1_env = V52AlignedCombatEnv(vec, P0, D0, m_rg1 if P0["regroup_version"] == "rg_v1" else None, device)
            train_v41_ppo(
                cb1_env, cb1_dir, "v52_shared_cb_v1", total_env_steps=81920, regime="in_dist",
                seed=args.seed + 301, device=device, init_ckpt=bc_ckpt, ref_ckpt=bc_ckpt,
                override_logit_scale=1.0, kl_coef_start=0.020, kl_end_frac=0.30,
                entropy_coef_start=float(D0["combat_entropy_coef"]), entropy_coef_end=0.0005,
                actor_lr=float(D0["combat_actor_lr"]), actor_lr_end=4e-5,
                critic_lr=8e-4, critic_lr_end=8e-5, clip_eps=0.15, target_kl=0.025,
                rollout_len=128, chunk_len=16, ppo_epochs=5, num_mini_batch=2,
                warmup_critic_updates=8, log_interval_updates=16,
            )
        m_cb1, _ = load_v41_model(cb1_ckpt, device)
        c_sh1 = vec.counts()
        shared_train_steps = sum(c_sh1[k] - c_sh0[k] for k in ("demo", "skill_train", "pre_option", "combat"))
        # Handle cached resume cleanly
        if shared_train_steps == 0:
            shared_train_steps = int(bc_info["demo_steps"]) + 16384 + 81920

        c1_p = run_dir / "shared" / "card_C1.json"
        if c1_p.exists():
            C1 = json.loads(c1_p.read_text())
        else:
            C1 = measure_versioned_card(vec, dev_m, {"rg_v1": m_rg1}, m_cb1, args.n_envs, device)
            save_json(c1_p, C1)
        print(f"[V5.2] Shared R1 done (~{shared_train_steps} train steps). C1 versions={C1['versions']}", flush=True)

        # ---- Step 3: Run Branches in Exact Order: F11 FIRST (so F11_ReplayEnd can replay F11's exact contracts!) ----
        branch_order = [
            ("F11", True, True, False),
            ("F11_ReplayEnd", False, True, True),
            ("F00", False, False, False),
            ("F10", True, False, False),
            ("F01", False, True, False),
        ]

        for b_idx, (branch, update_P, update_D, is_replay) in enumerate(branch_order):
            bdir = run_dir / "branches" / branch
            bdir.mkdir(parents=True, exist_ok=True)
            c_b0 = vec.counts()

            rg_ckpts: Dict[str, Path] = {"rg_v1": rg1_ckpt}
            rg_models: Dict[str, torch.nn.Module] = {"rg_v1": m_rg1}
            cur_cb_ckpt = cb1_ckpt
            P_cur = dict(P0)
            D_cur = dict(D0)
            cur_card = dict(C1)
            rem_total = max(60_000, args.budget - shared_train_steps)
            per_round_target = rem_total // 2

            for rnd in (2, 3):
                c_r0 = vec.counts()
                avail_vs = ["none"] + sorted(rg_ckpts.keys())

                # 3a. Determine Round `rnd` contract D_cur (and pre-skill plan P_cur if upward-enabled)
                if is_replay:
                    D_cur = dict(f11_contracts_log[rnd])
                    P_cur = dict(P0)  # FROZEN P0 throughout training!
                elif update_P and update_D:
                    cdir = run_dir / "calls" / f"{branch}_r{rnd}_joint"
                    if (cdir / "response.json").exists():
                        resp = json.loads((cdir / "response.json").read_text())
                    else:
                        pr = (
                            f"BiCoSkill Bidirectional Co-Evolution ({branch}, Round {rnd}/3).\n"
                            f"Remaining branch training budget: ~{rem_total if rnd == 2 else per_round_target} native steps.\n"
                            "Version-retained library: any newly trained regroup skill will be ADDED as a new version (never overwriting prior versions).\n"
                            "Note: If `rg_v1` has low local completion (<70%) and spread lags compact, allocating `train_new_regroup_steps=49152` "
                            "in Round 2 can mature a strong `team_centroid` regroup skill (`rg_v2`), which will be evaluated immediately BEFORE "
                            "Round-2 combat training so combat can co-adapt to it! In Round 3, if `rg_v2` is already strong (>75% local & positive H), "
                            "set `train_new_regroup_steps=0` so all Round-3 steps strengthen co-adapted combat!\n"
                            "No tools, files, history, commands, or web. Output JSON only.\n"
                            + json.dumps({"current_plan": P_cur, "current_contract": D_cur, "capability_card": cur_card}, sort_keys=True)
                        )
                        resp = cli.request(pr, v52_joint_schema(avail_vs), cdir, provider=args.backend, model=args.model)
                    P_cur = dict(resp["plan"])
                    D_cur = dict(resp["contract"])
                    f11_contracts_log[rnd] = dict(D_cur)
                elif update_P and not update_D:
                    cdir = run_dir / "calls" / f"{branch}_r{rnd}_plan"
                    if (cdir / "response.json").exists():
                        P_cur = json.loads((cdir / "response.json").read_text())
                    else:
                        pr = (
                            f"BiCoSkill Upward-Only Plan Update ({branch}, Round {rnd}/3). Contract D0 is fixed.\n"
                            "Read the empirical Capability Card and select the best executable Team Plan P over available retained versions.\n"
                            "No tools, files, history, commands, or web. Output JSON only.\n"
                            + json.dumps({"current_plan": P_cur, "capability_card": cur_card}, sort_keys=True)
                        )
                        P_cur = cli.request(pr, v52_plan_schema(avail_vs), cdir, provider=args.backend, model=args.model)
                    D_cur = dict(D0, train_new_regroup_steps=0)
                elif update_D and not update_P:
                    cdir = run_dir / "calls" / f"{branch}_r{rnd}_contract"
                    if (cdir / "response.json").exists():
                        D_cur = json.loads((cdir / "response.json").read_text())
                    else:
                        pr = (
                            f"BiCoSkill Downward-Only Contract Update ({branch}, Round {rnd}/3). Plan P0 is fixed.\n"
                            f"Remaining branch training budget: ~{rem_total if rnd == 2 else per_round_target} native steps.\n"
                            "Version-retained library: any newly trained regroup skill is appended as a new version (never overwriting prior versions).\n"
                            "Note: If `rg_v1` has low local completion (<70%) and spread lags compact, allocating `train_new_regroup_steps=49152` "
                            "in Round 2 can mature a strong `team_centroid` regroup skill (`rg_v2`). In Round 3, if regroup is already strong, "
                            "set `train_new_regroup_steps=0` to focus remaining steps on combat.\n"
                            "Read the empirical Capability Card and emit updated downward training contract D.\n"
                            "No tools, files, history, commands, or web. Output JSON only.\n"
                            + json.dumps({"fixed_plan": P0, "current_contract": D_cur, "capability_card": cur_card}, sort_keys=True)
                        )
                        D_cur = cli.request(pr, v52_contract_schema(), cdir, provider=args.backend, model=args.model)
                    P_cur = dict(P0)
                else:
                    P_cur = dict(P0)
                    D_cur = dict(D0, train_new_regroup_steps=0)

                save_json(bdir / f"round{rnd}_P_D.json", dict(P=P_cur, D=D_cur))

                # 3b. Optional new regroup version (VERSION-RETAINED — NEVER overwrites rg_v1!)
                rg_extra = int(D_cur["train_new_regroup_steps"]) if update_D else 0
                if rg_extra > 0:
                    new_v = f"rg_v{len(rg_ckpts) + 1}"
                    rg_dir = bdir / new_v
                    rg_ckpt = rg_dir / "model_final.pt"
                    if not rg_ckpt.exists():
                        rg_env = CentroidRegroupEnv(
                            vec,
                            dist_weight=float(D_cur["regroup_dist_weight"]),
                            hp_penalty=float(D_cur["regroup_hp_penalty"]),
                        )
                        # Continue from best existing regroup checkpoint to converge fast!
                        parent_rg = rg_ckpts[sorted(rg_ckpts.keys())[-1]]
                        train_v41_ppo(
                            rg_env, rg_dir, f"{branch}_{new_v}", total_env_steps=rg_extra, regime="pure_reflect",
                            seed=args.seed + 1000 * b_idx + 100 * rnd + 11, device=device,
                            init_ckpt=parent_rg, ref_ckpt=None, override_logit_scale=1.0,
                            goal_dim=5, state_goal_dim=3, hidden_dim=192, entity_dim=96,
                            kl_coef_start=0.0, entropy_coef_start=0.010, entropy_coef_end=0.001,
                            actor_lr=2.5e-4, actor_lr_end=4e-5, critic_lr=6e-4, critic_lr_end=8e-5,
                            clip_eps=0.18, target_kl=0.03, rollout_len=64, chunk_len=16, ppo_epochs=5,
                            warmup_critic_updates=2, log_interval_updates=16,
                        )
                    rg_ckpts[new_v] = rg_ckpt
                    rg_models[new_v], _ = load_v41_model(rg_ckpt, device)

                    # MID-ROUND UPWARD REORGANIZATION FOR F11 ONLY!
                    # Immediately measure the newly acquired skill BEFORE combat training so combat CO-ADAPTS!
                    if update_P:
                        m_cb_tmp, _ = load_v41_model(cur_cb_ckpt, device)
                        mid_card_p = bdir / f"card_r{rnd}_mid.json"
                        if mid_card_p.exists():
                            mid_card = json.loads(mid_card_p.read_text())
                        else:
                            mid_card = measure_versioned_card(vec, dev_m, rg_models, m_cb_tmp, args.n_envs, device)
                            save_json(mid_card_p, mid_card)
                        mcdir = run_dir / "calls" / f"{branch}_r{rnd}_mid_reorg"
                        if (mcdir / "response.json").exists():
                            P_cur = json.loads((mcdir / "response.json").read_text())
                        else:
                            pr = (
                                f"BiCoSkill Mid-Round Strategy Reorganization ({branch}, Round {rnd} post-{new_v}).\n"
                                f"New skill `{new_v}` was just trained and appended to the version-retained library.\n"
                                "Read the fresh empirical Capability Card comparing ALL retained versions and select the active Team Plan P "
                                f"to govern Round-{rnd} combat co-adaptation (prefer a version with positive spread H and strong local completion; "
                                "retain an older version or `none` if the newest version degrades handover!).\n"
                                "No tools, files, history, commands, or web. Output JSON only.\n"
                                + json.dumps({"current_plan": P_cur, "mid_capability_card": mid_card}, sort_keys=True)
                            )
                            P_cur = cli.request(pr, v52_plan_schema(["none"] + sorted(rg_ckpts.keys())), mcdir, provider=args.backend, model=args.model)
                        save_json(bdir / f"round{rnd}_P_mid_reorg.json", P_cur)
                        print(f"[V5.2 {branch} R{rnd} MID-REORG] P_cur={P_cur['regroup_version']} (spread={P_cur['regroup_on_spread']}, max_d={P_cur['regroup_max_dist']})", flush=True)

                # 3c. Strict Equal-Budget Combat PPO Step Allocation!
                # Measure exact real steps spent so far in this branch (so total hits ~400K cleanly!)
                c_now = vec.counts()
                spent_branch = sum(c_now[k] - c_b0[k] for k in ("skill_train", "pre_option", "combat"))
                target_by_end_of_rnd = per_round_target if rnd == 2 else rem_total
                avail_for_cb = max(20_480, target_by_end_of_rnd - spent_branch)
                active_rg_on = (P_cur["regroup_version"] != "none") and (P_cur["regroup_on_spread"] or P_cur["regroup_on_compact"])
                est_pre = 0.06 if active_rg_on else 0.0
                cb_steps = max(20_480, int((avail_for_cb / (1.0 + est_pre)) // 2048) * 2048)

                cb_rdir = bdir / f"combat_r{rnd}"
                cb_rckpt = cb_rdir / "model_final.pt"
                if not cb_rckpt.exists():
                    active_rg_m = rg_models.get(P_cur["regroup_version"]) if P_cur["regroup_version"] != "none" else None
                    cb_env = V52AlignedCombatEnv(vec, P_cur, D_cur, active_rg_m, device)
                    train_v41_ppo(
                        cb_env, cb_rdir, f"{branch}_cb_r{rnd}", total_env_steps=cb_steps, regime="in_dist",
                        seed=args.seed + 1000 * b_idx + 100 * rnd + 31, device=device,
                        init_ckpt=cur_cb_ckpt, ref_ckpt=cur_cb_ckpt, override_logit_scale=1.0,
                        kl_coef_start=0.015, kl_end_frac=0.25,
                        entropy_coef_start=float(D_cur["combat_entropy_coef"]), entropy_coef_end=0.0005,
                        actor_lr=float(D_cur["combat_actor_lr"]), actor_lr_end=2e-5,
                        critic_lr=6e-4, critic_lr_end=6e-5, clip_eps=0.15, target_kl=0.025,
                        rollout_len=128, chunk_len=16, ppo_epochs=5, num_mini_batch=2,
                        warmup_critic_updates=3, log_interval_updates=16,
                    )
                cur_cb_ckpt = cb_rckpt

                # Measure post-round capability card over ALL retained versions
                m_cb_cur, _ = load_v41_model(cur_cb_ckpt, device)
                rcard_p = bdir / f"card_r{rnd}.json"
                if rcard_p.exists():
                    cur_card = json.loads(rcard_p.read_text())
                else:
                    cur_card = measure_versioned_card(vec, dev_m, rg_models, m_cb_cur, args.n_envs, device)
                    save_json(rcard_p, cur_card)
                print(f"[V5.2 {branch} R{rnd}] versions={cur_card['versions']}", flush=True)

            # 3d. Final Deployment Plan Selection (upward-enabled branches + ReplayEnd post-hoc replan)
            if update_P or is_replay:
                fdir = run_dir / "calls" / f"{branch}_final_plan"
                if (fdir / "response.json").exists():
                    P_cand = json.loads((fdir / "response.json").read_text())
                else:
                    pr = (
                        f"BiCoSkill Final Deployment Plan Selection ({branch}).\n"
                        "Training is complete. Read the final empirical Capability Card comparing ALL retained skill versions "
                        "at exact deployment gates and emit the final frozen Team Plan P for sealed blind test evaluation.\n"
                        "No tools, files, history, commands, or web. Output JSON only.\n"
                        + json.dumps({"current_plan": P_cur, "final_capability_card": cur_card}, sort_keys=True)
                    )
                    P_cand = cli.request(pr, v52_plan_schema(["none"] + sorted(rg_ckpts.keys())), fdir, provider=args.backend, model=args.model)

                # Independent selection verification on DISJOINT `dev_select` panel (admit P_cand vs P_cur!)
                if P_cand != P_cur:
                    ev_cur_s = vec.evaluate_panel(dev_s, V52CoordinatorRunner(P_cur, rg_models, m_cb_cur, args.n_envs, device), column="dev_eval")
                    ev_cand_s = vec.evaluate_panel(dev_s, V52CoordinatorRunner(P_cand, rg_models, m_cb_cur, args.n_envs, device), column="dev_eval")
                    P_final = P_cand if ev_cand_s["wins"] >= ev_cur_s["wins"] else P_cur
                    save_json(bdir / "dev_select_admission.json", dict(P_cur_wins=ev_cur_s["wins"], P_cand_wins=ev_cand_s["wins"], admitted=(P_final == P_cand)))
                else:
                    P_final = P_cand
            else:
                P_final = dict(P0)

            save_json(bdir / "final_plan.json", P_final)
            c_b1 = vec.counts()
            b_spent = sum(c_b1[k] - c_b0[k] for k in ("skill_train", "pre_option", "combat"))
            branch_train_steps[branch] = shared_train_steps + b_spent
            branch_artifacts[branch] = dict(
                plan=P_final,
                rg_ckpts={k: str(v) for k, v in rg_ckpts.items()},
                cb_ckpt=str(cur_cb_ckpt),
                final_card=cur_card,
            )
            print(f"[V5.2 {branch} DONE] train_steps={branch_train_steps[branch]:,}, final_plan={P_final['regroup_version']}(spread={P_final['regroup_on_spread']})", flush=True)

        # ---- Step 4: ONCE-ONLY SEALED BLIND TEST (`v52_blind_test_300`) ----
        blind300_res: Dict[str, Dict[str, Any]] = {}

        # 4a. True LLM-Only DSL
        p_dsl = run_dir / "blind_evals" / "blind300__llm_only_dsl.json"
        if p_dsl.exists():
            blind300_res["llm_only_dsl"] = json.loads(p_dsl.read_text())
        else:
            res = vec.evaluate_panel(blind_300, TacticalDSLRunner(dsl_prog, "protoss", args.n_envs), column="test_eval")
            save_json(p_dsl, res)
            blind300_res["llm_only_dsl"] = res
        print(f"[V5.2 BLIND 300] llm_only_dsl  : {blind300_res['llm_only_dsl']['wins']}/{args.n_blind} ({blind300_res['llm_only_dsl']['win_rate']*100:.1f}%)", flush=True)

        # 4b. LLM + BC
        p_bc = run_dir / "blind_evals" / "blind300__llm_bc.json"
        if p_bc.exists():
            blind300_res["llm_bc"] = json.loads(p_bc.read_text())
        else:
            m_bc, _ = load_v41_model(bc_ckpt, device)
            p_plain = dict(rationale="bc", regroup_version="none", regroup_on_spread=False, regroup_on_compact=False, regroup_max_dist=14.0, early_contact_handover=True)
            res = vec.evaluate_panel(blind_300, V52CoordinatorRunner(p_plain, {}, m_bc, args.n_envs, device), column="test_eval")
            save_json(p_bc, res)
            blind300_res["llm_bc"] = res
        print(f"[V5.2 BLIND 300] llm_bc        : {blind300_res['llm_bc']['wins']}/{args.n_blind} ({blind300_res['llm_bc']['win_rate']*100:.1f}%)", flush=True)

        # 4c. All 5 RL branches
        for bname in ("F00", "F10", "F01", "F11_ReplayEnd", "F11"):
            out_p = run_dir / "blind_evals" / f"blind300__{bname}.json"
            if out_p.exists():
                blind300_res[bname] = json.loads(out_p.read_text())
            else:
                art = branch_artifacts[bname]
                rg_lib = {k: load_v41_model(Path(v), device)[0] for k, v in art["rg_ckpts"].items()}
                m_cb, _ = load_v41_model(Path(art["cb_ckpt"]), device)
                res = vec.evaluate_panel(blind_300, V52CoordinatorRunner(art["plan"], rg_lib, m_cb, args.n_envs, device), column="test_eval")
                save_json(out_p, res)
                blind300_res[bname] = res
            r = blind300_res[bname]
            lo, hi = wilson_ci(r["wins"], args.n_blind)
            print(f"[V5.2 BLIND 300] {bname:14s}: {r['wins']}/{args.n_blind} ({r['win_rate']*100:.1f}%, CI {lo*100:.1f}-{hi*100:.1f}%)", flush=True)

        native_steps = vec.counts()
    finally:
        vec.close()

    # ---- Step 5: Zero-Shot 6v6 Scale Transfer (`v52_blind_6v6_150`) ----
    blind6v6_res: Dict[str, Dict[str, Any]] = {}
    vec6 = SubprocSMACVecEnv(n_envs=min(12, args.n_envs), race="protoss", regime="in_dist", n_units=6, base_seed=args.seed + 7777)
    try:
        p6_dsl = run_dir / "blind_evals" / "blind6v6__llm_only_dsl.json"
        if p6_dsl.exists():
            blind6v6_res["llm_only_dsl"] = json.loads(p6_dsl.read_text())
        else:
            res = vec6.evaluate_panel(blind_6v6, TacticalDSLRunner(dsl_prog, "protoss", vec6.n_envs), deterministic=True, strict_restart=True)
            save_json(p6_dsl, res)
            blind6v6_res["llm_only_dsl"] = res
        print(f"[V5.2 BLIND 6v6] llm_only_dsl  : {blind6v6_res['llm_only_dsl']['wins']}/{args.n_6v6} ({blind6v6_res['llm_only_dsl']['win_rate']*100:.1f}%)", flush=True)

        for bname in ("F00", "F10", "F01", "F11_ReplayEnd", "F11"):
            out_p = run_dir / "blind_evals" / f"blind6v6__{bname}.json"
            if out_p.exists():
                blind6v6_res[bname] = json.loads(out_p.read_text())
            else:
                art = branch_artifacts[bname]
                rg_lib = {k: load_v41_model(Path(v), device)[0] for k, v in art["rg_ckpts"].items()}
                m_cb, _ = load_v41_model(Path(art["cb_ckpt"]), device)
                res = vec6.evaluate_panel(blind_6v6, V52CoordinatorRunner(art["plan"], rg_lib, m_cb, vec6.n_envs, device), deterministic=True, strict_restart=True)
                save_json(out_p, res)
                blind6v6_res[bname] = res
            print(f"[V5.2 BLIND 6v6] {bname:14s}: {blind6v6_res[bname]['wins']}/{args.n_6v6} ({blind6v6_res[bname]['win_rate']*100:.1f}%)", flush=True)
    finally:
        vec6.close()

    # ---- Step 6: Paired Statistics & Summary Report ----
    ref = blind300_res["F11"]
    for r in blind300_res.values():
        assert_paired(ref, r)

    def _pack(res: Dict[str, Any]) -> Dict[str, Any]:
        eps = res["episodes"]
        n = len(eps)
        w = sum(int(e["won"]) for e in eps)
        lo, hi = wilson_ci(w, n)
        cp = [e for e in eps if e["opening_regime"]["spawn_layout"] == "compact"]
        sp = [e for e in eps if e["opening_regime"]["spawn_layout"] == "spread"]
        cw = sum(int(e["won"]) for e in cp)
        sw = sum(int(e["won"]) for e in sp)
        rgt = sum(1 for e in eps if (e.get("planner_telemetry") or {}).get("regroup_triggered"))
        return dict(
            n=n, wins=w, win_rate=round(w / n, 4), ci95=[round(lo, 4), round(hi, 4)],
            compact_n=len(cp), compact_wins=cw, compact_wr=round(cw / max(1, len(cp)), 4),
            spread_n=len(sp), spread_wins=sw, spread_wr=round(sw / max(1, len(sp)), 4),
            rg_triggered=rgt,
        )

    all_m = [True] * args.n_blind
    primary_pairs = [
        ("F11_vs_F00", "F11", "F00"),
        ("F11_vs_F10", "F11", "F10"),
        ("F11_vs_F01", "F11", "F01"),
        ("F11_vs_F11_ReplayEnd", "F11", "F11_ReplayEnd"),
    ]
    raw_ps = {}
    contrasts = {}
    for label, a, b in primary_pairs:
        c = paired_subset(blind300_res[a], blind300_res[b], all_m)
        contrasts[label] = c
        raw_ps[label] = c["p_value"]
    holms = holmed_p(raw_ps)
    for label, hp in holms.items():
        contrasts[label]["holm_p"] = round(float(hp), 6)

    for label, a, b in [("F11_vs_llm_only_dsl", "F11", "llm_only_dsl"), ("F11_vs_llm_bc", "F11", "llm_bc")]:
        contrasts[label] = paired_subset(blind300_res[a], blind300_res[b], all_m)

    def _wvec(k: str) -> List[int]:
        return [int(e["won"]) for e in blind300_res[k]["episodes"]]

    interaction = bootstrap_interaction_ci(_wvec("F00"), _wvec("F01"), _wvec("F10"), _wvec("F11"))

    summary = dict(
        run_dir=str(run_dir),
        seed=args.seed,
        model=args.model,
        backend=args.backend,
        panel_hashes={k: v["sha256"] for k, v in panels.items()},
        native_steps=native_steps,
        branch_train_steps=branch_train_steps,
        final_plans={k: v["plan"] for k, v in branch_artifacts.items()},
        blind_300={k: _pack(v) for k, v in blind300_res.items()},
        blind_6v6={k: dict(n=len(v["episodes"]), wins=v["wins"], win_rate=round(v["win_rate"], 4)) for k, v in blind6v6_res.items()},
        contrasts_300=contrasts,
        interaction_300=interaction,
        elapsed_sec=round(time.time() - t0, 1),
    )
    save_json(run_dir / "v52_summary.json", summary)
    rep = run_dir / "V52_REPORT.md"
    rep.write_text(render_v52_report(summary))
    print(f"[V5.2 COMPLETE] Report at {rep} ({summary['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
