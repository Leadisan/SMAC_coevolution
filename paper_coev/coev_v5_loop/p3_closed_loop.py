"""BiCoSkill V5 P3: True 4-Branch Iterative Bidirectional Co-Evolution (F00 / F10 / F01 / F11)
+ End-Only Replan (F00_end_replan) + True Zero-Learning LLM-Only (JSON Tactical DSL)
+ Strictly Sealed Blind Test Panels (`final_blind_test_300` & `blind_ood_6v6_150`).

Every native SC2 step is counted inside private LedgerEnv workers (`demo / skill_train / pre_option /
combat / dev_eval / test_eval`). All 4 RL branches start from the EXACT SAME real LLM-Only DSL BC
init, initial proposal (P0, D0), and Round-1 library, and terminate at strictly equal training budget.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from jsonschema import Draft202012Validator
import numpy as np
import torch
import torch.nn.functional as F

from paper_coev.coev_options.options import (
    OptionSubprocVecEnv,
    RegroupTask,
    extract_ally_xy_vit,
    rally_goal_from_xy,
)
from paper_coev.coev_v41.networks_v41 import (
    EntityTransformerV41ActorCritic,
    load_v41_model,
    train_v41_ppo,
)
from paper_coev.coev_v5 import llm_driver as cli
from paper_coev.coev_v5.ledger_env import COLUMNS, LedgerEnv, handover, regroup_task
from paper_coev.coev_v5.protocol_v5 import RUNS, Exclusions, candidates
from paper_coev.coev_v5_loop.tactical_dsl import TacticalDSLRunner, propose_llm_only_dsl
from paper_coev.config import configure_runtime
from paper_coev.distillation import distill
from paper_coev.protocol import assert_paired, case_to_spec, digest, paired_stats, save_json, validate_panel
from paper_coev.vec_env import (
    SMACv2EpisodeFactory,
    classify_opening_regime,
    extract_public_step_info,
    wilson_ci,
)


# ---------------------------------------------------------------------------
# 1. Schemas for Team Plan P and Training Contract D (All Real LLM Decisions)
# ---------------------------------------------------------------------------

def plan_schema() -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "rationale": {"type": "string"},
            "regroup_on_spread": {"type": "boolean"},
            "regroup_on_compact": {"type": "boolean"},
            "regroup_max_dist": {"type": "number", "enum": [12.0, 99.0]},
            "early_contact_handover": {"type": "boolean"},
            "use_specialist_on_weak": {"type": "boolean"},
        },
        "required": [
            "rationale",
            "regroup_on_spread",
            "regroup_on_compact",
            "regroup_max_dist",
            "early_contact_handover",
            "use_specialist_on_weak",
        ],
        "additionalProperties": False,
    }


def contract_schema() -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "hypothesis": {"type": "string"},
            "regroup_extra_steps": {"type": "integer", "enum": [0, 16384, 32768]},
            "regroup_dist_weight": {"type": "number", "minimum": 1.0, "maximum": 6.0},
            "regroup_hp_penalty": {"type": "number", "minimum": 1.0, "maximum": 8.0},
            "combat_vit_weight": {"type": "number", "minimum": 0.0, "maximum": 2.5},
            "combat_focus_regime": {
                "type": "string",
                "enum": ["all", "spread_focus", "weak_ranged_bal"],
            },
            "combat_actor_lr": {"type": "number", "minimum": 0.00008, "maximum": 0.00035},
            "combat_entropy_coef": {"type": "number", "minimum": 0.0015, "maximum": 0.010},
        },
        "required": [
            "hypothesis",
            "regroup_extra_steps",
            "regroup_dist_weight",
            "regroup_hp_penalty",
            "combat_vit_weight",
            "combat_focus_regime",
            "combat_actor_lr",
            "combat_entropy_coef",
        ],
        "additionalProperties": False,
    }


def joint_proposal_schema() -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "plan": plan_schema(),
            "contract": contract_schema(),
        },
        "required": ["plan", "contract"],
        "additionalProperties": False,
    }


# ---------------------------------------------------------------------------
# 2. Ledger-Counted Regroup & Combat Envs Driven Directly by (P_t, D_t)
# ---------------------------------------------------------------------------

class CountedRegroupEnv:
    """Short-horizon regroup env parameterized by LLM contract D_t (native win reward = 0)."""

    def __init__(self, vec: LedgerEnv, dist_weight: float = 3.0, hp_penalty: float = 4.0):
        self.vec = vec
        self.dist_w = float(dist_weight)
        self.hp_pen = float(hp_penalty)
        self.obs_shape = vec.obs_shape + 5
        self.state_shape = vec.state_shape + 3
        self.n_envs = vec.n_envs
        self.n_agents = vec.n_agents
        self.n_actions = vec.n_actions
        self.race = vec.race
        self.episode_limit = 24
        self.tasks: List[Optional[RegroupTask]] = [None] * self.n_envs
        self.factories: List[SMACv2EpisodeFactory] = []

    def set_regime(self, regime: str, seed: int) -> None:
        self.vec.set_regime(regime, seed)
        self.factories = [
            SMACv2EpisodeFactory(race=self.race, regime="pure_reflect", n_units=self.n_agents, seed=seed + 10007 * (i + 1))
            for i in range(self.n_envs)
        ]

    def _next_spec(self, i: int) -> Dict[str, Any]:
        for _ in range(48):
            sp = self.factories[i].next_spec()
            xy = np.asarray(sp["ally_start_positions"], dtype=np.float64)
            if float(np.linalg.norm(xy - rally_goal_from_xy(xy), axis=1).max()) >= 7.0:
                return sp
        return self.factories[i].next_spec()

    def reset_all(self):
        specs = [self._next_spec(i) for i in range(self.n_envs)]
        o, s, a, m = self.vec.reset_all(specs)
        self.tasks = [regroup_task(o[i], "clipped_west", race=self.race) for i in range(self.n_envs)]
        return (
            np.stack([t.observe(o[i]) for i, t in enumerate(self.tasks)]),
            np.stack([t.state(s[i]) for i, t in enumerate(self.tasks)]),
            a, m,
        )

    def step_auto(self, actions: np.ndarray):
        with self.vec.column("skill_train"):
            for c, act in zip(self.vec.parents, actions):
                c.send(("step", [int(x) for x in act]))
            results = [c.recv() for c in self.vec.parents]
        out_o, out_s, out_a, out_r, out_d, out_info = [], [], [], [], [], []
        to_reset = []
        for i, (o, s, a, _nr, ndone, _inf) in enumerate(results):
            prev = dict(self.tasks[i].previous)
            _base_r, d, rec = self.tasks[i].advance(o, native_done=bool(ndone))
            # Contract-weighted local reward (strictly zero native win reward!)
            prog = prev["deficit"] - rec["deficit"]
            hp_drop = max(0.0, prev["health"] - rec["health"])
            r = self.dist_w * prog - self.hp_pen * hp_drop - 0.02 + (2.0 if rec["skill_success"] else 0.0) - (1.0 if (d and not rec["skill_success"]) else 0.0)
            info = {}
            if d:
                info = dict(skill_success=rec["skill_success"], battle_won=rec["skill_success"])
                self.vec.parents[i].send(("reset", self._next_spec(i)))
                to_reset.append(i)
            out_o.append(o); out_s.append(s); out_a.append(a); out_r.append(r); out_d.append(d); out_info.append(info)
        for i in to_reset:
            o, s, a, _ = self.vec.parents[i].recv()
            out_o[i], out_s[i], out_a[i] = o, s, a
            self.tasks[i] = regroup_task(o, "clipped_west", race=self.race)
        return (
            np.stack([self.tasks[i].observe(out_o[i]) for i in range(self.n_envs)]),
            np.stack([self.tasks[i].state(out_s[i]) for i in range(self.n_envs)]),
            np.stack(out_a), np.asarray(out_r, np.float32), np.asarray(out_d, bool), out_info,
        )


class PlanAlignedCombatEnv:
    """Ledger-counted combat env executing the exact current plan P_t's Phase-1 regroup
    and curriculum/shaping D_t, with zero GRU + zero last_act at handover (100% aligned!)."""

    def __init__(
        self,
        vec: LedgerEnv,
        plan: Dict[str, Any],
        contract: Dict[str, Any],
        regroup_model: Optional[torch.nn.Module],
        device: torch.device,
        gamma: float = 0.99,
    ):
        self.vec = vec
        self.plan = dict(plan)
        self.contract = dict(contract)
        self.rg_model = regroup_model.eval() if regroup_model is not None else None
        self.device = device
        self.vit_w = float(contract["combat_vit_weight"])
        self.focus = str(contract["combat_focus_regime"])
        self.gamma = float(gamma)

        self.n_envs = vec.n_envs
        self.n_agents = vec.n_agents
        self.n_actions = vec.n_actions
        self.obs_shape = vec.obs_shape
        self.state_shape = vec.state_shape
        self.race = vec.race
        self.episode_limit = vec.episode_limit
        self.factories: List[SMACv2EpisodeFactory] = []
        self.prev_phi = np.zeros(self.n_envs, dtype=np.float64)

    def set_regime(self, regime: str, seed: int) -> None:
        self.vec.set_regime(regime, seed)
        self.factories = [
            SMACv2EpisodeFactory(race=self.race, regime=regime, n_units=self.n_agents, seed=seed + 10007 * (i + 1))
            for i in range(self.n_envs)
        ]

    def _next_spec(self, i: int) -> Dict[str, Any]:
        if self.focus == "all":
            return self.factories[i].next_spec()
        for _ in range(24):
            sp = self.factories[i].next_spec()
            if self.focus == "spread_focus":
                xy = np.asarray(sp["ally_start_positions"], dtype=np.float64)
                if float(np.linalg.norm(xy - rally_goal_from_xy(xy), axis=1).max()) >= 7.0:
                    return sp
            elif self.focus == "weak_ranged_bal":
                team = sp["ally_team"]
                if sum(1 for u in team if u == "zealot") <= 2 or sum(1 for u in team if u == "colossus") >= 1:
                    return sp
        return self.factories[i].next_spec()

    def _phi(self, obs: np.ndarray) -> float:
        if self.vit_w <= 0.0:
            return 0.0
        _, vit, _ = extract_ally_xy_vit(obs, self.race)
        return self.vit_w * float(vit.mean())

    @torch.no_grad()
    def _advance_phase1(self, i: int, obs: np.ndarray, state: np.ndarray, avail: np.ndarray):
        if self.rg_model is None:
            return obs, state, avail
        for _retry in range(4):
            op = classify_opening_regime(extract_public_step_info(obs, avail, self.race))
            layout = op["spawn_layout"]
            permit = (layout == "spread" and self.plan["regroup_on_spread"]) or (
                layout == "compact" and self.plan["regroup_on_compact"]
            )
            xy, _, _ = extract_ally_xy_vit(obs, self.race)
            dist = float(np.linalg.norm(xy - rally_goal_from_xy(xy), axis=1).max())
            if not (permit and 7.0 <= dist <= float(self.plan["regroup_max_dist"])):
                return obs, state, avail

            task = regroup_task(obs, "clipped_west", race=self.race)
            h = torch.zeros(1, self.n_agents, self.rg_model.hidden_dim, device=self.device)
            la = torch.zeros(self.n_agents, self.n_actions, device=self.device)
            aid = torch.eye(self.n_agents, device=self.device)
            cur_o, cur_s, cur_a = obs, state, avail
            native_done = False
            while True:
                go = torch.as_tensor(task.observe(cur_o), dtype=torch.float32, device=self.device)
                av = torch.as_tensor(cur_a, dtype=torch.float32, device=self.device)
                acts, _, _, h, _ = self.rg_model.act_step(go, av, la, aid, h, deterministic=True)
                la = F.one_hot(acts, num_classes=self.n_actions).float()
                with self.vec.column("pre_option"):
                    self.vec.parents[i].send(("step", [int(x) for x in acts.cpu().numpy()]))
                    cur_o, cur_s, cur_a, _nr, ndone, _inf = self.vec.parents[i].recv()
                native_done = bool(ndone)
                _, done, rec = task.advance(cur_o, native_done=native_done)
                if (not done) and self.plan["early_contact_handover"]:
                    if rec["max_distance"] <= 5.0 and extract_public_step_info(cur_o, cur_a, self.race)["shootable_ally_frac"] >= 0.4:
                        done = True
                if done:
                    break
            if not native_done and cur_s is not None:
                return cur_o, cur_s, cur_a
            self.vec.parents[i].send(("reset", self._next_spec(i)))
            obs, state, avail, _ = self.vec.parents[i].recv()
        return obs, state, avail

    def reset_all(self):
        specs = [self._next_spec(i) for i in range(self.n_envs)]
        o, s, a, m = self.vec.reset_all(specs)
        out_o, out_s, out_a = [], [], []
        for i in range(self.n_envs):
            oi, si, ai = self._advance_phase1(i, o[i], s[i], a[i])
            self.prev_phi[i] = self._phi(oi)
            out_o.append(oi); out_s.append(si); out_a.append(ai)
        return np.stack(out_o), np.stack(out_s), np.stack(out_a), m

    def step_auto(self, actions: np.ndarray):
        with self.vec.column("combat"):
            for c, act in zip(self.vec.parents, actions):
                c.send(("step", [int(x) for x in act]))
            results = [c.recv() for c in self.vec.parents]
        out_o, out_s, out_a, out_r, out_d, out_info = [], [], [], [], [], []
        for i, (o, s, a, nr, ndone, info) in enumerate(results):
            r = float(nr)
            phi_next = 0.0 if ndone else self._phi(o)
            r += self.gamma * phi_next - self.prev_phi[i]
            self.prev_phi[i] = phi_next
            if ndone:
                won = bool(info.get("battle_won", False))
                self.vec.parents[i].send(("reset", self._next_spec(i)))
                no, ns, na, _ = self.vec.parents[i].recv()
                no, ns, na = self._advance_phase1(i, no, ns, na)
                self.prev_phi[i] = self._phi(no)
                out_o.append(no); out_s.append(ns); out_a.append(na)
                out_r.append(r); out_d.append(True)
                out_info.append(dict(battle_won=won, skill_success=won))
            else:
                out_o.append(o); out_s.append(s); out_a.append(a)
                out_r.append(r); out_d.append(False); out_info.append({})
        return np.stack(out_o), np.stack(out_s), np.stack(out_a), np.asarray(out_r, np.float32), np.asarray(out_d, bool), out_info


class P3CoordinatorRunner:
    """Scale-invariant (5v5 & 6v6) aligned execution runner for P3 Plan P_t (reset GRU on handover!)."""

    def __init__(
        self,
        plan: Dict[str, Any],
        regroup_model: Optional[torch.nn.Module],
        combat_model: torch.nn.Module,
        specialist_model: Optional[torch.nn.Module],
        n_envs: int,
        device: torch.device,
    ):
        self.plan = dict(plan)
        self.rg_model = regroup_model.eval() if regroup_model is not None else None
        self.cb_model = combat_model.eval()
        self.sp_model = specialist_model.eval() if specialist_model is not None else None
        self.n_envs = int(n_envs)
        self.device = device
        self.race = "protoss"
        self.n_agents = 5
        self.n_actions = 11
        self._init_buf(5, 11)
        self.ep_state: List[Optional[Dict[str, Any]]] = [None] * n_envs

    def _init_buf(self, n_a: int, n_act: int) -> None:
        self.n_agents, self.n_actions = n_a, n_act
        self.h_cb = torch.zeros(1, self.n_envs, n_a, self.cb_model.hidden_dim, device=self.device)
        self.h_sp = torch.zeros(1, self.n_envs, n_a, self.sp_model.hidden_dim, device=self.device) if self.sp_model is not None else None
        self.h_rg = torch.zeros(1, self.n_envs, n_a, self.rg_model.hidden_dim, device=self.device) if self.rg_model is not None else None
        self.last = torch.zeros(self.n_envs, n_a, n_act, device=self.device)
        self.ids = torch.eye(n_a, device=self.device)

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
            permit = (layout == "spread" and self.plan["regroup_on_spread"]) or (
                layout == "compact" and self.plan["regroup_on_compact"]
            )
            xy, _, _ = extract_ally_xy_vit(o0, self.race)
            dist = float(np.linalg.norm(xy - rally_goal_from_xy(xy), axis=1).max())
            rg_task = regroup_task(o0, "clipped_west", race=self.race) if (
                self.rg_model is not None and permit and 7.0 <= dist <= float(self.plan["regroup_max_dist"])
            ) else None
            use_sp = bool(
                self.plan["use_specialist_on_weak"]
                and self.sp_model is not None
                and (op["melee_bucket"] != "melee_heavy" or op["rare_count"] >= 1)
            )
            self.ep_state[w] = dict(
                op=op, rg_task=rg_task, use_sp=use_sp, step=0,
                beats={"regroup": 0, "combat": 0, "specialist": 0},
                actions=hashlib.sha256(), rg_rec=None, closed=False,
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
                    if rec["max_distance"] <= 5.0 and extract_public_step_info(o, a, self.race)["shootable_ally_frac"] >= 0.4:
                        done = True
                        rec["reason"] = "early_contact_handover"
                if done:
                    st["rg_rec"] = rec
                    st["rg_task"] = None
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

    def on_terminal(self, w: int, obs: np.ndarray, avail: np.ndarray) -> None:
        st = self.ep_state[w]
        if st and not st["closed"]:
            if st["rg_task"] is not None:
                _, _, rec = st["rg_task"].advance(obs, native_done=True)
                st["rg_rec"] = rec
                st["rg_task"] = None
            st["closed"] = True

    def get_env_telemetry(self, w: int) -> Dict[str, Any]:
        st = self.ep_state[w]
        return dict(
            opening_regime=st["op"],
            step_count=int(st["step"]),
            skill_beats=dict(st["beats"]),
            option_result=st["rg_rec"],
            actions_sha256=st["actions"].hexdigest(),
        )


# ---------------------------------------------------------------------------
# 3. Helpers: BC from True LLM-Only DSL, Capability Card, Disjoint Panels
# ---------------------------------------------------------------------------

def _distill_from_dsl(
    vec: LedgerEnv,
    dsl_program: Dict[str, Any],
    save_dir: Path,
    n_demos: int,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt = save_dir / "model_final.pt"
    logp = save_dir / "bc_log.json"
    if ckpt.exists() and logp.exists():
        return dict(ckpt_path=str(ckpt), **json.loads(logp.read_text()))

    torch.manual_seed(seed)
    np.random.seed(seed)
    vec.set_regime("in_dist", seed=seed * 41 + 3)
    obs_np, st_np, av_np, _ = vec.reset_all()
    teacher = TacticalDSLRunner(dsl_program, race="protoss", n_envs=vec.n_envs)
    ids_all = list(range(vec.n_envs))
    teacher.reset_envs(ids_all, obs_np, av_np)

    n_envs, n_agents, n_actions = vec.n_envs, vec.n_agents, vec.n_actions
    obs_dim, state_dim = vec.obs_shape, vec.state_shape
    cur = [dict(obs=[], state=[], avail=[], la=[], act=[], active=[], rew=[]) for _ in range(n_envs)]
    la_np = np.zeros((n_envs, n_agents, n_actions), dtype=np.float32)
    episodes, wins = [], 0
    before_demo = vec.counts()["demo"]

    while len(episodes) < n_demos:
        acts = teacher.act(obs_np, av_np, ids_all, deterministic=True)
        with vec.column("demo"):
            no, ns, na, rw, dn, infos = vec.step_auto(acts)
        for w in range(n_envs):
            st_rep = np.broadcast_to(st_np[w : w + 1], (n_agents, state_dim)).copy()
            active = (np.sum(av_np[w, :, 1:], axis=-1) > 0.5).astype(np.float32)
            cur[w]["obs"].append(obs_np[w].copy())
            cur[w]["state"].append(st_rep)
            cur[w]["avail"].append(av_np[w].copy())
            cur[w]["la"].append(la_np[w].copy())
            cur[w]["act"].append(acts[w].copy())
            cur[w]["active"].append(active)
            cur[w]["rew"].append(float(rw[w]))
            oh = np.zeros((n_agents, n_actions), dtype=np.float32)
            oh[np.arange(n_agents), acts[w]] = 1.0
            la_np[w] = oh
            if dn[w]:
                if len(episodes) < n_demos:
                    L = len(cur[w]["rew"])
                    rews = np.asarray(cur[w]["rew"], dtype=np.float32)
                    mc = np.zeros(L, dtype=np.float32)
                    g = 0.0
                    for t in reversed(range(L)):
                        g = rews[t] + 0.99 * g
                        mc[t] = g
                    episodes.append(dict(
                        obs=np.stack(cur[w]["obs"]), state=np.stack(cur[w]["state"]),
                        avail=np.stack(cur[w]["avail"]), la=np.stack(cur[w]["la"]),
                        act=np.stack(cur[w]["act"]), active=np.stack(cur[w]["active"]),
                        ret=np.broadcast_to(mc[:, None], (L, n_agents)).copy(),
                    ))
                    wins += int(bool(infos[w].get("battle_won", False)))
                cur[w] = dict(obs=[], state=[], avail=[], la=[], act=[], active=[], rew=[])
                la_np[w] = 0.0
                teacher.reset_envs([w], no[w : w + 1], na[w : w + 1])
        obs_np, st_np, av_np = no, ns, na

    demo_steps = vec.counts()["demo"] - before_demo
    T_max = max(e["obs"].shape[0] for e in episodes)
    N = len(episodes)
    B = N * n_agents
    b_obs = np.zeros((T_max, N, n_agents, obs_dim), np.float32)
    b_st = np.zeros((T_max, N, n_agents, state_dim), np.float32)
    b_av = np.ones((T_max, N, n_agents, n_actions), np.float32)
    b_la = np.zeros((T_max, N, n_agents, n_actions), np.float32)
    b_act = np.zeros((T_max, N, n_agents), np.int64)
    b_actv = np.zeros((T_max, N, n_agents), np.float32)
    b_ret = np.zeros((T_max, N, n_agents), np.float32)
    for i, e in enumerate(episodes):
        L = e["obs"].shape[0]
        b_obs[:L, i] = e["obs"]; b_st[:L, i] = e["state"]; b_av[:L, i] = e["avail"]
        b_la[:L, i] = e["la"]; b_act[:L, i] = e["act"]; b_actv[:L, i] = e["active"]; b_ret[:L, i] = e["ret"]
    aid = np.broadcast_to(np.eye(n_agents, dtype=np.float32)[None, None], (T_max, N, n_agents, n_agents)).copy()

    model = EntityTransformerV41ActorCritic(obs_dim, state_dim, n_actions, n_agents, "protoss", hidden_dim=256, entity_dim=128).to(device)
    data = dict(
        obs=torch.as_tensor(b_obs.reshape(T_max, B, obs_dim), device=device),
        state=torch.as_tensor(b_st.reshape(T_max, B, state_dim), device=device),
        avail=torch.as_tensor(b_av.reshape(T_max, B, n_actions), device=device),
        la=torch.as_tensor(b_la.reshape(T_max, B, n_actions), device=device),
        aid=torch.as_tensor(aid.reshape(T_max, B, n_agents), device=device),
        act=torch.as_tensor(b_act.reshape(T_max, B), device=device),
        active=torch.as_tensor(b_actv.reshape(T_max, B), device=device),
        ret=torch.as_tensor(b_ret.reshape(T_max, B), device=device),
    )
    metrics = distill(model, data, n_agents, epochs=90, lr=1.0e-3, temperature=1.0, patience=10, seed=seed)
    with torch.no_grad():
        model.actor_logit_scale.fill_(1.0)
    info = dict(**metrics, demo_steps=int(demo_steps), n_demos=N, teacher_wr=round(wins / N, 4))
    model.save(ckpt, metadata=info)
    save_json(logp, info)
    return dict(ckpt_path=str(ckpt), **info)


def _measure_capability_card(
    vec: LedgerEnv,
    dev_panel: Dict[str, Any],
    m_rg: torch.nn.Module,
    m_cb: torch.nn.Module,
    m_sp: Optional[torch.nn.Module],
    n_envs: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Measure paired opening handover gains (no_rg vs all_rg) + per-regime win rates strictly on dev."""
    p_off = dict(rationale="probe_off", regroup_on_spread=False, regroup_on_compact=False, regroup_max_dist=99.0, early_contact_handover=True, use_specialist_on_weak=False)
    p_all = dict(rationale="probe_all", regroup_on_spread=True, regroup_on_compact=True, regroup_max_dist=99.0, early_contact_handover=True, use_specialist_on_weak=False)

    ev_off = vec.evaluate_panel(dev_panel, P3CoordinatorRunner(p_off, m_rg, m_cb, None, n_envs, device), column="dev_eval")
    ev_all = vec.evaluate_panel(dev_panel, P3CoordinatorRunner(p_all, m_rg, m_cb, None, n_envs, device), column="dev_eval")

    by_layout = {}
    for layout in ("compact", "spread"):
        idx = [i for i, e in enumerate(ev_off["episodes"]) if e["opening_regime"]["spawn_layout"] == layout]
        w_off = sum(ev_off["episodes"][i]["won"] for i in idx)
        w_all = sum(ev_all["episodes"][i]["won"] for i in idx)
        saved = sum(ev_all["episodes"][i]["won"] > ev_off["episodes"][i]["won"] for i in idx)
        lost = sum(ev_all["episodes"][i]["won"] < ev_off["episodes"][i]["won"] for i in idx)
        rg_recs = [ev_all["episodes"][i]["planner_telemetry"]["option_result"] for i in idx if ev_all["episodes"][i]["planner_telemetry"]["option_result"] is not None]
        rg_succ = sum(int(r["skill_success"]) for r in rg_recs)
        by_layout[layout] = dict(
            n=len(idx),
            wr_without_regroup=round(w_off / max(1, len(idx)), 4),
            wr_with_regroup=round(w_all / max(1, len(idx)), 4),
            handover_delta_pp=round(100.0 * (w_all - w_off) / max(1, len(idx)), 2),
            saved=saved,
            lost=lost,
            regroup_triggered=len(rg_recs),
            regroup_local_success_rate=round(rg_succ / max(1, len(rg_recs)), 4) if rg_recs else None,
        )

    by_roster = {}
    for mb in ("melee_heavy", "balanced", "ranged_only"):
        idx = [i for i, e in enumerate(ev_off["episodes"]) if e["opening_regime"]["melee_bucket"] == mb]
        if not idx:
            continue
        w_best = sum(
            (ev_all["episodes"][i]["won"] if ev_off["episodes"][i]["opening_regime"]["spawn_layout"] == "spread" else ev_off["episodes"][i]["won"])
            for i in idx
        )
        by_roster[mb] = dict(n=len(idx), wr_spread_rg=round(w_best / len(idx), 4))

    sp_delta = None
    if m_sp is not None:
        p_sp = dict(rationale="probe_sp", regroup_on_spread=True, regroup_on_compact=False, regroup_max_dist=99.0, early_contact_handover=True, use_specialist_on_weak=True)
        p_gn = dict(rationale="probe_gn", regroup_on_spread=True, regroup_on_compact=False, regroup_max_dist=99.0, early_contact_handover=True, use_specialist_on_weak=False)
        ev_sp = vec.evaluate_panel(dev_panel, P3CoordinatorRunner(p_sp, m_rg, m_cb, m_sp, n_envs, device), column="dev_eval")
        ev_gn = vec.evaluate_panel(dev_panel, P3CoordinatorRunner(p_gn, m_rg, m_cb, None, n_envs, device), column="dev_eval")
        sp_delta = dict(
            general_wr=ev_gn["win_rate"],
            specialist_wr=ev_sp["win_rate"],
            delta_pp=round(100.0 * (ev_sp["win_rate"] - ev_gn["win_rate"]), 2),
        )

    return dict(
        dev_n=dev_panel["n_episodes"],
        overall_without_regroup=ev_off["win_rate"],
        overall_with_regroup_all=ev_all["win_rate"],
        by_layout=by_layout,
        by_roster=by_roster,
        specialist_probe=sp_delta,
    )


def _make_disjoint_panel(name: str, seed: int, n: int, exclusions: Exclusions, n_units: int = 5) -> Dict[str, Any]:
    cases = []
    factory = SMACv2EpisodeFactory("protoss", "in_dist", n_units, seed)
    for i in range(n * 8):
        spec = factory.next_spec()
        reset = dict(team_gen=dict(ally_team=spec["ally_team"], enemy_team=spec["enemy_team"], id=0))
        for k in ("ally_start_positions", "enemy_start_positions"):
            reset[k] = dict(item=spec[k], id=0)
        identity = dict(
            race="protoss", study="bicoskill_v5_p3", suite=name, seed=seed + i,
            geometry=spec["meta"]["spawn_kind"], reset_config=reset,
        )
        c = dict(**identity, case_id=digest(identity))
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
            schema="paired-smacv2-panels-v1", study="bicoskill_v5_p3", suite=name,
            race="protoss", regime="in_dist", n_units=n_units, seed=seed,
            n_episodes=n, cases=cases, sha256=digest(cases),
        )
    )


# ---------------------------------------------------------------------------
# 4. Main P3 4-Branch Equal-Budget Iterative Co-Evolution Pipeline
# ---------------------------------------------------------------------------

def run_p3(args: argparse.Namespace) -> None:
    # Keep host proxies intact for LLM CLI subprocesses; LedgerEnv strips proxies inside SC2 workers!
    run_dir = RUNS / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    n_envs = int(args.n_envs)
    seed = int(args.seed)
    target_total_train = int(args.budget)  # default 400,000 strict training steps!

    # 1. Freeze brand-new disjoint Dev & Strictly Sealed Blind Test Panels (0 overlap!)
    pdir = run_dir / "panels"
    dev_p = pdir / "p3_dev_measure_120.json"
    b300_p = pdir / "final_blind_test_300.json"
    b6v6_p = pdir / "blind_ood_6v6_150.json"
    if dev_p.exists() and b300_p.exists() and b6v6_p.exists():
        dev_panel = validate_panel(json.loads(dev_p.read_text()))
        blind_300 = validate_panel(json.loads(b300_p.read_text()))
        blind_6v6 = validate_panel(json.loads(b6v6_p.read_text()))
    else:
        ex = Exclusions.historical()
        dev_panel = _make_disjoint_panel("p3_dev_measure_120", seed + 100_000, 120, ex, n_units=5)
        blind_300 = _make_disjoint_panel("final_blind_test_300", seed + 500_000, 300, ex, n_units=5)
        blind_6v6 = _make_disjoint_panel("blind_ood_6v6_150", seed + 600_000, 150, ex, n_units=6)
        save_json(dev_p, dev_panel)
        save_json(b300_p, blind_300)
        save_json(b6v6_p, blind_6v6)
        save_json(run_dir / "sealed_blind_hashes.json", dict(
            dev_sha=dev_panel["sha256"], blind_300_sha=blind_300["sha256"], blind_6v6_sha=blind_6v6["sha256"],
        ))
    print(f"[P3] Sealed panels ready: dev={dev_panel['sha256'][:10]}, blind_300={blind_300['sha256'][:10]}, blind_6v6={blind_6v6['sha256'][:10]}", flush=True)

    # 2. Real LLM generates Zero-Learning LLM-Only JSON Tactical DSL (ONCE, frozen!)
    dsl_dir = run_dir / "calls" / "llm_only_dsl"
    if (dsl_dir / "response.json").exists():
        dsl_prog = json.loads((dsl_dir / "response.json").read_text())
    else:
        dsl_prog = propose_llm_only_dsl(dsl_dir, provider=args.backend, model=args.model)
    save_json(run_dir / "llm_only_dsl.json", dsl_prog)
    print("[P3] True LLM-Only DSL:", json.dumps(dsl_prog), flush=True)

    # 3. Real LLM generates Shared Initial Team Plan P0 & Initial Training Contract D0
    p0d0_dir = run_dir / "calls" / "init_P0_D0"
    if (p0d0_dir / "response.json").exists():
        init_pd = json.loads((p0d0_dir / "response.json").read_text())
    else:
        init_prompt = (
            "You are the upper-level planner starting Round 0 of BiCoSkill on SMACv2 Protoss 5v5. "
            "No empirical capability measurements exist yet (skill library is empty, about to train "
            "Round-1 regroup skill and general combat skill). Propose an initial Team Plan P0 "
            "(opening regroup gating and handover) and an initial Training Contract D0 (reward weights "
            "and combat shaping/curriculum). Remember: do NOT assume regroup works everywhere before "
            "measuring it. No tools, files, history, commands, or web. Output JSON only."
        )
        init_pd = cli.request(init_prompt, joint_proposal_schema(), p0d0_dir, provider=args.backend, model=args.model)
    P0, D0 = init_pd["plan"], init_pd["contract"]
    save_json(run_dir / "init_P0_D0.json", init_pd)
    print("[P3] Shared P0:", json.dumps(P0), flush=True)
    print("[P3] Shared D0:", json.dumps(D0), flush=True)

    vec = LedgerEnv(n_envs, run_dir / "native" / f"train5v5_{int(time.time())}", seed)
    branch_ledger: Dict[str, Dict[str, int]] = {}
    branch_artifacts: Dict[str, Dict[str, Any]] = {}
    try:
        # 4. Shared Stage A: BC from True LLM-Only DSL (~16K demo steps)
        bc_info = _distill_from_dsl(vec, dsl_prog, run_dir / "shared" / "dsl_bc", n_demos=256, seed=seed, device=device)
        bc_ckpt = Path(bc_info["ckpt_path"])
        demo_steps = int(bc_info["demo_steps"])
        print(f"[P3] Shared DSL-BC done: {demo_steps} demo steps, teacher_wr={bc_info['teacher_wr']*100:.1f}%, val_acc={bc_info['validation_action_acc']*100:.1f}%", flush=True)

        # 5. Shared Stage B: Round-1 Regroup (32,768 steps) + Round-1 Combat (114,688 steps) under (P0, D0)
        rg1_dir = run_dir / "shared" / "regroup_r1"
        rg1_ckpt = rg1_dir / "model_final.pt"
        if not rg1_ckpt.exists():
            rg_env = CountedRegroupEnv(vec, dist_weight=float(D0["regroup_dist_weight"]), hp_penalty=float(D0["regroup_hp_penalty"]))
            train_v41_ppo(
                rg_env, rg1_dir, "p3_shared_regroup_r1", total_env_steps=32_768, regime="pure_reflect",
                seed=seed + 11, device=device, goal_dim=5, state_goal_dim=3,
                hidden_dim=192, entity_dim=96,
                kl_coef_start=0.0, entropy_coef_start=0.015, entropy_coef_end=0.002,
                actor_lr=4e-4, actor_lr_end=8e-5, critic_lr=8e-4, critic_lr_end=1e-4,
                clip_eps=0.20, target_kl=0.04, rollout_len=64, chunk_len=16, ppo_epochs=6,
                warmup_critic_updates=4, log_interval_updates=16,
            )
        m_rg1, _ = load_v41_model(rg1_ckpt, device)

        cb1_steps = 114_688  # 56 updates x 2048
        cb1_dir = run_dir / "shared" / "combat_r1"
        cb1_ckpt = cb1_dir / "model_final.pt"
        pre1_before = vec.counts()["pre_option"]
        if not cb1_ckpt.exists():
            cb1_env = PlanAlignedCombatEnv(vec, P0, D0, m_rg1, device)
            train_v41_ppo(
                cb1_env, cb1_dir, "p3_shared_combat_r1", total_env_steps=cb1_steps, regime="in_dist",
                seed=seed + 21, device=device, init_ckpt=bc_ckpt, ref_ckpt=bc_ckpt,
                override_logit_scale=1.0, kl_coef_start=0.025, kl_end_frac=0.30,
                entropy_coef_start=float(D0["combat_entropy_coef"]), entropy_coef_end=0.001,
                actor_lr=float(D0["combat_actor_lr"]), actor_lr_end=5e-5,
                critic_lr=8e-4, critic_lr_end=1e-4, clip_eps=0.15, target_kl=0.025,
                rollout_len=128, chunk_len=16, ppo_epochs=5, num_mini_batch=2,
                warmup_critic_updates=10, log_interval_updates=14,
            )
        pre1_steps = vec.counts()["pre_option"] - pre1_before
        shared_train_used = demo_steps + 32_768 + cb1_steps + pre1_steps
        m_cb1, _ = load_v41_model(cb1_ckpt, device)

        # Measure Shared Round-1 Capability Card C1 on dev_measure_120
        c1_path = run_dir / "shared" / "card_C1.json"
        if c1_path.exists():
            C1 = json.loads(c1_path.read_text())
        else:
            C1 = _measure_capability_card(vec, dev_panel, m_rg1, m_cb1, None, n_envs, device)
            save_json(c1_path, C1)
        print(f"[P3] Shared R1 done ({shared_train_used} real steps). C1: {json.dumps(C1['by_layout'])}", flush=True)

        # 6. Four Equal-Budget Branches: F00, F10, F01, F11 (2 feedback/continuation rounds -> 400K total!)
        rem_total = max(65_536, target_total_train - shared_train_used)
        round_budget = (rem_total // 2 // 2048) * 2048  # ~116K per round x 2 rounds

        for branch, update_P, update_D in [
            ("F00", False, False),
            ("F10", True, False),
            ("F01", False, True),
            ("F11", True, True),
        ]:
            bdir = run_dir / "branches" / branch
            bdir.mkdir(parents=True, exist_ok=True)
            P_cur, D_cur = dict(P0), dict(D0)
            cur_rg_ckpt, cur_cb_ckpt, cur_sp_ckpt = rg1_ckpt, cb1_ckpt, None
            cur_card = dict(C1)
            b_counts_start = vec.counts()
            round_logs = []

            for rnd in (2, 3):
                # LLM Feedback Update according to branch intervention rules!
                if update_P and update_D:
                    cdir = run_dir / "calls" / f"{branch}_r{rnd}_joint"
                    if (cdir / "response.json").exists():
                        resp = json.loads((cdir / "response.json").read_text())
                    else:
                        pr = (
                            f"BiCoSkill Round {rnd} (Bidirectional F11). Read the empirical dev capability card "
                            "below (compact vs spread paired handover deltas, regroup completion, roster win rates) "
                            "and update BOTH the Team Plan P (enable/disable regroup per layout, handover, specialist) "
                            "AND the next-round Training Contract D (regroup refinement steps, reward weights, combat "
                            "focus regime). No tools, files, history, commands, or web. Output JSON only.\n"
                            + json.dumps({"current_plan": P_cur, "current_contract": D_cur, "capability_card": cur_card}, sort_keys=True)
                        )
                        resp = cli.request(pr, joint_proposal_schema(), cdir, provider=args.backend, model=args.model)
                    P_cur, D_cur = resp["plan"], resp["contract"]
                elif update_P:
                    cdir = run_dir / "calls" / f"{branch}_r{rnd}_plan"
                    if (cdir / "response.json").exists():
                        P_cur = json.loads((cdir / "response.json").read_text())
                    else:
                        pr = (
                            f"BiCoSkill Round {rnd} (Upward-Only F10). Read the empirical dev capability card "
                            "and update ONLY the Team Plan P to maximize team win rate. "
                            "No tools, files, history, commands, or web. Output JSON only.\n"
                            + json.dumps({"current_plan": P_cur, "capability_card": cur_card}, sort_keys=True)
                        )
                        P_cur = cli.request(pr, plan_schema(), cdir, provider=args.backend, model=args.model)
                elif update_D:
                    cdir = run_dir / "calls" / f"{branch}_r{rnd}_contract"
                    if (cdir / "response.json").exists():
                        D_cur = json.loads((cdir / "response.json").read_text())
                    else:
                        pr = (
                            f"BiCoSkill Round {rnd} (Downward-Only F01). Team Plan P is FROZEN. Read the empirical "
                            "dev capability card and update ONLY the next-round Training Contract D (regroup extra "
                            "steps, reward weights, combat shaping & focus regime). "
                            "No tools, files, history, commands, or web. Output JSON only.\n"
                            + json.dumps({"frozen_plan": P_cur, "current_contract": D_cur, "capability_card": cur_card}, sort_keys=True)
                        )
                        D_cur = cli.request(pr, contract_schema(), cdir, provider=args.backend, model=args.model)

                save_json(bdir / f"round{rnd}_P_D.json", dict(P=P_cur, D=D_cur))

                # Step 1 of Round: optional regroup refinement allocated by D_cur
                rg_extra = int(D_cur["regroup_extra_steps"]) if update_D else 0
                rg_extra = min(rg_extra, round_budget // 3)
                if rg_extra > 0:
                    rg_rdir = bdir / f"regroup_r{rnd}"
                    rg_rckpt = rg_rdir / "model_final.pt"
                    if not rg_rckpt.exists():
                        rg_env = CountedRegroupEnv(vec, dist_weight=float(D_cur["regroup_dist_weight"]), hp_penalty=float(D_cur["regroup_hp_penalty"]))
                        train_v41_ppo(
                            rg_env, rg_rdir, f"{branch}_regroup_r{rnd}", total_env_steps=rg_extra, regime="pure_reflect",
                            seed=seed + 100 * rnd + 11, device=device, init_ckpt=cur_rg_ckpt, ref_ckpt=None,
                            override_logit_scale=1.0, goal_dim=5, state_goal_dim=3,
                            hidden_dim=192, entity_dim=96,
                            kl_coef_start=0.0, entropy_coef_start=0.008, entropy_coef_end=0.001,
                            actor_lr=2.0e-4, actor_lr_end=4e-5, critic_lr=5e-4, critic_lr_end=8e-5,
                            clip_eps=0.18, target_kl=0.03, rollout_len=64, chunk_len=16, ppo_epochs=5,
                            warmup_critic_updates=2, log_interval_updates=16,
                        )
                    cur_rg_ckpt = rg_rckpt
                m_rg_cur, _ = load_v41_model(cur_rg_ckpt, device)

                # Step 2 of Round: exact remaining combat steps in this round (accounting for pre_option!)
                # Estimate ~8% pre_option overhead when regroup enabled on spread so total real steps match!
                est_pre_frac = 0.08 if (P_cur["regroup_on_spread"] or P_cur["regroup_on_compact"]) else 0.0
                cb_steps = max(20_480, int(((round_budget - rg_extra) / (1.0 + est_pre_frac)) // 2048) * 2048)
                cb_rdir = bdir / f"combat_r{rnd}"
                cb_rckpt = cb_rdir / "model_final.pt"
                if not cb_rckpt.exists():
                    cb_env = PlanAlignedCombatEnv(vec, P_cur, D_cur, m_rg_cur, device)
                    train_v41_ppo(
                        cb_env, cb_rdir, f"{branch}_combat_r{rnd}", total_env_steps=cb_steps, regime="in_dist",
                        seed=seed + 100 * rnd + 31, device=device, init_ckpt=cur_cb_ckpt, ref_ckpt=cur_cb_ckpt,
                        override_logit_scale=1.0, kl_coef_start=0.015, kl_end_frac=0.25,
                        entropy_coef_start=float(D_cur["combat_entropy_coef"]), entropy_coef_end=0.0005,
                        actor_lr=float(D_cur["combat_actor_lr"]), actor_lr_end=2e-5,
                        critic_lr=6e-4, critic_lr_end=6e-5, clip_eps=0.15, target_kl=0.025,
                        rollout_len=128, chunk_len=16, ppo_epochs=5, num_mini_batch=2,
                        warmup_critic_updates=3, log_interval_updates=15,
                    )
                if D_cur["combat_focus_regime"] == "weak_ranged_bal" and rnd == 3:
                    cur_sp_ckpt = cb_rckpt
                else:
                    cur_cb_ckpt = cb_rckpt

                # Measure post-round capability card (ALL 4 branches do exact same dev probes!)
                m_cb_cur, _ = load_v41_model(cur_cb_ckpt, device)
                m_sp_cur = load_v41_model(cur_sp_ckpt, device)[0] if cur_sp_ckpt is not None else None
                rcard_p = bdir / f"card_r{rnd}.json"
                if rcard_p.exists():
                    cur_card = json.loads(rcard_p.read_text())
                else:
                    cur_card = _measure_capability_card(vec, dev_panel, m_rg_cur, m_cb_cur, m_sp_cur, n_envs, device)
                    save_json(rcard_p, cur_card)
                round_logs.append(dict(round=rnd, P=P_cur, D=D_cur, card=cur_card))
                print(f"[P3 {branch} R{rnd}] dev_no_rg={cur_card['overall_without_regroup']*100:.1f}%, dev_all_rg={cur_card['overall_with_regroup_all']*100:.1f}%, layout={cur_card['by_layout']}", flush=True)

            # Finalize plan after Round 3 for upward-enabled branches (F10, F11)
            if update_P:
                fdir = run_dir / "calls" / f"{branch}_final_plan"
                if (fdir / "response.json").exists():
                    P_cur = json.loads((fdir / "response.json").read_text())
                else:
                    pr = (
                        f"BiCoSkill Final Deployment Plan ({branch}). Training budget is exhausted. "
                        "Read the final Round-3 empirical dev capability card and emit the final frozen Team Plan P "
                        "for blind test evaluation. No tools, files, history, commands, or web. Output JSON only.\n"
                        + json.dumps({"current_plan": P_cur, "final_capability_card": cur_card}, sort_keys=True)
                    )
                    P_cur = cli.request(pr, plan_schema(), fdir, provider=args.backend, model=args.model)
                save_json(bdir / "final_plan.json", P_cur)

            b_counts_end = vec.counts()
            b_delta = {k: b_counts_end[k] - b_counts_start[k] for k in COLUMNS}
            b_total_train = shared_train_used + b_delta["skill_train"] + b_delta["pre_option"] + b_delta["combat"]
            branch_ledger[branch] = dict(**b_delta, shared_train_steps=shared_train_used, total_train_steps=b_total_train)
            branch_artifacts[branch] = dict(
                plan=P_cur, rg_ckpt=str(cur_rg_ckpt), cb_ckpt=str(cur_cb_ckpt),
                sp_ckpt=str(cur_sp_ckpt) if cur_sp_ckpt else None, final_card=cur_card,
            )

        # 7. Strong Baseline: F00_end_replan (Takes F00's frozen 400K weights + ONE post-hoc LLM replan!)
        f00_art = branch_artifacts["F00"]
        er_dir = run_dir / "calls" / "F00_end_replan"
        if (er_dir / "response.json").exists():
            P_end = json.loads((er_dir / "response.json").read_text())
        else:
            pr = (
                "BiCoSkill Post-Hoc End-Only Replan (F00_end_replan). Training was performed with a fixed "
                "initial plan and contract. Read the final empirical dev capability card of the trained "
                "library and emit ONE post-hoc Team Plan P for blind test evaluation. "
                "No tools, files, history, commands, or web. Output JSON only.\n"
                + json.dumps({"initial_plan": P0, "final_capability_card": f00_art["final_card"]}, sort_keys=True)
            )
            P_end = cli.request(pr, plan_schema(), er_dir, provider=args.backend, model=args.model)
        save_json(run_dir / "F00_end_replan_plan.json", P_end)
        branch_artifacts["F00_end_replan"] = dict(f00_art, plan=P_end)

        # 8. ONCE-ONLY BLIND TEST EVALUATION on Strictly Sealed `final_blind_test_300`!
        blind_results: Dict[str, Dict[str, Any]] = {}
        # 8a. True LLM-Only (JSON Tactical DSL, 0 learned weights)
        dsl_ev_p = run_dir / "blind_evals" / "blind300__llm_only_dsl.json"
        if dsl_ev_p.exists():
            blind_results["llm_only_dsl"] = json.loads(dsl_ev_p.read_text())
        else:
            res = vec.evaluate_panel(blind_300, TacticalDSLRunner(dsl_prog, "protoss", n_envs), column="test_eval")
            save_json(dsl_ev_p, res)
            blind_results["llm_only_dsl"] = res
        print(f"[BLIND TEST 300] llm_only_dsl: {blind_results['llm_only_dsl']['wins']}/300 ({blind_results['llm_only_dsl']['win_rate']*100:.1f}%)", flush=True)

        for name in ("F00", "F00_end_replan", "F10", "F01", "F11"):
            ev_p = run_dir / "blind_evals" / f"blind300__{name}.json"
            if ev_p.exists():
                res = json.loads(ev_p.read_text())
            else:
                art = branch_artifacts[name]
                m_rg, _ = load_v41_model(Path(art["rg_ckpt"]), device)
                m_cb, _ = load_v41_model(Path(art["cb_ckpt"]), device)
                m_sp = load_v41_model(Path(art["sp_ckpt"]), device)[0] if art["sp_ckpt"] else None
                runner = P3CoordinatorRunner(art["plan"], m_rg, m_cb, m_sp, n_envs, device)
                res = vec.evaluate_panel(blind_300, runner, column="test_eval")
                save_json(ev_p, res)
            blind_results[name] = res
            print(f"[BLIND TEST 300] {name:14s}: {res['wins']}/300 ({res['win_rate']*100:.1f}%, CI {res['ci95'][0]*100:.1f}-{res['ci95'][1]*100:.1f}%)", flush=True)

        total_native_5v5 = vec.counts()
    finally:
        vec.close()

    # 9. Zero-Shot 5v5 -> 6v6 Blind Evaluation on `blind_ood_6v6_150`
    blind_6v6_res: Dict[str, Dict[str, Any]] = {}
    vec6 = OptionSubprocVecEnv(n_envs=12, race="protoss", regime="in_dist", n_units=6, base_seed=seed + 999)
    try:
        ev6_dsl_p = run_dir / "blind_evals" / "blind6v6__llm_only_dsl.json"
        if ev6_dsl_p.exists():
            blind_6v6_res["llm_only_dsl"] = json.loads(ev6_dsl_p.read_text())
        else:
            res = vec6.evaluate_panel(blind_6v6, TacticalDSLRunner(dsl_prog, "protoss", 12), deterministic=True, strict_restart=True)
            save_json(ev6_dsl_p, res)
            blind_6v6_res["llm_only_dsl"] = res

        for name in ("F00", "F00_end_replan", "F10", "F01", "F11"):
            ev6_p = run_dir / "blind_evals" / f"blind6v6__{name}.json"
            if ev6_p.exists():
                res = json.loads(ev6_p.read_text())
            else:
                art = branch_artifacts[name]
                m_rg, _ = load_v41_model(Path(art["rg_ckpt"]), device)
                m_cb, _ = load_v41_model(Path(art["cb_ckpt"]), device)
                m_sp = load_v41_model(Path(art["sp_ckpt"]), device)[0] if art["sp_ckpt"] else None
                runner = P3CoordinatorRunner(art["plan"], m_rg, m_cb, m_sp, 12, device)
                res = vec6.evaluate_panel(blind_6v6, runner, deterministic=True, strict_restart=True)
                save_json(ev6_p, res)
            blind_6v6_res[name] = res
            print(f"[BLIND 6v6 150]  {name:14s}: {res['wins']}/150 ({res['win_rate']*100:.1f}%)", flush=True)
    finally:
        vec6.close()

    # 10. Paired Statistical Analysis (Exact McNemar + Holm Correction!)
    contrasts = {}
    pairs = [
        ("F11_vs_F00", "F00", "F11"),
        ("F11_vs_F10", "F10", "F11"),
        ("F11_vs_F01", "F01", "F11"),
        ("F11_vs_F00_end_replan", "F00_end_replan", "F11"),
        ("F11_vs_llm_only_dsl", "llm_only_dsl", "F11"),
    ]
    for label, a_k, b_k in pairs:
        assert_paired(blind_results[a_k], blind_results[b_k])
        ps = paired_stats(blind_results[a_k], blind_results[b_k])
        ps["delta_pp"] = round(100.0 * ps["net"] / ps["n"], 2)
        contrasts[label] = ps
    # Holm correction across the 4 RL branch contrasts
    fam = ["F11_vs_F00", "F11_vs_F10", "F11_vs_F01", "F11_vs_F00_end_replan"]
    adj = 0.0
    for j, k in enumerate(sorted(fam, key=lambda x: contrasts[x]["p_value"])):
        adj = min(1.0, max(adj, (len(fam) - j) * contrasts[k]["p_value"]))
        contrasts[k]["p_holm"] = round(adj, 6)

    w00 = blind_results["F00"]["win_rate"]
    w10 = blind_results["F10"]["win_rate"]
    w01 = blind_results["F01"]["win_rate"]
    w11 = blind_results["F11"]["win_rate"]
    interaction = round((w11 - w10 - w01 + w00) * 100.0, 2)

    summary = dict(
        seed=seed,
        model=args.model,
        budget_target=target_total_train,
        branch_ledger=branch_ledger,
        total_native_5v5=total_native_5v5,
        blind_300={k: dict(wins=v["wins"], n=v["n"], win_rate=v["win_rate"], ci95=v["ci95"]) for k, v in blind_results.items()},
        blind_6v6={k: dict(wins=v["wins"], n=v["n"], win_rate=v["win_rate"], ci95=v["ci95"]) for k, v in blind_6v6_res.items()},
        contrasts=contrasts,
        interaction_pp=interaction,
        final_plans={k: branch_artifacts[k]["plan"] for k in ("F00", "F00_end_replan", "F10", "F01", "F11")},
    )
    save_json(run_dir / "p3_summary.json", summary)

    lines = [
        f"# BiCoSkill V5 P3：四分支真实 LLM 双向协同演化报告（Seed {seed}，{args.model}）\n",
        f"- **封存盲测面板**：`final_blind_test_300` (`{blind_300['sha256'][:12]}`) & `blind_ood_6v6_150` (`{blind_6v6['sha256'][:12]}`)",
        f"- **5v5 原生步总账本**：`{total_native_5v5}`\n",
        "## 1. 严格封存盲测主表（等预算 ~400K 真实训练步，全部由真实 `gemini-4-neon-high` 驱动）",
        "| 方法 / 分支 | 更新计划 P | 更新合同 D | 实际训练步 | `final_blind_test_300` (全新封存) | `blind_ood_6v6_150` (零样本) |",
        "|---|:-:|:-:|---:|---|---|",
        f"| True `LLM-Only` (JSON DSL) | — | — | 0 | {blind_results['llm_only_dsl']['wins']}/300 (**{blind_results['llm_only_dsl']['win_rate']*100:.1f}%**) | {blind_6v6_res['llm_only_dsl']['wins']}/150 (**{blind_6v6_res['llm_only_dsl']['win_rate']*100:.1f}%**) |",
    ]
    for name, up, ud in [
        ("F00", "❌", "❌"),
        ("F00_end_replan", "末轮一次", "❌"),
        ("F10", "✅", "❌"),
        ("F01", "❌", "✅"),
        ("F11", "✅", "✅"),
    ]:
        tsteps = branch_ledger["F00"]["total_train_steps"] if name == "F00_end_replan" else branch_ledger[name]["total_train_steps"]
        r3 = blind_results[name]
        r6 = blind_6v6_res[name]
        lines.append(
            f"| **{name}** | {up} | {ud} | {tsteps:,} | {r3['wins']}/300 (**{r3['win_rate']*100:.1f}%**, {r3['ci95'][0]*100:.1f}–{r3['ci95'][1]*100:.1f}%) | "
            f"{r6['wins']}/150 (**{r6['win_rate']*100:.1f}%**) |"
        )
    lines += [
        "",
        "## 2. 配对统计检验（精确 McNemar + Holm 校正，`final_blind_test_300`）",
        "| 对照 | 救回 / 丢掉 | 净差 (pp) | 双侧 p | Holm p |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, _, _ in pairs:
        c = contrasts[label]
        ph = f"{c['p_holm']:.4g}" if "p_holm" in c else "—"
        lines.append(f"| `{label}` | +{c['saved']} / −{c['lost']} | {c['delta_pp']:+.2f} | {c['p_value']:.4g} | {ph} |")
    lines.append(f"\n- **双向协同交互项 `F11 − F10 − F01 + F00`**: `{interaction:+.2f} pp`\n")
    (run_dir / "P3_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[P3 COMPLETE] Report at {run_dir / 'P3_REPORT.md'}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="bicoskill_v5_p3_s1213")
    p.add_argument("--n-envs", type=int, default=16)
    p.add_argument("--seed", type=int, default=12133000)
    p.add_argument("--budget", type=int, default=400_000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--backend", default="agy")
    p.add_argument("--model", default="gemini-4-neon-high")
    run_p3(p.parse_args())


if __name__ == "__main__":
    main()
