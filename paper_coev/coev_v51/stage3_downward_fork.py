"""BiCoSkill V5.1 Stage 3 (Step 3A): Role-A-Only Downward Contract Fork under Fixed Role Assignments.

Implements GPT's 2026-12-13 causal audit (REVIEW.md Sections 4.2, 4.3, 5 & next_experiments.csv row 3A):
  - Strictly trains ONLY Role A (peel_id) via Role-A-masked PPO (`loss_mask` nonzero ONLY on Role A).
    All non-peel teammates execute the frozen successor combat controller (and optional 1 designated
    frozen supporter for `t < support_window_steps`), NEVER updated.
  - Strict equal skill-step budget (`32,768` skill steps), fixed entropy coefficient, fixed deployment
    thresholds (`hp=0.55, dist=0.55`), and fixed frozen verifier (`StrictPeelSupportTaskV51`, zero
    enemy-unseen fake damage, zero non-trigger fallback coercion).
  - Forks 5 branches from the EXACT SAME parent checkpoint (`P2 parent_r1`):
      1. `fixed_old_contract`  : baseline uniform curriculum + default local reward weights
      2. `llm_revised_contract`: real frozen `gemini-4-neon-medium` reads Stage 2 capability card +
                                 evaluation assignment (LLM plan or explicit probe) and emits constrained reward + curriculum
      3. `reward_only`         : ONLY LLM's reward weights + old uniform curriculum
      4. `curriculum_only`     : ONLY LLM's roster curriculum + old default reward weights
      5. `non_llm_heuristic`   : matched-budget deterministic non-LLM contract baseline
  - Audits full contract consumption (actual sampled roster counts, mean reward components, role steps,
    prefix non-trigger skips, gradient updates, exact native step ledger).
  - Evaluates parent + all 5 forks under BOTH fixed `P_new` and fixed `P_old` on a completely disjoint
    120-episode evaluation panel (`v51_s3_eval_120`).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from jsonschema import Draft202012Validator

from paper_coev.coev_v41.networks_v41 import load_v41_model
from paper_coev.coev_v5 import llm_driver as cli
from paper_coev.coev_v5.ledger_env import COLUMNS, LedgerEnv
from paper_coev.coev_v5.protocol_v5 import FROZEN, sha
from paper_coev.coev_v51.stage1_compatibility import paired_subset, save_json, wilson_ci
from paper_coev.coev_v51.stage2_multirole import (
    DEFAULT_WEIGHTS,
    ROSTER_BUCKETS,
    MultiRoleDivisionRunner,
    StrictPeelSupportTaskV51,
    build_disjoint_panel,
)
from paper_coev.coev_v5_loop.p2_multirole import detect_peel_trigger
from paper_coev.config import ROOT
from paper_coev.protocol import assert_paired
from paper_coev.vec_env import SMACv2EpisodeFactory

FIXED_HP_THRESH = 0.55
FIXED_DIST_THRESH = 0.55
FIXED_ENTROPY_COEF = 0.010


def downward_contract_schema() -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "hypothesis": {"type": "string"},
            "w_sep": {"type": "number", "minimum": 0.2, "maximum": 4.0},
            "w_enemy_dmg": {"type": "number", "minimum": 0.0, "maximum": 2.0},
            "w_peel_loss": {"type": "number", "minimum": 0.5, "maximum": 5.0},
            "w_team_loss": {"type": "number", "minimum": 0.0, "maximum": 3.0},
            "w_time": {"type": "number", "minimum": 0.0, "maximum": 0.12},
            "w_success": {"type": "number", "minimum": 0.5, "maximum": 5.0},
            "w_fail": {"type": "number", "minimum": 0.5, "maximum": 5.0},
            "prob_melee_heavy": {"type": "number", "minimum": 0.05, "maximum": 0.85},
            "prob_balanced": {"type": "number", "minimum": 0.05, "maximum": 0.85},
            "prob_ranged_only": {"type": "number", "minimum": 0.05, "maximum": 0.85},
        },
        "required": [
            "hypothesis",
            "w_sep",
            "w_enemy_dmg",
            "w_peel_loss",
            "w_team_loss",
            "w_time",
            "w_success",
            "w_fail",
            "prob_melee_heavy",
            "prob_balanced",
            "prob_ranged_only",
        ],
        "additionalProperties": False,
    }


def default_old_contract() -> Dict[str, Any]:
    return dict(
        hypothesis="Baseline fixed contract D_old: balanced local shaping and natural roster sampling.",
        w_sep=1.5,
        w_enemy_dmg=0.5,
        w_peel_loss=2.0,
        w_team_loss=1.0,
        w_time=0.04,
        w_success=2.0,
        w_fail=2.0,
        prob_melee_heavy=0.35,
        prob_balanced=0.55,
        prob_ranged_only=0.10,
    )


def build_non_llm_heuristic_contract(stage2_card: Dict[str, Any], target_mode: str) -> Dict[str, Any]:
    """Deterministic equal-budget non-LLM contract baseline using the exact same Stage 2 dev card."""
    # Find weakest roster bucket under target_mode on the Stage 2 dev card
    wrs = {}
    for rb in ROSTER_BUCKETS:
        row = stage2_card.get("by_roster", {}).get(rb, {}).get(target_mode, {})
        wr = row.get("win_rate")
        wrs[rb] = float(wr) if wr is not None else 0.70
    # Soft inverse-winrate curriculum weights (clipped into schema bounds)
    raw = {rb: max(0.05, 1.0 - wrs[rb]) for rb in ROSTER_BUCKETS}
    s = sum(raw.values())
    probs = {rb: round(min(0.80, max(0.08, raw[rb] / s)), 3) for rb in ROSTER_BUCKETS}
    # Deterministic weight shift for reduced-support survival
    return dict(
        hypothesis=f"Non-LLM heuristic: inverse-winrate roster focus ({probs}) + stronger survival/separation shaping.",
        w_sep=2.4,
        w_enemy_dmg=0.3,
        w_peel_loss=3.2,
        w_team_loss=1.0,
        w_time=0.03,
        w_success=2.8,
        w_fail=2.8,
        prob_melee_heavy=probs["melee_heavy"],
        prob_balanced=probs["balanced"],
        prob_ranged_only=probs["ranged_only"],
    )


def roster_bucket_of_team(ally_team: Sequence[str]) -> str:
    n_melee = sum(1 for u in ally_team if u == "zealot")
    if n_melee >= 3:
        return "melee_heavy"
    if n_melee >= 1:
        return "balanced"
    return "ranged_only"


class RoleAOnlyPeelEnv:
    """Vectorized training environment that strictly trains ONLY Role A while teammates run frozen policies.

    - Samples episodes according to contract's roster curriculum (normalized probabilities over
      {melee_heavy, balanced, ranged_only}, always requiring at least one ranged unit).
    - Rolls forward with the frozen successor until `detect_peel_trigger` fires (`pre_option` column).
      Never fabricates fallback targets: if an episode ends without triggering, logs `no_trigger_skips`
      and starts a fresh episode until a genuine trigger state is reached.
    - During the 10-step window (`skill_train` column):
        * Role A uses the action supplied by the PPO learner.
        * If `support_count == '1'` and `t < support_window_steps`, the 1 designated supporter executes
          the frozen supporter policy; all other teammates ALWAYS execute the frozen successor combat policy.
    """

    def __init__(
        self,
        vec: LedgerEnv,
        successor_model: torch.nn.Module,
        supporter_model: Optional[torch.nn.Module],
        contract: Dict[str, Any],
        *,
        support_count: str = "0",
        support_window_steps: int = 0,
        device: torch.device = torch.device("cpu"),
        seed: int = 13300000,
    ):
        Draft202012Validator(downward_contract_schema()).validate(contract)
        self.vec = vec
        self.cb_model = successor_model.eval()
        self.sup_model = supporter_model.eval() if supporter_model is not None else None
        self.contract = dict(contract)
        self.support_count = str(support_count)
        self.support_window_steps = int(support_window_steps)
        self.device = device
        self.n_envs = vec.n_envs
        self.n_agents = vec.n_agents
        self.n_actions = vec.n_actions
        self.race = vec.race
        self.obs_shape = vec.obs_shape + 6
        self.state_shape = vec.state_shape + 3

        probs = np.array(
            [
                float(contract["prob_melee_heavy"]),
                float(contract["prob_balanced"]),
                float(contract["prob_ranged_only"]),
            ],
            dtype=np.float64,
        )
        self.roster_probs = probs / probs.sum()
        self.rng = np.random.default_rng(seed)
        self.factories = [
            SMACv2EpisodeFactory(race=self.race, regime="in_dist", n_units=self.n_agents, seed=seed + 10007 * (i + 1))
            for i in range(self.n_envs)
        ]

        # Per-env frozen teammate hidden states (maintained cleanly from step 0 through peel window!)
        self.h_cb = torch.zeros(1, self.n_envs, self.n_agents, self.cb_model.hidden_dim, device=device)
        self.h_sup = (
            torch.zeros(1, self.n_envs, self.n_agents, self.sup_model.hidden_dim, device=device)
            if self.sup_model is not None
            else None
        )
        self.last_act = torch.zeros(self.n_envs, self.n_agents, self.n_actions, device=device)
        self.ids = torch.eye(self.n_agents, device=device)

        self.tasks: List[Optional[StrictPeelSupportTaskV51]] = [None] * self.n_envs
        self.cur_raw_obs: List[Optional[np.ndarray]] = [None] * self.n_envs
        self.cur_avail: List[Optional[np.ndarray]] = [None] * self.n_envs

        # Audit counters proving contract consumption
        self.sampled_rosters: Counter = Counter()
        self.triggered_rosters: Counter = Counter()
        self.no_trigger_skips: int = 0
        self.completed_windows: int = 0
        self.window_successes: int = 0
        self.reward_sum: float = 0.0
        self.step_count: int = 0

    def _sample_spec(self, i: int) -> Tuple[Dict[str, Any], str]:
        target_rb = str(self.rng.choice(ROSTER_BUCKETS, p=self.roster_probs))
        for _ in range(96):
            sp = self.factories[i].next_spec()
            if not any(u in ("stalker", "colossus") for u in sp["ally_team"]):
                continue
            rb = roster_bucket_of_team(sp["ally_team"])
            if rb == target_rb:
                self.sampled_rosters[rb] += 1
                return sp, rb
        # Fallback: any ranged-containing spec
        for _ in range(48):
            sp = self.factories[i].next_spec()
            if any(u in ("stalker", "colossus") for u in sp["ally_team"]):
                rb = roster_bucket_of_team(sp["ally_team"])
                self.sampled_rosters[rb] += 1
                return sp, rb
        sp = self.factories[i].next_spec()
        rb = roster_bucket_of_team(sp["ally_team"])
        self.sampled_rosters[rb] += 1
        return sp, rb

    @torch.no_grad()
    def _reset_to_genuine_trigger(self, i: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Reset worker i and roll frozen successor until a real peel trigger occurs (zero fallback!)."""
        for _attempt in range(12):
            sp, rb = self._sample_spec(i)
            self.vec.parents[i].send(("reset", sp))
            o, s, a, _ = self.vec.parents[i].recv()
            self.h_cb[:, i].zero_()
            if self.h_sup is not None:
                self.h_sup[:, i].zero_()
            self.last_act[i].zero_()
            for _step in range(48):
                pid = detect_peel_trigger(o, FIXED_HP_THRESH, FIXED_DIST_THRESH, self.race)
                if pid is not None:
                    task = StrictPeelSupportTaskV51(o, peel_id=pid, support_count=self.support_count, race=self.race)
                    self.tasks[i] = task
                    self.cur_raw_obs[i] = o
                    self.cur_avail[i] = a
                    self.triggered_rosters[rb] += 1
                    return task.observe_for_skill(o), task.state_for_skill(s), a, task.peel_mask.astype(np.float32)
                ot = torch.as_tensor(o, dtype=torch.float32, device=self.device)
                at = torch.as_tensor(a, dtype=torch.float32, device=self.device)
                acts, _, _, h_n, _ = self.cb_model.act_step(ot, at, self.last_act[i], self.ids, self.h_cb[:, i], deterministic=True)
                self.h_cb[:, i].copy_(h_n)
                self.last_act[i].copy_(F.one_hot(acts, num_classes=self.n_actions).float())
                with self.vec.column("pre_option"):
                    self.vec.parents[i].send(("step", [int(x) for x in acts.cpu().numpy()]))
                    no, ns, na, _nr, ndone, _inf = self.vec.parents[i].recv()
                if ndone or ns is None:
                    break
                o, s, a = no, ns, na
            self.no_trigger_skips += 1
        raise RuntimeError(f"Worker {i} failed to reach a genuine peel trigger in 12 episodes")

    def reset_all(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        out_o, out_s, out_a, out_m = [], [], [], []
        for i in range(self.n_envs):
            go, gs, av, pm = self._reset_to_genuine_trigger(i)
            out_o.append(go)
            out_s.append(gs)
            out_a.append(av)
            out_m.append(pm)
        return np.stack(out_o), np.stack(out_s), np.stack(out_a), np.stack(out_m)

    @torch.no_grad()
    def step(self, ppo_actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        """Execute Role A's action from `ppo_actions` and frozen policies for all non-peel allies."""
        exec_actions: List[List[int]] = []
        for i in range(self.n_envs):
            task = self.tasks[i]
            assert task is not None
            o = self.cur_raw_obs[i]
            a = self.cur_avail[i]
            ot = torch.as_tensor(o, dtype=torch.float32, device=self.device)
            at = torch.as_tensor(a, dtype=torch.float32, device=self.device)

            # Frozen successor computes base combat actions for all teammates
            cb_acts, _, _, h_cb_n, _ = self.cb_model.act_step(ot, at, self.last_act[i], self.ids, self.h_cb[:, i], deterministic=True)
            self.h_cb[:, i].copy_(h_cb_n)
            aa = cb_acts.cpu().numpy()

            # Optional 1 frozen supporter during active support window
            if task.supporter_ids and self.sup_model is not None and task.t < self.support_window_steps:
                go = torch.as_tensor(task.observe_for_skill(o), dtype=torch.float32, device=self.device)
                s_acts, _, _, h_sup_n, _ = self.sup_model.act_step(go, at, self.last_act[i], self.ids, self.h_sup[:, i], deterministic=True)
                self.h_sup[:, i].copy_(h_sup_n)
                sa = s_acts.cpu().numpy()
                for sid in task.supporter_ids:
                    aa[sid] = sa[sid]

            # ONLY Role A takes the PPO learner's action!
            aa[task.peel_id] = int(ppo_actions[i, task.peel_id])
            self.last_act[i].copy_(F.one_hot(torch.as_tensor(aa, dtype=torch.long, device=self.device), num_classes=self.n_actions).float())
            exec_actions.append([int(x) for x in aa])

        with self.vec.column("skill_train"):
            for i in range(self.n_envs):
                self.vec.parents[i].send(("step", exec_actions[i]))
            results = [self.vec.parents[i].recv() for i in range(self.n_envs)]

        out_o, out_s, out_a, out_m, out_r, out_d, out_inf = [], [], [], [], [], [], []
        for i, (no, ns, na, _nr, ndone, _inf) in enumerate(results):
            task = self.tasks[i]
            assert task is not None
            rew, done, rec = task.advance(
                no if no is not None else self.cur_raw_obs[i],
                actions=np.asarray(exec_actions[i], dtype=np.int64),
                native_done=bool(ndone or ns is None),
                reward_weights=self.contract,
            )
            self.reward_sum += rew
            self.step_count += 1
            if done:
                self.completed_windows += 1
                if rec["skill_success"]:
                    self.window_successes += 1
                go, gs, av, pm = self._reset_to_genuine_trigger(i)
                out_o.append(go)
                out_s.append(gs)
                out_a.append(av)
                out_m.append(pm)
                out_r.append(rew)
                out_d.append(True)
                out_inf.append(rec)
            else:
                self.cur_raw_obs[i] = no
                self.cur_avail[i] = na
                out_o.append(task.observe_for_skill(no))
                out_s.append(task.state_for_skill(ns))
                out_a.append(na)
                out_m.append(task.peel_mask.astype(np.float32))
                out_r.append(rew)
                out_d.append(False)
                out_inf.append(rec)
        return (
            np.stack(out_o),
            np.stack(out_s),
            np.stack(out_a),
            np.stack(out_m),
            np.asarray(out_r, dtype=np.float32),
            np.asarray(out_d, dtype=bool),
            out_inf,
        )

    def consumption_audit(self) -> Dict[str, Any]:
        tot_s = sum(self.sampled_rosters.values())
        tot_t = sum(self.triggered_rosters.values())
        return dict(
            target_probs={k: round(float(p), 4) for k, p in zip(ROSTER_BUCKETS, self.roster_probs)},
            sampled_rosters=dict(self.sampled_rosters),
            sampled_fracs={k: round(self.sampled_rosters[k] / max(1, tot_s), 4) for k in ROSTER_BUCKETS},
            triggered_rosters=dict(self.triggered_rosters),
            triggered_fracs={k: round(self.triggered_rosters[k] / max(1, tot_t), 4) for k in ROSTER_BUCKETS},
            no_trigger_skips=int(self.no_trigger_skips),
            completed_windows=int(self.completed_windows),
            train_window_success_rate=round(self.window_successes / max(1, self.completed_windows), 4),
            mean_step_reward=round(self.reward_sum / max(1, self.step_count), 4),
            skill_steps_counted=int(self.step_count),
        )


def train_role_a_only_ppo(
    env: RoleAOnlyPeelEnv,
    init_ckpt: Path,
    save_dir: Path,
    tag: str,
    *,
    total_skill_steps: int = 32768,
    rollout_len: int = 64,
    ppo_epochs: int = 4,
    actor_lr: float = 2.0e-4,
    critic_lr: float = 5.0e-4,
    clip_eps: float = 0.18,
    entropy_coef: float = FIXED_ENTROPY_COEF,
    kl_coef: float = 0.01,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    warmup_critic_updates: int = 2,
    seed: int = 13300001,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Any]:
    """Strict Role-A-masked PPO: policy loss & entropy computed ONLY on peel_mask == 1.0."""
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))
    save_dir.mkdir(parents=True, exist_ok=True)

    model, _ = load_v41_model(init_ckpt, device)
    model.train()
    ref_model, _ = load_v41_model(init_ckpt, device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.Adam(
        [{"params": model.actor_parameters(), "lr": actor_lr}, {"params": model.critic_parameters(), "lr": critic_lr}],
        eps=1e-5,
    )

    n_envs, n_a, n_act = env.n_envs, env.n_agents, env.n_actions
    obs_dim, state_dim = env.obs_shape, env.state_shape
    B = n_envs * n_a
    ids_flat = torch.eye(n_a, device=device).unsqueeze(0).expand(n_envs, n_a, n_a).reshape(B, n_a)

    n_updates = max(1, total_skill_steps // (rollout_len * n_envs))
    obs_np, st_np, av_np, pm_np = env.reset_all()
    h_a = torch.zeros(1, B, model.hidden_dim, device=device)
    h_c = torch.zeros(1, B, model.hidden_dim, device=device)
    la = torch.zeros(B, n_act, device=device)

    recent_succ: List[float] = []
    grad_updates = 0
    role_a_samples_total = 0
    t0 = time.time()

    for upd in range(1, n_updates + 1):
        b_obs = np.zeros((rollout_len, B, obs_dim), dtype=np.float32)
        b_st = np.zeros((rollout_len, B, state_dim), dtype=np.float32)
        b_av = np.zeros((rollout_len, B, n_act), dtype=np.float32)
        b_la = np.zeros((rollout_len, B, n_act), dtype=np.float32)
        b_pm = np.zeros((rollout_len, B), dtype=np.float32)
        b_act = np.zeros((rollout_len, B), dtype=np.int64)
        b_logp = np.zeros((rollout_len, B), dtype=np.float32)
        b_val = np.zeros((rollout_len, B), dtype=np.float32)
        b_rew = np.zeros((rollout_len, B), dtype=np.float32)
        b_mask = np.ones((rollout_len, B), dtype=np.float32)

        h_a_init = h_a.detach().clone()
        h_c_init = h_c.detach().clone()
        prev_done = np.zeros(n_envs, dtype=bool)

        for t in range(rollout_len):
            st_exp = np.broadcast_to(st_np[:, None, :], (n_envs, n_a, state_dim)).reshape(B, state_dim)
            obs_f = obs_np.reshape(B, obs_dim)
            av_f = av_np.reshape(B, n_act)
            pm_f = pm_np.reshape(B)
            m_step = np.repeat((~prev_done).astype(np.float32), n_a)

            b_obs[t] = obs_f
            b_st[t] = st_exp
            b_av[t] = av_f
            b_la[t] = la.cpu().numpy()
            b_pm[t] = pm_f
            b_mask[t] = m_step

            ot = torch.as_tensor(obs_f, dtype=torch.float32, device=device)
            stt = torch.as_tensor(st_exp, dtype=torch.float32, device=device)
            avt = torch.as_tensor(av_f, dtype=torch.float32, device=device)

            acts_t, lp_t, vals_t, h_a, h_c = model.act_step(
                ot, avt, la, ids_flat, h_a, state=stt, h_critic=h_c, deterministic=False
            )
            b_act[t] = acts_t.cpu().numpy()
            b_logp[t] = lp_t.cpu().numpy()
            b_val[t] = vals_t.cpu().numpy()

            obs_np, st_np, av_np, pm_np, rew_np, done_np, infos = env.step(b_act[t].reshape(n_envs, n_a))
            b_rew[t] = np.repeat(rew_np, n_a)
            prev_done = done_np

            la = F.one_hot(acts_t, num_classes=n_act).float()
            for w in range(n_envs):
                if done_np[w]:
                    s_i, e_i = w * n_a, (w + 1) * n_a
                    h_a[:, s_i:e_i].zero_()
                    h_c[:, s_i:e_i].zero_()
                    la[s_i:e_i].zero_()
                    recent_succ.append(float(bool(infos[w].get("skill_success", False))))
                    if len(recent_succ) > 200:
                        recent_succ.pop(0)

        # Bootstrap next value
        st_exp_n = np.broadcast_to(st_np[:, None, :], (n_envs, n_a, state_dim)).reshape(B, state_dim)
        _, _, next_val_t, _, _ = model.act_step(
            torch.as_tensor(obs_np.reshape(B, obs_dim), dtype=torch.float32, device=device),
            torch.as_tensor(av_np.reshape(B, n_act), dtype=torch.float32, device=device),
            la,
            ids_flat,
            h_a,
            state=torch.as_tensor(st_exp_n, dtype=torch.float32, device=device),
            h_critic=h_c,
            deterministic=True,
        )
        next_val = next_val_t.cpu().numpy()

        # GAE (using mask of step t+1 for terminal boundary)
        b_nonterm = np.ones((rollout_len, B), dtype=np.float32)
        b_nonterm[:-1] = b_mask[1:]
        b_nonterm[-1] = np.repeat((~prev_done).astype(np.float32), n_a)

        adv = np.zeros((rollout_len, B), dtype=np.float32)
        gae = np.zeros(B, dtype=np.float32)
        for t in reversed(range(rollout_len)):
            nv = next_val if t == rollout_len - 1 else b_val[t + 1]
            delta = b_rew[t] + gamma * nv * b_nonterm[t] - b_val[t]
            gae = delta + gamma * gae_lambda * b_nonterm[t] * gae
            adv[t] = gae
        ret = adv + b_val

        # Normalize advantages ONLY over Role-A samples!
        pm_bool = b_pm > 0.5
        a_mean = adv[pm_bool].mean() if np.any(pm_bool) else adv.mean()
        a_std = adv[pm_bool].std() if np.any(pm_bool) else adv.std()
        adv_norm = (adv - a_mean) / (a_std + 1e-8)

        T = rollout_len
        t_obs = torch.as_tensor(b_obs, device=device)
        t_st = torch.as_tensor(b_st, device=device)
        t_av = torch.as_tensor(b_av, device=device)
        t_la = torch.as_tensor(b_la, device=device)
        t_ids = ids_flat.unsqueeze(0).expand(T, B, n_a)
        t_pm = torch.as_tensor(b_pm, device=device)  # [T, B]: 1.0 ONLY on Role A!
        t_act = torch.as_tensor(b_act, device=device)
        t_old_lp = torch.as_tensor(b_logp, device=device)
        t_adv = torch.as_tensor(adv_norm, device=device)
        t_ret = torch.as_tensor(ret, device=device)
        t_mask = torch.as_tensor(b_mask, device=device).unsqueeze(-1)  # [T, B, 1] for _encode_actor/_encode_critic

        role_a_samples_total += int(t_pm.sum().item())
        model.value_norm.update(t_ret[t_pm > 0.5] if (t_pm > 0.5).any() else t_ret.reshape(-1))
        t_ret_norm = model.value_norm.normalize(t_ret)

        with torch.no_grad():
            _, _, _, ref_logits = ref_model.evaluate_sequence(
                t_obs, t_st, t_av, t_la, t_ids, t_act, h_a_init, h_c_init, t_mask
            )
            ref_log_probs = F.log_softmax(ref_logits, dim=-1)

        warmup = upd <= warmup_critic_updates
        for _ep in range(ppo_epochs):
            new_lp, ent, v_pred_norm, logits = model.evaluate_sequence(
                t_obs, t_st, t_av, t_la, t_ids, t_act, h_a_init, h_c_init, t_mask
            )
            log_probs = F.log_softmax(logits, dim=-1)
            probs = log_probs.exp()
            kl_ref = (probs * (log_probs - ref_log_probs).clamp(-20.0, 20.0)).sum(dim=-1)

            # STRICT ROLE-A MASKING: policy, entropy, KL & value loss weighted strictly on Role A!
            m_sum = t_pm.sum().clamp(min=1.0)
            ratio = (new_lp - t_old_lp).clamp(-10.0, 10.0).exp()
            surr1 = ratio * t_adv
            surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * t_adv
            pi_loss = -(torch.minimum(surr1, surr2) * t_pm).sum() / m_sum
            ent_loss = -(ent * t_pm).sum() / m_sum
            kl_loss = (kl_ref * t_pm).sum() / m_sum
            v_loss = (((v_pred_norm - t_ret_norm) ** 2) * t_pm).sum() / m_sum

            loss = v_loss if warmup else (pi_loss + 0.5 * v_loss + entropy_coef * ent_loss + kl_coef * kl_loss)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            grad_updates += 1

        if upd in (1, warmup_critic_updates, n_updates // 2, n_updates):
            sr = 100.0 * float(np.mean(recent_succ)) if recent_succ else 0.0
            fps = int((upd * rollout_len * n_envs) / max(1e-3, time.time() - t0))
            print(f"[{tag}] upd={upd}/{n_updates} steps={upd*rollout_len*n_envs} fps={fps} succ={sr:.1f}% vloss={v_loss.item():.3f} {'[WARMUP]' if warmup else ''}", flush=True)

    ckpt_path = save_dir / "model_final.pt"
    meta = dict(
        tag=tag,
        total_skill_steps=int(n_updates * rollout_len * n_envs),
        grad_updates=int(grad_updates),
        role_a_samples_total=int(role_a_samples_total),
        consumption=env.consumption_audit(),
        contract=env.contract,
        elapsed_sec=round(time.time() - t0, 1),
    )
    model.save(ckpt_path, metadata=meta)
    save_json(save_dir / "train_audit.json", meta)
    return dict(ckpt_path=str(ckpt_path), **meta)


def role_assignments(plans: Dict[str, Any]) -> Dict[str, Any]:
    """Keep the planner's no-op distinct from a diagnostic intervention."""
    result = {}
    for key, fallback in (("old", "peel_b1"), ("new", "peel_b0")):
        actual = dict(plans[f"llm_P_{key}"])
        if set(actual) != set(ROSTER_BUCKETS):
            raise ValueError(f"incomplete Stage 2 plan: {key}")
        probe = all(mode == "none" for mode in actual.values())
        result[key] = dict(
            planner=actual,
            evaluated=dict.fromkeys(ROSTER_BUCKETS, fallback) if probe else dict(actual),
            source="diagnostic_probe" if probe else "stage2_llm",
        )
    return result


def render_stage3_report(summary: Dict[str, Any]) -> str:
    L: List[str] = []
    L.append(f"# BiCoSkill V5.1 Stage 3 角色 A 的训练与固定分工评估（{summary['model']}）\n")
    L.append(f"- 运行目录为 `{summary['run_dir']}`，上游记录来自 `{summary['stage2_run']}`。")
    roles = summary.get("role_assignments")
    if roles is None:
        source = ROOT / "paper_coev" / "runs" / summary["stage2_run"] / "plans_2C.json"
        roles = role_assignments(json.loads(source.read_text())["plans"])
    for key in ("old", "new"):
        info = roles[key]
        if info["evaluated"] != summary[f"P_{key}"]:
            raise ValueError(f"evaluation plan drift: {key}")
        label = "预设诊断干预" if info["source"] == "diagnostic_probe" else "上层选择"
        L.append(f"- `{key}` 的上层原始决策为 `{info['planner']}`。实际评估采用{label} `{info['evaluated']}`。")
    if any(r["source"] == "diagnostic_probe" for r in roles.values()):
        L.append("- **归因限制**　强制启用技能只能检验预设分工下的表现，不能据此认定上层自主改变了分工。")
    L.append(f"- **训练条件**　只更新 Role A（`loss_mask` 仅对 Role A 非零），冻结后继 `{summary['successor_name']}`，等预算 `{summary['skill_steps_per_branch']}` 技能步，固定熵 `{FIXED_ENTROPY_COEF}`，固定部署门槛 `hp={FIXED_HP_THRESH}, dist={FIXED_DIST_THRESH}`")
    L.append(f"- **独立评估面板**　`v51_s3_eval_{summary['eval_under_P_new']['base_none']['n']}` (`sha256={summary['eval_panel_sha'][:12]}`)")
    L.append(f"- **原生环境步总账本**　`{summary['native_steps']}`\n")

    L.append("## 1. 合同消费核查（证明合同确实被采样器与 PPO 消费）")
    L.append("| 分支 | 目标分布 `(melee/bal/ranged)` | 实测触发分布 | 奖励权重 `(sep/dmg/ploss/succ)` | 无触发跳过 | 技能步 | 前缀步 | 训练窗达标 |")
    L.append("|---|---|---|---|---:|---:|---:|---:|")
    for bname, info in summary["branches"].items():
        c = info["contract"]
        au = info["consumption"]
        tp = f"{au['target_probs']['melee_heavy']:.2f}/{au['target_probs']['balanced']:.2f}/{au['target_probs']['ranged_only']:.2f}"
        tf = f"{au['triggered_fracs']['melee_heavy']:.2f}/{au['triggered_fracs']['balanced']:.2f}/{au['triggered_fracs']['ranged_only']:.2f}"
        rw = f"{c['w_sep']:.1f}/{c['w_enemy_dmg']:.1f}/{c['w_peel_loss']:.1f}/{c['w_success']:.1f}"
        L.append(
            f"| `{bname}` | {tp} | {tf} | {rw} | {au['no_trigger_skips']} | "
            f"{info['native_delta']['skill_train']} | {info['native_delta']['pre_option']} | "
            f"{au['train_window_success_rate']*100:.1f}% |"
        )

    L.append("\n## 2. 目标评估条件下的严格配对结果")
    L.append("| 策略 | 胜局 | 胜率 (95% CI) | vs `fixed_old_contract` | 净验收成功率 | 满足触发条件 | 实际执行局数 | 支援人步/局 |")
    L.append("|---|---:|---|---|---|---|---:|---:|")
    for name, row in summary["eval_under_P_new"].items():
        loc = f"{row['local_success_rate']*100:.1f}%" if row["local_success_rate"] is not None else "—"
        L.append(
            f"| `{name}` | **{row['wins']}/{row['n']}** | **{row['win_rate']*100:.1f}%** "
            f"({row['ci95'][0]*100:.1f}–{row['ci95'][1]*100:.1f}%) | "
            f"{row['vs_old_pp']:+.2f} pp (`+{row['saved_vs_old']}/−{row['lost_vs_old']}`, `p={row['p_vs_old']}`) | "
            f"{loc} | {row['trigger_coverage']*100:.1f}% | {row.get('executed_episodes', '—')} | "
            f"{row['avg_supporter_person_steps']:.2f} |"
        )

    L.append("\n## 3. 对照评估条件下的同一批权重")
    L.append("| 策略 | 胜局 | 胜率 | vs `fixed_old_contract` | 净验收成功率 |")
    L.append("|---|---:|---|---|---|")
    for name, row in summary["eval_under_P_old"].items():
        loc = f"{row['local_success_rate']*100:.1f}%" if row["local_success_rate"] is not None else "—"
        L.append(
            f"| `{name}` | **{row['wins']}/{row['n']}** | **{row['win_rate']*100:.1f}%** | "
            f"{row['vs_old_pp']:+.2f} pp (`p={row['p_vs_old']}`) | {loc} |"
        )
    return "\n".join(L) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="BiCoSkill V5.1 Stage 3: Role-A-Only Downward Contract Fork")
    ap.add_argument("--run", default="bicoskill_v51_stage3_s1330")
    ap.add_argument("--stage2-run", default="bicoskill_v51_stage2_s1320")
    ap.add_argument("--seed", type=int, default=13300000)
    ap.add_argument("--skill-steps", type=int, default=32768)
    ap.add_argument("--n-eval", type=int, default=120)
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

    s2_dir = ROOT / "paper_coev" / "runs" / args.stage2_run
    s2_plans = json.loads((s2_dir / "plans_2C.json").read_text())["plans"]
    s2_card_new = json.loads((s2_dir / "cards" / "card_K_new.json").read_text())

    assignments = role_assignments(s2_plans)
    eval_plan_new = assignments["new"]["evaluated"]
    eval_plan_old = assignments["old"]["evaluated"]
    target_mode = next(m for m in eval_plan_new.values() if m != "none")

    train_support_cnt = {"peel_b0": "0", "peel_b1": "1", "peel_ball": "all"}.get(target_mode, "0")
    train_sup_win = 0 if train_support_cnt == "0" else 5

    run_dir = ROOT / "paper_coev" / "runs" / args.run
    panel_dir = run_dir / "panels"
    calls_dir = run_dir / "calls"
    eval_dir = run_dir / "evals"
    for d in (panel_dir, calls_dir, eval_dir):
        d.mkdir(parents=True, exist_ok=True)


    # Generate 5 downward contracts (LLM called ONCE, then reward_only & curriculum_only derived strictly!)
    D_old = default_old_contract()
    cdir = calls_dir / "llm_downward_contract"
    prompt = (
        "BiCoSkill Role-A Downward Contract Designer.\n"
        "The planner decisions and evaluation assignments are listed separately. A diagnostic_probe "
        "is an experimenter intervention when the planner chose none, not a decision by the planner.\n"
        f"Target evaluation assignment: {json.dumps(eval_plan_new, sort_keys=True)} "
        f"(training Role A under support_count={train_support_cnt}, support_window={train_sup_win} steps).\n"
        f"Only Role A's peel policy will be updated via Role-A-masked PPO for {args.skill_steps} skill steps. "
        "All teammates stay frozen on the base combat / supporter policies, entropy and deployment thresholds are fixed.\n"
        "Emit a constrained training contract (local reward weights + roster sampling probabilities) to maximize "
        "Role A's survival, clean separation, and team win rate under the target evaluation assignment.\n"
        "No tools, files, history, commands, or web. Output JSON only.\n"
        + json.dumps({"D_old": D_old, "assignments": assignments, "stage2_card": s2_card_new}, sort_keys=True)
    )
    if (cdir / "response.json").exists():
        if (cdir / "prompt.txt").read_text() != prompt:
            raise ValueError("cached contract has a different prompt, use a fresh --run directory")
        D_llm = json.loads((cdir / "response.json").read_text())
    else:
        D_llm = cli.request(prompt, downward_contract_schema(), cdir, provider=args.backend, model=args.model)

    eval_panel = build_disjoint_panel(panel_dir / f"v51_s3_eval_{args.n_eval}.json", "v51_s3_eval", args.n_eval, args.seed)
    D_reward_only = dict(
        D_old,
        hypothesis="Ablation: LLM reward weights only + D_old uniform roster curriculum.",
        w_sep=D_llm["w_sep"],
        w_enemy_dmg=D_llm["w_enemy_dmg"],
        w_peel_loss=D_llm["w_peel_loss"],
        w_team_loss=D_llm["w_team_loss"],
        w_time=D_llm["w_time"],
        w_success=D_llm["w_success"],
        w_fail=D_llm["w_fail"],
    )
    D_curriculum_only = dict(
        D_old,
        hypothesis="Ablation: LLM roster curriculum only + D_old default reward weights.",
        prob_melee_heavy=D_llm["prob_melee_heavy"],
        prob_balanced=D_llm["prob_balanced"],
        prob_ranged_only=D_llm["prob_ranged_only"],
    )
    D_non_llm = build_non_llm_heuristic_contract(s2_card_new, target_mode)

    contracts = {
        "fixed_old_contract": D_old,
        "llm_revised_contract": D_llm,
        "reward_only": D_reward_only,
        "curriculum_only": D_curriculum_only,
        "non_llm_heuristic": D_non_llm,
    }
    save_json(run_dir / "contracts.json", contracts)

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    m_succ, _ = load_v41_model(DEFAULT_WEIGHTS[args.successor], device)
    m_sup, _ = load_v41_model(DEFAULT_WEIGHTS["supporter_B"], device)
    parent_ckpt = DEFAULT_WEIGHTS["peel_A_old"]

    native_dir = run_dir / "native" / f"s_{int(time.time())}"
    vec = LedgerEnv(n_envs=args.n_envs, directory=native_dir, base_seed=args.seed + 19)

    branches_meta: Dict[str, Any] = {}
    ckpts: Dict[str, Path] = {"parent_A0": parent_ckpt}
    try:
        for b_idx, (bname, c_obj) in enumerate(contracts.items()):
            bdir = run_dir / "branches" / bname
            ckpt_p = bdir / "model_final.pt"
            audit_p = bdir / "train_audit.json"
            c_before = vec.counts()
            if ckpt_p.exists() and audit_p.exists():
                info = json.loads(audit_p.read_text())
                delta = {k: 0 for k in COLUMNS}
            else:
                env = RoleAOnlyPeelEnv(
                    vec,
                    m_succ,
                    m_sup,
                    c_obj,
                    support_count=train_support_cnt,
                    support_window_steps=train_sup_win,
                    device=device,
                    seed=args.seed + 1000 * (b_idx + 1),
                )
                info = train_role_a_only_ppo(
                    env,
                    parent_ckpt,
                    bdir,
                    f"s3_{bname}",
                    total_skill_steps=args.skill_steps,
                    seed=args.seed + 2000 * (b_idx + 1),
                    device=device,
                )
                c_after = vec.counts()
                delta = {k: c_after[k] - c_before[k] for k in COLUMNS}
            info["native_delta"] = delta
            branches_meta[bname] = info
            ckpts[bname] = ckpt_p

        # Evaluate base_none + parent + 5 forks under BOTH eval_plan_new and eval_plan_old!
        def _eval_ckpt(tag: str, ckpt: Optional[Path], plan: Dict[str, str]) -> Dict[str, Any]:
            out_p = eval_dir / f"{tag}.json"
            if out_p.exists():
                res = json.loads(out_p.read_text())
                if res.get("panel_sha256") == eval_panel["sha256"] and len(res.get("episodes", [])) == args.n_eval:
                    return res
            pm = load_v41_model(ckpt, device)[0] if ckpt is not None else None
            runner = MultiRoleDivisionRunner(
                cell_name=tag,
                successor_model=m_succ,
                peel_model=pm,
                supporter_model=m_sup,
                regime_plan=plan,
                hp_thresh=FIXED_HP_THRESH,
                dist_thresh=FIXED_DIST_THRESH,
                max_triggers=1,
                cooldown=8,
                horizon=10,
                n_envs=args.n_envs,
                device=device,
            )
            res = vec.evaluate_panel(eval_panel, runner, column="dev_eval")
            save_json(out_p, res)
            print(f"[V5.1 Stage 3] EVAL {tag}: {res['wins']}/{args.n_eval} ({res['win_rate']*100:.1f}%)", flush=True)
            return res

        eval_new_res: Dict[str, Dict[str, Any]] = {
            "base_none": _eval_ckpt("pnew__base_none", None, {rb: "none" for rb in ROSTER_BUCKETS})
        }
        eval_old_res: Dict[str, Dict[str, Any]] = {}
        for name, ck in ckpts.items():
            eval_new_res[name] = _eval_ckpt(f"pnew__{name}", ck, eval_plan_new)
            eval_old_res[name] = _eval_ckpt(f"pold__{name}", ck, eval_plan_old)

        native_steps = vec.counts()
    finally:
        vec.close()

    def _summarize_group(res_map: Dict[str, Dict[str, Any]], ref_key: str) -> Dict[str, Any]:
        ref = res_map[ref_key]
        mask = [True] * args.n_eval
        out = {}
        for name, r in res_map.items():
            assert_paired(ref, r)
            eps = r["episodes"]
            w = sum(int(e["won"]) for e in eps)
            lo, hi = wilson_ci(w, len(eps))
            ps = paired_subset(r, ref, mask)
            tr = [e for e in eps if e["planner_telemetry"]["triggered"]]
            fw = [e["planner_telemetry"]["first_window"] for e in tr if e["planner_telemetry"]["first_window"] is not None]
            loc_succ = sum(int(bool(x["skill_success"])) for x in fw)
            out[name] = dict(
                n=len(eps),
                wins=w,
                win_rate=round(w / len(eps), 4),
                ci95=[round(lo, 4), round(hi, 4)],
                vs_old_pp=ps["delta_pp"],
                saved_vs_old=ps["saved"],
                lost_vs_old=ps["lost"],
                p_vs_old=ps["p_value"],
                trigger_coverage=round(len(tr) / len(eps), 4),
                executed_episodes=sum(e["planner_telemetry"]["peel_steps_total"] > 0 for e in eps),
                local_success_rate=round(loc_succ / len(fw), 4) if fw else None,
                avg_supporter_person_steps=round(float(np.mean([e["planner_telemetry"]["supporter_person_steps_total"] for e in eps])), 2),
            )
        return out

    summary = dict(
        run_dir=str(run_dir),
        stage2_run=args.stage2_run,
        model=args.model,
        successor_name=args.successor,
        role_assignments=assignments,
        P_old=eval_plan_old,
        P_new=eval_plan_new,
        train_support_cnt=train_support_cnt,
        train_sup_win=train_sup_win,
        skill_steps_per_branch=args.skill_steps,
        eval_panel_sha=eval_panel["sha256"],
        native_steps=native_steps,
        elapsed_sec=round(time.time() - t0, 1),
        branches=branches_meta,
        eval_under_P_new=_summarize_group(eval_new_res, "fixed_old_contract"),
        eval_under_P_old=_summarize_group(eval_old_res, "fixed_old_contract"),
    )
    save_json(run_dir / "stage3_summary.json", summary)
    report_p = run_dir / "V51_STAGE3_REPORT.md"
    report_p.write_text(render_stage3_report(summary))
    print(f"[V5.1 Stage 3 COMPLETE] Report at {report_p} ({summary['elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
