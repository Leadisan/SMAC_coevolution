"""Continuation-Aligned Role-Masked PPO Trainer for BiCoSkill V6 Functional Skills.

Key anti-reward-hacking & fair-accounting innovations:
  1. Warm-starts every functional skill from the current strong backbone (`init_ckpt = backbone_ckpt`)
     using native EntityTransformerV41 architecture (zero goal-dim hack; 5v5 + zero-shot 6v6!).
  2. Strict Role-Masked PPO: policy gradient and entropy updates apply ONLY on active trainable
     agents (`train_mask[t, agent] == 1.0`), while non-trainable teammates execute their frozen
     policies cleanly.
  3. Continuation Team-Value Alignment: whenever a finite-horizon skill (`opening_pre`,
     `role_specialist`, `cross_role_parallel`, `first_contact_window`) hands control back to the
     frozen backbone BEFORE episode termination, the environment rolls out the frozen backbone to
     episode end and delivers `w_team_outcome * R_team` directly on the handover step—making
     selfish reward-hacking (abandoning the team to farm local survival) impossible!
  4. Honest Native Step Ledger: EVERY environment step is logged under `LedgerEnv` columns
     (`pre_option` = pre-trigger prefix, `skill_train` = active skill window, `combat` = post-handover
     backbone continuation) and reported in `receipt.json` with zero hidden steps.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from paper_coev.coev_options.options import extract_ally_xy_vit
from paper_coev.coev_v41.networks_v41 import load_v41_model
from paper_coev.coev_v5.ledger_env import LedgerEnv
from paper_coev.coev_v5.protocol_v5 import sha
from paper_coev.coev_v6.contracts import (
    FunctionalSkillWindow,
    any_enemy_visible,
    check_trigger_predicate,
    opening_info_from_obs,
    spec_matches_scope,
    validate_contract_semantics,
)
from paper_coev.protocol import save_json
from paper_coev.vec_env import SMACv2EpisodeFactory


class FunctionalSkillTrainEnv:
    """Vectorized training environment for ANY V6 functional skill contract D_r."""

    def __init__(
        self,
        vec: LedgerEnv,
        backbone_model: torch.nn.Module,
        contract: Dict[str, Any],
        *,
        train_role: str = "primary",  # "primary" or "support"
        partner_model: Optional[torch.nn.Module] = None,
        device: torch.device = torch.device("cpu"),
        seed: int = 16000001,
    ):
        validate_contract_semantics(contract)
        if train_role not in ("primary", "support"):
            raise ValueError(f"train_role must be primary or support, got {train_role}")
        self.vec = vec
        self.backbone = backbone_model.eval()
        self.partner = partner_model.eval() if partner_model is not None else None
        self.contract = dict(contract)
        self.train_role = train_role
        self.device = device

        self.n_envs = int(vec.n_envs)
        self.n_agents = int(vec.n_agents)
        self.n_actions = int(vec.n_actions)
        self.obs_shape = int(vec.obs_shape)
        self.state_shape = int(vec.state_shape)
        self.race = str(vec.race)

        self.factories = [
            SMACv2EpisodeFactory(race=self.race, regime="in_dist", n_units=self.n_agents, seed=seed + 10007 * (i + 1))
            for i in range(self.n_envs)
        ]
        self.h_base = torch.zeros(1, self.n_envs, self.n_agents, self.backbone.hidden_dim, device=device)
        self.h_part = (
            torch.zeros(1, self.n_envs, self.n_agents, self.partner.hidden_dim, device=device)
            if self.partner is not None
            else None
        )
        self.last_act = torch.zeros(self.n_envs, self.n_agents, self.n_actions, device=device)
        self.ids = torch.eye(self.n_agents, device=device)

        self.windows: List[Optional[FunctionalSkillWindow]] = [None] * self.n_envs
        self.cur_obs: List[Optional[np.ndarray]] = [None] * self.n_envs
        self.cur_state: List[Optional[np.ndarray]] = [None] * self.n_envs
        self.cur_avail: List[Optional[np.ndarray]] = [None] * self.n_envs

        # Audit counters
        self.sampled_episodes = 0
        self.in_scope_episodes = 0
        self.no_trigger_skips = 0
        self.completed_windows = 0
        self.local_successes = 0
        self.team_wins = 0
        self.pre_trigger_steps = 0
        self.active_skill_steps = 0
        self.post_handover_steps = 0

    def _sample_spec(self, i: int) -> Dict[str, Any]:
        scope = str(self.contract["target_scope"])
        fw = int(self.contract["focused_workers"])
        # Enforced Replay-Floor: focused_workers <= 12 (schema-enforced!) guarantees >=25% natural distribution!
        focused = (i < fw) and (scope != "all")
        trig_kind = str(self.contract["trigger"]["kind"])
        min_sp = float(self.contract["trigger"]["min_spread"])
        max_sp = float(self.contract["trigger"]["max_spread"])

        for _ in range(1024):
            sp = self.factories[i].next_spec()
            hit = spec_matches_scope(sp, scope)
            if focused and not hit:
                continue
            # Ensure opening_spread contracts sample valid triggerable spreads without silent fallback
            if trig_kind == "opening_spread":
                xy = np.asarray(sp["ally_start_positions"], dtype=float)
                sp_d = float(np.max(np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)))
                if not (min_sp <= sp_d <= max_sp):
                    continue
            if self.contract["roles"]["primary_role"] in ("pressured_ranged", "all_ranged"):
                if not any(u in ("stalker", "colossus") for u in sp["ally_team"]):
                    continue
            if self.contract["roles"]["support_mode"] in ("nearest_melee", "all_melee"):
                if "zealot" not in sp["ally_team"]:
                    continue
            self.sampled_episodes += 1
            self.in_scope_episodes += int(hit)
            return sp
        raise RuntimeError(f"Unable to satisfy contract sampling scope={scope}, trig={trig_kind} after 1024 tries")

    def _active_train_mask(self, win: FunctionalSkillWindow) -> np.ndarray:
        if self.train_role == "primary":
            if (self.contract["skill_class"] == "cross_role_parallel") and (not self.contract["roles"]["train_support_separately"]) and np.any(win.s_mask):
                return (win.p_mask | win.s_mask).astype(np.float32)
            return win.p_mask.astype(np.float32)
        return win.s_mask.astype(np.float32)

    @torch.no_grad()
    def _reset_workers_to_trigger(self, worker_ids: List[int]) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Batch-parallel lockstep reset + frozen-backbone pre-trigger rollout across all requested workers."""
        if not worker_ids:
            return {}
        done_res: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        attempts: Dict[int, int] = {i: 0 for i in worker_ids}
        # Per-worker active episode state: (obs, state, avail, oinfo, ever_saw, step_idx)
        live: Dict[int, List[Any]] = {}

        def _start_fresh(ids_to_start: List[int]) -> None:
            for i in ids_to_start:
                attempts[i] += 1
                if attempts[i] > 80:
                    raise RuntimeError(f"Worker {i} failed to trigger contract {self.contract['skill_name']} in 80 episodes")
                sp = self._sample_spec(i)
                self.vec.parents[i].send(("reset", sp))
            for i in ids_to_start:
                o, s, a, _ = self.vec.parents[i].recv()
                self.h_base[:, i].zero_()
                if self.h_part is not None:
                    self.h_part[:, i].zero_()
                self.last_act[i].zero_()
                oinfo = opening_info_from_obs(o, a, self.race)
                ever_saw = any_enemy_visible(o, self.race)
                live[i] = [o, s, a, oinfo, ever_saw, 0]

        _start_fresh(list(worker_ids))

        while live:
            to_step: List[int] = []
            to_restart: List[int] = []
            for i in list(live.keys()):
                o, s, a, oinfo, ever_saw, step_idx = live[i]
                if any_enemy_visible(o, self.race):
                    ever_saw = True
                    live[i][4] = True
                fire, pid = check_trigger_predicate(
                    self.contract,
                    o,
                    oinfo,
                    step_idx=step_idx,
                    ever_saw_enemy=ever_saw,
                    already_used_this_ep=False,
                    race=self.race,
                )
                if fire:
                    win = FunctionalSkillWindow(self.contract, o, primary_id=pid, race=self.race)
                    tmask = self._active_train_mask(win)
                    if float(tmask.sum()) > 0.0:
                        self.windows[i] = win
                        self.cur_obs[i] = o
                        self.cur_state[i] = s
                        self.cur_avail[i] = a
                        done_res[i] = (o, s, a, tmask)
                        del live[i]
                        continue
                if step_idx >= 95:
                    self.no_trigger_skips += 1
                    del live[i]
                    to_restart.append(i)
                else:
                    to_step.append(i)

            if to_step:
                # Single batched GPU forward pass across all pre-trigger workers!
                K = len(to_step)
                ot = torch.as_tensor(np.stack([live[i][0] for i in to_step]), dtype=torch.float32, device=self.device).reshape(K * self.n_agents, self.obs_shape)
                avt = torch.as_tensor(np.stack([live[i][2] for i in to_step]), dtype=torch.float32, device=self.device).reshape(K * self.n_agents, self.n_actions)
                la_b = torch.stack([self.last_act[i] for i in to_step], dim=0).reshape(K * self.n_agents, self.n_actions)
                hb_b = torch.stack([self.h_base[:, i] for i in to_step], dim=1).reshape(1, K * self.n_agents, self.backbone.hidden_dim)
                ids_b = self.ids.unsqueeze(0).expand(K, -1, -1).reshape(K * self.n_agents, self.n_agents)
                acts_t, _, _, h_bn, _ = self.backbone.act_step(ot, avt, la_b, ids_b, hb_b, deterministic=True)
                acts_2d = acts_t.reshape(K, self.n_agents)
                h_bn_3d = h_bn.reshape(1, K, self.n_agents, self.backbone.hidden_dim)
                acts_np = acts_2d.detach().cpu().numpy().astype(np.int64)
                with self.vec.column("pre_option"):
                    for k, i in enumerate(to_step):
                        self.h_base[:, i] = h_bn_3d[:, k]
                        self.last_act[i] = F.one_hot(acts_2d[k], num_classes=self.n_actions).float()
                        self.vec.parents[i].send(("step", [int(x) for x in acts_np[k]]))
                    for i in to_step:
                        o, s, a, _, done, _ = self.vec.parents[i].recv()
                        self.pre_trigger_steps += 1
                        if done:
                            self.no_trigger_skips += 1
                            del live[i]
                            to_restart.append(i)
                        else:
                            live[i][0] = o
                            live[i][1] = s
                            live[i][2] = a
                            live[i][5] += 1

            if to_restart:
                _start_fresh(to_restart)
        return done_res

    @torch.no_grad()
    def _rollout_backbone_continuations_batch(self, pending: Dict[int, Tuple[np.ndarray, np.ndarray]]) -> Dict[int, Tuple[bool, float]]:
        """Batch-parallel frozen-backbone continuation rollout across all handed-over workers (`combat` column)."""
        if not pending:
            return {}
        reset_gru = bool(self.contract["handover"]["reset_successor_gru"])
        active: Dict[int, List[Any]] = {}
        for i, (o, a) in pending.items():
            if reset_gru:
                self.h_base[:, i].zero_()
            active[i] = [o, a, 0.0, 0]  # obs, avail, ep_ret, steps
        out: Dict[int, Tuple[bool, float]] = {}

        while active:
            ids_cur = list(active.keys())
            K = len(ids_cur)
            ot = torch.as_tensor(np.stack([active[i][0] for i in ids_cur]), dtype=torch.float32, device=self.device).reshape(K * self.n_agents, self.obs_shape)
            avt = torch.as_tensor(np.stack([active[i][1] for i in ids_cur]), dtype=torch.float32, device=self.device).reshape(K * self.n_agents, self.n_actions)
            la_b = torch.stack([self.last_act[i] for i in ids_cur], dim=0).reshape(K * self.n_agents, self.n_actions)
            hb_b = torch.stack([self.h_base[:, i] for i in ids_cur], dim=1).reshape(1, K * self.n_agents, self.backbone.hidden_dim)
            ids_b = self.ids.unsqueeze(0).expand(K, -1, -1).reshape(K * self.n_agents, self.n_agents)
            acts_t, _, _, h_bn, _ = self.backbone.act_step(ot, avt, la_b, ids_b, hb_b, deterministic=True)
            acts_2d = acts_t.reshape(K, self.n_agents)
            h_bn_3d = h_bn.reshape(1, K, self.n_agents, self.backbone.hidden_dim)
            acts_np = acts_2d.detach().cpu().numpy().astype(np.int64)
            with self.vec.column("combat"):
                for k, i in enumerate(ids_cur):
                    self.h_base[:, i] = h_bn_3d[:, k]
                    self.last_act[i] = F.one_hot(acts_2d[k], num_classes=self.n_actions).float()
                    self.vec.parents[i].send(("step", [int(x) for x in acts_np[k]]))
                for i in ids_cur:
                    o, _s, a, rew, done, info = self.vec.parents[i].recv()
                    self.post_handover_steps += 1
                    active[i][2] += float(rew)
                    active[i][3] += 1
                    if done or active[i][3] >= 130:
                        won = bool(done and info.get("battle_won", False))
                        _, _, alive = extract_ally_xy_vit(o, self.race)
                        surv_frac = float(alive.mean()) if won else 0.0
                        ep_ret = active[i][2]
                        score = (1.0 + 0.2 * surv_frac) if won else (-1.0 + 0.15 * float(np.clip(ep_ret / 20.0, 0.0, 1.0)))
                        out[i] = (won, float(score))
                        del active[i]
                    else:
                        active[i][0] = o
                        active[i][1] = a
        return out

    def reset_all(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        res = self._reset_workers_to_trigger(list(range(self.n_envs)))
        return (
            np.stack([res[i][0] for i in range(self.n_envs)]),
            np.stack([res[i][1] for i in range(self.n_envs)]),
            np.stack([res[i][2] for i in range(self.n_envs)]),
            np.stack([res[i][3] for i in range(self.n_envs)]),
        )

    @torch.no_grad()
    def step(self, learner_actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        """Step all n_envs workers by one active skill step (`skill_train` column)."""
        exec_actions: List[List[int]] = []
        for i in range(self.n_envs):
            win = self.windows[i]
            assert win is not None
            o = self.cur_obs[i]
            a = self.cur_avail[i]
            assert o is not None and a is not None
            ot = torch.as_tensor(o, dtype=torch.float32, device=self.device)
            avt = torch.as_tensor(a, dtype=torch.float32, device=self.device)

            # Backbone actions for non-active teammates (also keeps h_base synced)
            b_acts_t, _, _, h_bn, _ = self.backbone.act_step(
                ot, avt, self.last_act[i], self.ids, self.h_base[:, i], deterministic=True
            )
            self.h_base[:, i] = h_bn
            merged = b_acts_t.detach().cpu().numpy().astype(np.int64)

            # Partner frozen policy (when training support while primary is frozen, or vice versa)
            if self.partner is not None and self.h_part is not None:
                p_acts_t, _, _, h_pn, _ = self.partner.act_step(
                    ot, avt, self.last_act[i], self.ids, self.h_part[:, i], deterministic=True
                )
                self.h_part[:, i] = h_pn
                p_np = p_acts_t.detach().cpu().numpy().astype(np.int64)
                partner_mask = win.p_mask if self.train_role == "support" else win.s_mask
                merged[partner_mask] = p_np[partner_mask]

            # Active trainable role receives learner's sampled PPO actions
            tmask = self._active_train_mask(win) > 0.5
            merged[tmask] = learner_actions[i][tmask]

            # Enforce strict legality fallback if dead agent mask differs
            for ag in range(self.n_agents):
                if a[ag, int(merged[ag])] < 0.5:
                    merged[ag] = int(np.argmax(a[ag]))
            self.last_act[i] = F.one_hot(torch.as_tensor(merged, dtype=torch.long, device=self.device), num_classes=self.n_actions).float()
            exec_actions.append([int(x) for x in merged])

        with self.vec.column("skill_train"):
            for i in range(self.n_envs):
                self.vec.parents[i].send(("step", exec_actions[i]))
            results = [c.recv() for c in self.vec.parents]
        self.active_skill_steps += self.n_envs

        rews = np.zeros(self.n_envs, dtype=np.float32)
        dones = np.zeros(self.n_envs, dtype=bool)
        infos: List[Dict[str, Any]] = [{} for _ in range(self.n_envs)]

        w_team = float(self.contract["reward_weights"]["w_team_outcome"])
        pending_cont: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        need_reset: List[int] = []

        for i, (o, s, a, env_rew, env_done, env_info) in enumerate(results):
            win = self.windows[i]
            assert win is not None
            shaping, win_done, w_info = win.step(o, env_done=bool(env_done))
            total_rew = shaping + 0.05 * float(env_rew)
            rews[i] = float(total_rew)
            infos[i] = w_info

            if win_done:
                dones[i] = True
                need_reset.append(i)
                if env_done:
                    won = bool(env_info.get("battle_won", False))
                    _, _, alive = extract_ally_xy_vit(o, self.race)
                    outcome_score = (1.0 + 0.2 * float(alive.mean())) if won else -1.0
                    rews[i] += float(w_team * outcome_score)
                    self.completed_windows += 1
                    self.local_successes += int(w_info["local_success"])
                    self.team_wins += int(won)
                    infos[i]["team_won"] = won
                else:
                    pending_cont[i] = (o, a)
            else:
                self.cur_obs[i] = o
                self.cur_state[i] = s
                self.cur_avail[i] = a

        # Batch-parallel backbone continuation rollouts for all handed-over workers at once!
        if pending_cont:
            cont_res = self._rollout_backbone_continuations_batch(pending_cont)
            for i, (won, outcome_score) in cont_res.items():
                rews[i] += float(w_team * outcome_score)
                self.completed_windows += 1
                self.local_successes += int(infos[i]["local_success"])
                self.team_wins += int(won)
                infos[i]["team_won"] = won

        # Batch-parallel reset to next genuine trigger across all completed workers!
        reset_res = self._reset_workers_to_trigger(need_reset) if need_reset else {}

        obs_l, st_l, av_l, tm_l = [], [], [], []
        for i in range(self.n_envs):
            if i in reset_res:
                o_n, s_n, a_n, tm_n = reset_res[i]
                obs_l.append(o_n)
                st_l.append(s_n)
                av_l.append(a_n)
                tm_l.append(tm_n)
            else:
                assert self.cur_obs[i] is not None and self.cur_state[i] is not None and self.cur_avail[i] is not None and self.windows[i] is not None
                obs_l.append(self.cur_obs[i])
                st_l.append(self.cur_state[i])
                av_l.append(self.cur_avail[i])
                tm_l.append(self._active_train_mask(self.windows[i]))

        return np.stack(obs_l), np.stack(st_l), np.stack(av_l), np.stack(tm_l), rews, dones, infos

    def audit_stats(self) -> Dict[str, Any]:
        return dict(
            sampled_episodes=int(self.sampled_episodes),
            in_scope_episodes=int(self.in_scope_episodes),
            no_trigger_skips=int(self.no_trigger_skips),
            completed_windows=int(self.completed_windows),
            train_local_success_rate=round(self.local_successes / max(1, self.completed_windows), 4),
            train_team_win_rate=round(self.team_wins / max(1, self.completed_windows), 4),
            pre_trigger_steps=int(self.pre_trigger_steps),
            active_skill_steps=int(self.active_skill_steps),
            post_handover_steps=int(self.post_handover_steps),
            total_native_steps_env=int(self.pre_trigger_steps + self.active_skill_steps + self.post_handover_steps),
        )


def train_functional_skill_ppo(
    env: FunctionalSkillTrainEnv,
    init_ckpt: Path,
    save_dir: Path,
    tag: str,
    *,
    total_skill_steps: int = 49_152,
    max_total_native_steps: Optional[int] = None,
    rollout_len: int = 64,
    ppo_epochs: int = 4,
    num_mini_batch: int = 2,
    actor_lr: float = 1.2e-4,
    actor_lr_end: float = 3.0e-5,
    critic_lr: float = 4.0e-4,
    critic_lr_end: float = 1.0e-4,
    clip_eps: float = 0.14,
    entropy_coef: float = 0.0025,
    kl_coef: float = 0.015,
    target_kl: float = 0.022,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    warmup_critic_updates: int = 2,
    seed: int = 16000001,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Any]:
    """Role-masked recurrent PPO warm-started from `init_ckpt` with KL anchoring."""
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))
    save_dir.mkdir(parents=True, exist_ok=True)

    model, meta = load_v41_model(init_ckpt, device)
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

    obs_np, st_np, av_np, tm_np = env.reset_all()
    h_a = torch.zeros(1, B, model.hidden_dim, device=device)
    h_c = torch.zeros(1, B, model.hidden_dim, device=device)
    la = torch.zeros(B, n_act, device=device)

    history: List[Dict[str, Any]] = []
    grad_updates = 0
    active_samples_total = 0
    t0 = time.monotonic()

    for upd in range(1, n_updates + 1):
        frac = (upd - 1) / max(1, n_updates - 1)
        opt.param_groups[0]["lr"] = actor_lr + frac * (actor_lr_end - actor_lr)
        opt.param_groups[1]["lr"] = critic_lr + frac * (critic_lr_end - critic_lr)

        b_obs = np.zeros((rollout_len, B, obs_dim), dtype=np.float32)
        b_st = np.zeros((rollout_len, B, state_dim), dtype=np.float32)
        b_av = np.zeros((rollout_len, B, n_act), dtype=np.float32)
        b_la = np.zeros((rollout_len, B, n_act), dtype=np.float32)
        b_tm = np.zeros((rollout_len, B), dtype=np.float32)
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
            tm_f = tm_np.reshape(B)
            m_step = np.repeat((~prev_done).astype(np.float32), n_a)

            b_obs[t] = obs_f
            b_st[t] = st_exp
            b_av[t] = av_f
            b_la[t] = la.cpu().numpy()
            b_tm[t] = tm_f
            b_mask[t] = m_step

            ot = torch.as_tensor(obs_f, dtype=torch.float32, device=device)
            stt = torch.as_tensor(st_exp, dtype=torch.float32, device=device)
            avt = torch.as_tensor(av_f, dtype=torch.float32, device=device)

            with torch.no_grad():
                acts_t, lp_t, vals_t, h_a, h_c = model.act_step(
                    ot, avt, la, ids_flat, h_a, state=stt, h_critic=h_c, deterministic=False
                )
            b_act[t] = acts_t.cpu().numpy()
            b_logp[t] = lp_t.cpu().numpy()
            b_val[t] = vals_t.cpu().numpy()

            obs_np, st_np, av_np, tm_np, rew_np, done_np, _ = env.step(b_act[t].reshape(n_envs, n_a))
            b_rew[t] = np.repeat(rew_np, n_a)
            prev_done = done_np

            la = F.one_hot(acts_t, num_classes=n_act).float()
            for w in range(n_envs):
                if done_np[w]:
                    s_i, e_i = w * n_a, (w + 1) * n_a
                    h_a[:, s_i:e_i].zero_()
                    h_c[:, s_i:e_i].zero_()
                    la[s_i:e_i].zero_()

        # Bootstrap last value & compute GAE
        with torch.no_grad():
            st_last = np.broadcast_to(st_np[:, None, :], (n_envs, n_a, state_dim)).reshape(B, state_dim)
            _, _, last_v, _, _ = model.act_step(
                torch.as_tensor(obs_np.reshape(B, obs_dim), dtype=torch.float32, device=device),
                torch.as_tensor(av_np.reshape(B, n_act), dtype=torch.float32, device=device),
                la,
                ids_flat,
                h_a,
                state=torch.as_tensor(st_last, dtype=torch.float32, device=device),
                h_critic=h_c,
                deterministic=False,
            )
            next_val = last_v.cpu().numpy()
            next_nonterm = np.repeat((~prev_done).astype(np.float32), n_a)

        adv = np.zeros_like(b_rew)
        gae = np.zeros(B, dtype=np.float32)
        for t in reversed(range(rollout_len)):
            nt = next_nonterm if t == rollout_len - 1 else b_mask[t + 1]
            nv = next_val if t == rollout_len - 1 else b_val[t + 1]
            delta = b_rew[t] + gamma * nv * nt - b_val[t]
            gae = delta + gamma * gae_lambda * nt * gae
            adv[t] = gae
        ret = adv + b_val

        # Normalize advantages STRICTLY over active trainable samples
        active_bool = b_tm > 0.5
        active_samples_total += int(active_bool.sum())
        if active_bool.sum() > 1:
            adv_m = adv[active_bool].mean()
            adv_s = adv[active_bool].std() + 1e-8
            adv = (adv - adv_m) / adv_s

        # Convert batch to tensors
        t_obs = torch.as_tensor(b_obs, dtype=torch.float32, device=device)
        t_st = torch.as_tensor(b_st, dtype=torch.float32, device=device)
        t_av = torch.as_tensor(b_av, dtype=torch.float32, device=device)
        t_la = torch.as_tensor(b_la, dtype=torch.float32, device=device)
        t_tm = torch.as_tensor(b_tm, dtype=torch.float32, device=device)
        t_act = torch.as_tensor(b_act, dtype=torch.long, device=device)
        t_old_lp = torch.as_tensor(b_logp, dtype=torch.float32, device=device)
        t_adv = torch.as_tensor(adv, dtype=torch.float32, device=device)
        t_ret = torch.as_tensor(ret, dtype=torch.float32, device=device)
        t_mask = torch.as_tensor(b_mask, dtype=torch.float32, device=device)
        t_ids = ids_flat.unsqueeze(0).expand(rollout_len, B, n_a)

        with torch.no_grad():
            ref_a_in = ref_model.build_actor_input(t_obs, t_la, t_ids)
            ref_logits, _ = ref_model._encode_actor(ref_a_in, h_a_init, t_mask.unsqueeze(-1))
            ref_logits = ref_logits.masked_fill(t_av < 0.5, -1e9)
            ref_probs = F.softmax(ref_logits, dim=-1)
            ref_log_probs = F.log_softmax(ref_logits, dim=-1)

        model.value_norm.update(t_ret)
        mb_size = max(1, B // num_mini_batch)
        warmup = upd <= warmup_critic_updates
        ep_pg, ep_v, ep_ent, ep_kl = [], [], [], []

        for _ in range(ppo_epochs):
            perm = torch.randperm(B, device=device)
            early_stop = False
            for start in range(0, B, mb_size):
                idx = perm[start : start + mb_size]
                mb_obs = t_obs[:, idx]
                mb_st = t_st[:, idx]
                mb_av = t_av[:, idx]
                mb_la = t_la[:, idx]
                mb_ids = t_ids[:, idx]
                mb_act = t_act[:, idx]
                mb_olp = t_old_lp[:, idx]
                mb_adv = t_adv[:, idx]
                mb_ret_norm = model.value_norm.normalize(t_ret[:, idx])
                mb_m = t_mask[:, idx]
                mb_tm = t_tm[:, idx]

                new_lp, ent, vals_norm, masked_logits = model.evaluate_sequence(
                    mb_obs,
                    mb_st,
                    mb_av,
                    mb_la,
                    mb_ids,
                    mb_act,
                    h_a_init[:, idx],
                    h_c_init[:, idx],
                    mb_m.unsqueeze(-1),
                )

                v_loss = 0.5 * ((vals_norm - mb_ret_norm) ** 2).mean()
                tm_sum = mb_tm.sum().clamp_min(1.0)
                ratio = torch.exp(new_lp - mb_olp)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv
                pg_loss = -(torch.min(surr1, surr2) * mb_tm).sum() / tm_sum
                ent_mean = (ent * mb_tm).sum() / tm_sum
                approx_kl = (((mb_olp - new_lp) * mb_tm).sum() / tm_sum).item()

                cur_logp = F.log_softmax(masked_logits, dim=-1)
                kl_ref_step = (ref_probs[:, idx] * (ref_log_probs[:, idx] - cur_logp)).sum(dim=-1)
                kl_ref = (kl_ref_step * mb_tm).sum() / tm_sum

                if warmup:
                    loss = v_loss
                else:
                    loss = pg_loss + 0.5 * v_loss - entropy_coef * ent_mean + kl_coef * kl_ref

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                grad_updates += 1

                ep_pg.append(float(pg_loss.item()))
                ep_v.append(float(v_loss.item()))
                ep_ent.append(float(ent_mean.item()))
                ep_kl.append(float(approx_kl))

                if (not warmup) and approx_kl > target_kl * 1.5:
                    early_stop = True
                    break
            if early_stop:
                break

        au_now = env.audit_stats()
        hit_native_cap = (max_total_native_steps is not None) and (au_now["total_native_steps_env"] >= int(max_total_native_steps))
        if upd == 1 or upd == n_updates or hit_native_cap or upd % max(1, n_updates // 8) == 0:
            au = au_now
            row = dict(
                update=upd,
                skill_steps=upd * rollout_len * n_envs,
                total_native_steps=au["total_native_steps_env"],
                train_local_sr=au["train_local_success_rate"],
                train_team_wr=au["train_team_win_rate"],
                pg_loss=round(float(np.mean(ep_pg)), 4),
                v_loss=round(float(np.mean(ep_v)), 4),
                ent=round(float(np.mean(ep_ent)), 4),
                kl=round(float(np.mean(ep_kl)), 5),
                warmup=warmup,
            )
            history.append(row)
            print(
                f"[{tag}] upd={upd}/{n_updates} skill_steps={row['skill_steps']} total_steps={row['total_native_steps']} "
                f"local_sr={row['train_local_sr']*100:.1f}% team_wr={row['train_team_wr']*100:.1f}% "
                f"v={row['v_loss']:.3f} ent={row['ent']:.3f} kl={row['kl']:.4f}" + (" [WARMUP]" if warmup else ""),
                flush=True,
            )
        if hit_native_cap:
            break

    final_ckpt = save_dir / "model_final.pt"
    model.save(
        final_ckpt,
        metadata=dict(
            skill_name=env.contract["skill_name"],
            skill_class=env.contract["skill_class"],
            train_role=env.train_role,
            init_ckpt=str(init_ckpt),
            init_sha=sha(init_ckpt),
            seed=seed,
            contract=env.contract,
        ),
    )
    audit = env.audit_stats()
    summary = dict(
        tag=tag,
        ckpt=str(final_ckpt),
        final_sha=sha(final_ckpt),
        init_sha=sha(init_ckpt),
        seed=seed,
        train_role=env.train_role,
        grad_updates=grad_updates,
        active_samples_total=active_samples_total,
        wall_clock_sec=round(time.monotonic() - t0, 1),
        audit=audit,
        history=history,
    )
    save_json(save_dir / "train_log.json", summary)
    return summary
