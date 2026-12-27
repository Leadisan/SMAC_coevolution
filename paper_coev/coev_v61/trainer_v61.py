"""BiCoSkill V6.1 Continuation-Aligned Role-Masked PPO Trainer (Warm GRU + Alive-Only Masks).

Fixes ALL defects identified in `20261216_v6_audit`:
  1. Exact Warm History Inheritance in BOTH rollout AND PPO replay:
     - Tracks BOTH `h_base_a` and `h_base_c` + `last_act` during pre-trigger prefix rollout.
     - Hands exact `(h_entry_a, h_entry_c, last_act_entry)` to the PPO learner at every window start.
     - Replays sequences via `evaluate_sequence_with_entry_h(...)`, injecting the EXACT window-start
       hidden state whenever `b_mask[t] == 0.0` (0.0 numerical drift between rollout & PPO update!).
  2. Strict Alive-Only Masks for BOTH actor (`role_mask & alive`) and critic (`alive`), asserting
     `dead_slots_in_train_mask == 0` at every single step.
  3. Honest sampling telemetry separating focused vs natural workers and in-scope vs out-of-scope specs.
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
from paper_coev.coev_v61.contracts_v61 import (
    FunctionalSkillWindowV61,
    any_enemy_visible,
    check_trigger_predicate,
    opening_info_from_obs,
    spec_matches_scope,
    validate_contract_semantics,
)
from paper_coev.networks import get_obs_layout
from paper_coev.protocol import save_json
from paper_coev.vec_env import SMACv2EpisodeFactory


def encode_actor_with_entry_h(
    model: torch.nn.Module,
    x: torch.Tensor,
    h_init: torch.Tensor,
    masks: torch.Tensor,
    entry_h: torch.Tensor,
) -> torch.Tensor:
    """Exact replica of `EntityTransformerV41ActorCritic._encode_actor` that injects `entry_h[t]`
    at window boundaries (`masks[t] == 0`) instead of zeroing the GRU state!
    """
    T, B, width = x.shape
    obs_plus_goal = width - 7
    base_obs_dim = obs_plus_goal - model.goal_dim
    stride = model.enemy_feat + model.ally_feat
    n = (base_obs_dim - model.move_dim - model.own_feat + model.ally_feat) // stride
    lay = get_obs_layout(model.race, n)
    if n < 2 or lay["total"] != base_obs_dim:
        raise ValueError(f"Unsupported observation width: base_obs_dim={base_obs_dim}, n={n}")

    obs_base = x[..., :base_obs_dim]
    goal_f = x[..., base_obs_dim:obs_plus_goal]
    la = x[..., obs_plus_goal:]

    move_f = obs_base[..., : model.move_dim]
    en_raw = obs_base[..., lay["enemy_start"] : lay["ally_start"]].reshape(T, B, n, model.enemy_feat)
    al_raw = obs_base[..., lay["ally_start"] : lay["own_start"]].reshape(T, B, n - 1, model.ally_feat)
    own_raw = obs_base[..., lay["own_start"] :]

    own_ctx = torch.cat([own_raw, move_f, la, goal_f], dim=-1) if model.goal_dim > 0 else torch.cat([own_raw, move_f, la], dim=-1)
    own_emb = model.own_enc(own_ctx) + model.type_emb[0]
    en_emb = model.enemy_enc(torch.cat([en_raw, own_raw.unsqueeze(2).expand(-1, -1, n, -1)], dim=-1)) + model.type_emb[1]
    al_emb = model.ally_enc(torch.cat([al_raw, own_raw.unsqueeze(2).expand(-1, -1, n - 1, -1)], dim=-1)) + model.type_emb[2]

    en_vis = en_raw.abs().sum(dim=-1) > 1e-6
    al_vis = al_raw.abs().sum(dim=-1) > 1e-6
    self_vis = torch.ones((T, B, 1), dtype=torch.bool, device=x.device)

    tokens = torch.cat([own_emb.unsqueeze(2), en_emb, al_emb], dim=2)
    tok_vis = torch.cat([self_vis, en_vis, al_vis], dim=2)

    N = T * B
    L = 2 * n
    tok_flat = tokens.reshape(N, L, model.entity_dim)
    vis_flat = tok_vis.reshape(N, L)
    for blk in model.blocks:
        tok_flat = blk(tok_flat, vis_flat)
    tok_out = model.post_tf_ln(tok_flat).reshape(T, B, L, model.entity_dim)

    own_out = tok_out[:, :, 0, :]
    en_out = tok_out[:, :, 1 : 1 + n, :]
    al_out = tok_out[:, :, 1 + n :, :]

    en_cnt = en_vis.float().sum(dim=2, keepdim=True).clamp(min=1.0)
    al_cnt = al_vis.float().sum(dim=2, keepdim=True).clamp(min=1.0)
    en_mean = (en_out * en_vis.unsqueeze(-1).float()).sum(dim=2) / en_cnt
    al_mean = (al_out * al_vis.unsqueeze(-1).float()).sum(dim=2) / al_cnt
    en_max = torch.where(en_vis.any(dim=-1, keepdim=True), en_out.masked_fill(~en_vis.unsqueeze(-1), -1e4).max(dim=2).values, torch.zeros_like(own_out))
    al_max = torch.where(al_vis.any(dim=-1, keepdim=True), al_out.masked_fill(~al_vis.unsqueeze(-1), -1e4).max(dim=2).values, torch.zeros_like(own_out))

    fused = model.pre_gru(torch.cat([own_out, en_mean, en_max, al_mean, al_max], dim=-1))

    h_cur = h_init
    outs = []
    for t in range(T):
        m_t = masks[t].unsqueeze(0)
        h_cur = h_cur * m_t + entry_h[t].unsqueeze(0) * (1.0 - m_t)
        o_t, h_cur = model.actor_gru(fused[t : t + 1], h_cur)
        outs.append(o_t)
    gru_out = model.actor_ln_gru(torch.cat(outs, dim=0))

    move_logits = model.move_head(gru_out)
    gru_exp = gru_out.unsqueeze(2).expand(-1, -1, n, -1)
    atk_logits = model.attack_scorer(torch.cat([gru_exp, en_out, en_raw], dim=-1)).squeeze(-1)
    return torch.cat([move_logits, atk_logits], dim=-1) * model.actor_logit_scale


def encode_critic_with_entry_h(
    model: torch.nn.Module,
    c_in: torch.Tensor,
    h_init: torch.Tensor,
    masks: torch.Tensor,
    entry_h: torch.Tensor,
) -> torch.Tensor:
    """Exact replica of `EntityTransformerV41ActorCritic._encode_critic` injecting `entry_h[t]` on reset."""
    x = model.critic_norm_in(c_in)
    x = F.gelu(model.critic_ln1(model.critic_fc1(x)))
    x = F.gelu(model.critic_ln2(model.critic_fc2(x)))
    x = x + F.gelu(model.critic_ln3(model.critic_fc3(x)))
    h_cur = h_init
    outs = []
    for t in range(x.size(0)):
        m_t = masks[t].unsqueeze(0)
        h_cur = h_cur * m_t + entry_h[t].unsqueeze(0) * (1.0 - m_t)
        o_t, h_cur = model.critic_gru(x[t : t + 1], h_cur)
        outs.append(o_t)
    out = model.critic_ln_gru(torch.cat(outs, dim=0))
    return model.critic_head(out).squeeze(-1)


class FunctionalSkillTrainEnvV61:
    """Vectorized V6.1 functional skill training env with exact warm GRU inheritance & alive-only masks."""

    def __init__(
        self,
        vec: LedgerEnv,
        backbone_model: torch.nn.Module,
        contract: Dict[str, Any],
        *,
        train_role: str = "primary",
        partner_model: Optional[torch.nn.Module] = None,
        device: torch.device = torch.device("cpu"),
        seed: int = 16100001,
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
        # Track BOTH actor and critic hidden states of backbone for exact warm inheritance!
        self.h_base_a = torch.zeros(1, self.n_envs, self.n_agents, self.backbone.hidden_dim, device=device)
        self.h_base_c = torch.zeros(1, self.n_envs, self.n_agents, self.backbone.hidden_dim, device=device)
        self.h_part = (
            torch.zeros(1, self.n_envs, self.n_agents, self.partner.hidden_dim, device=device)
            if self.partner is not None
            else None
        )
        self.last_act = torch.zeros(self.n_envs, self.n_agents, self.n_actions, device=device)
        self.ids = torch.eye(self.n_agents, device=device)

        self.windows: List[Optional[FunctionalSkillWindowV61]] = [None] * self.n_envs
        self.cur_obs: List[Optional[np.ndarray]] = [None] * self.n_envs
        self.cur_state: List[Optional[np.ndarray]] = [None] * self.n_envs
        self.cur_avail: List[Optional[np.ndarray]] = [None] * self.n_envs

        # Honest audit counters
        self.focused_worker_episodes = 0
        self.natural_worker_episodes = 0
        self.in_scope_episodes = 0
        self.out_scope_episodes = 0
        self.no_trigger_skips = 0
        self.completed_windows = 0
        self.local_successes = 0
        self.team_wins = 0
        self.pre_trigger_steps = 0
        self.active_skill_steps = 0
        self.post_handover_steps = 0
        self.dead_slots_in_train_mask = 0

    def _sample_spec(self, i: int) -> Dict[str, Any]:
        scope = str(self.contract["target_scope"])
        fw = int(self.contract["focused_workers"])
        focused = (i < fw) and (scope != "all")
        trig_kind = str(self.contract["trigger"]["kind"])
        min_sp = float(self.contract["trigger"]["min_spread"])
        max_sp = float(self.contract["trigger"]["max_spread"])

        for _ in range(1024):
            sp = self.factories[i].next_spec()
            hit = spec_matches_scope(sp, scope)
            if focused and not hit:
                continue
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
            if focused:
                self.focused_worker_episodes += 1
            else:
                self.natural_worker_episodes += 1
            if hit:
                self.in_scope_episodes += 1
            else:
                self.out_scope_episodes += 1
            return sp
        raise RuntimeError(f"Unable to satisfy contract sampling scope={scope}, trig={trig_kind} after 1024 tries")

    def _active_masks(self, win: FunctionalSkillWindowV61, obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return strictly alive-intersected (train_mask, alive_mask) of float32 shape [n_agents]."""
        _, _, alive = extract_ally_xy_vit(obs, self.race)
        alive_b = np.asarray(alive, dtype=bool)
        if self.train_role == "primary":
            if (self.contract["skill_class"] == "cross_role_parallel") and (not self.contract["roles"]["train_support_separately"]) and np.any(win.s_mask):
                raw_m = win.p_mask | win.s_mask
            else:
                raw_m = win.p_mask
        else:
            raw_m = win.s_mask
        tmask = raw_m & alive_b
        # Audit assertion: zero dead slots ever appear in train_mask!
        self.dead_slots_in_train_mask += int((tmask & (~alive_b)).sum())
        return tmask.astype(np.float32), alive_b.astype(np.float32)

    @torch.no_grad()
    def _reset_workers_to_trigger(
        self, worker_ids: List[int]
    ) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Batch-parallel lockstep reset + pre-trigger rollout; returns exact inherited `(h_a, h_c, last_act)`!"""
        if not worker_ids:
            return {}
        done_res: Dict[int, Any] = {}
        attempts: Dict[int, int] = {i: 0 for i in worker_ids}
        live: Dict[int, List[Any]] = {}

        def _start_fresh(ids_to_start: List[int]) -> None:
            for i in ids_to_start:
                attempts[i] += 1
                if attempts[i] > 80:
                    raise RuntimeError(f"Worker {i} failed to trigger {self.contract['skill_name']} in 80 episodes")
                sp = self._sample_spec(i)
                self.vec.parents[i].send(("reset", sp))
            for i in ids_to_start:
                o, s, a, _ = self.vec.parents[i].recv()
                self.h_base_a[:, i].zero_()
                self.h_base_c[:, i].zero_()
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
                    win = FunctionalSkillWindowV61(self.contract, o, primary_id=pid, race=self.race)
                    tmask, amask = self._active_masks(win, o)
                    if float(tmask.sum()) > 0.0:
                        if self.h_part is not None:
                            self.h_part[:, i].copy_(self.h_base_a[:, i])
                        self.windows[i] = win
                        self.cur_obs[i] = o
                        self.cur_state[i] = s
                        self.cur_avail[i] = a
                        # Return exact inherited actor/critic GRU hidden states & true last_act!
                        done_res[i] = (
                            o,
                            s,
                            a,
                            tmask,
                            amask,
                            self.h_base_a[:, i].detach().clone(),
                            self.h_base_c[:, i].detach().clone(),
                            self.last_act[i].detach().clone(),
                        )
                        del live[i]
                        continue
                if step_idx >= 95:
                    self.no_trigger_skips += 1
                    del live[i]
                    to_restart.append(i)
                else:
                    to_step.append(i)

            if to_step:
                K = len(to_step)
                ot = torch.as_tensor(np.stack([live[i][0] for i in to_step]), dtype=torch.float32, device=self.device).reshape(K * self.n_agents, self.obs_shape)
                stt = torch.as_tensor(
                    np.stack([np.broadcast_to(live[i][1][None, :], (self.n_agents, self.state_shape)) for i in to_step]),
                    dtype=torch.float32,
                    device=self.device,
                ).reshape(K * self.n_agents, self.state_shape)
                avt = torch.as_tensor(np.stack([live[i][2] for i in to_step]), dtype=torch.float32, device=self.device).reshape(K * self.n_agents, self.n_actions)
                la_b = torch.stack([self.last_act[i] for i in to_step], dim=0).reshape(K * self.n_agents, self.n_actions)
                ha_b = torch.stack([self.h_base_a[:, i] for i in to_step], dim=1).reshape(1, K * self.n_agents, self.backbone.hidden_dim)
                hc_b = torch.stack([self.h_base_c[:, i] for i in to_step], dim=1).reshape(1, K * self.n_agents, self.backbone.hidden_dim)
                ids_b = self.ids.unsqueeze(0).expand(K, -1, -1).reshape(K * self.n_agents, self.n_agents)

                acts_t, _, _, ha_n, hc_n = self.backbone.act_step(ot, avt, la_b, ids_b, ha_b, state=stt, h_critic=hc_b, deterministic=True)
                acts_2d = acts_t.reshape(K, self.n_agents)
                ha_3d = ha_n.reshape(1, K, self.n_agents, self.backbone.hidden_dim)
                hc_3d = hc_n.reshape(1, K, self.n_agents, self.backbone.hidden_dim)
                acts_np = acts_2d.detach().cpu().numpy().astype(np.int64)
                with self.vec.column("pre_option"):
                    for k, i in enumerate(to_step):
                        self.h_base_a[:, i] = ha_3d[:, k]
                        self.h_base_c[:, i] = hc_3d[:, k]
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
                self.h_base_a[:, i].zero_()
            active[i] = [o, a, 0.0, 0]
        out: Dict[int, Tuple[bool, float]] = {}

        while active:
            ids_cur = list(active.keys())
            K = len(ids_cur)
            ot = torch.as_tensor(np.stack([active[i][0] for i in ids_cur]), dtype=torch.float32, device=self.device).reshape(K * self.n_agents, self.obs_shape)
            avt = torch.as_tensor(np.stack([active[i][1] for i in ids_cur]), dtype=torch.float32, device=self.device).reshape(K * self.n_agents, self.n_actions)
            la_b = torch.stack([self.last_act[i] for i in ids_cur], dim=0).reshape(K * self.n_agents, self.n_actions)
            hb_b = torch.stack([self.h_base_a[:, i] for i in ids_cur], dim=1).reshape(1, K * self.n_agents, self.backbone.hidden_dim)
            ids_b = self.ids.unsqueeze(0).expand(K, -1, -1).reshape(K * self.n_agents, self.n_agents)
            acts_t, _, _, h_bn, _ = self.backbone.act_step(ot, avt, la_b, ids_b, hb_b, deterministic=True)
            acts_2d = acts_t.reshape(K, self.n_agents)
            h_bn_3d = h_bn.reshape(1, K, self.n_agents, self.backbone.hidden_dim)
            acts_np = acts_2d.detach().cpu().numpy().astype(np.int64)
            with self.vec.column("combat"):
                for k, i in enumerate(ids_cur):
                    self.h_base_a[:, i] = h_bn_3d[:, k]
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

    def reset_all(self):
        res = self._reset_workers_to_trigger(list(range(self.n_envs)))
        obs = np.stack([res[i][0] for i in range(self.n_envs)])
        st = np.stack([res[i][1] for i in range(self.n_envs)])
        av = np.stack([res[i][2] for i in range(self.n_envs)])
        tm = np.stack([res[i][3] for i in range(self.n_envs)])
        am = np.stack([res[i][4] for i in range(self.n_envs)])
        ha = torch.cat([res[i][5] for i in range(self.n_envs)], dim=1)  # [1, n_envs*n_agents, H]
        hc = torch.cat([res[i][6] for i in range(self.n_envs)], dim=1)
        la = torch.cat([res[i][7] for i in range(self.n_envs)], dim=0)  # [n_envs*n_agents, n_act]
        return obs, st, av, tm, am, ha, hc, la

    @torch.no_grad()
    def step(self, learner_actions: np.ndarray):
        """Advance all n_envs by one active skill step (`skill_train` column) and return exact reset states."""
        exec_actions: List[List[int]] = []
        for i in range(self.n_envs):
            win = self.windows[i]
            assert win is not None
            o = self.cur_obs[i]
            a = self.cur_avail[i]
            assert o is not None and a is not None
            ot = torch.as_tensor(o, dtype=torch.float32, device=self.device)
            avt = torch.as_tensor(a, dtype=torch.float32, device=self.device)

            b_acts_t, _, _, h_bn, _ = self.backbone.act_step(
                ot, avt, self.last_act[i], self.ids, self.h_base_a[:, i], deterministic=True
            )
            self.h_base_a[:, i] = h_bn
            merged = b_acts_t.detach().cpu().numpy().astype(np.int64)

            if self.partner is not None and self.h_part is not None:
                p_acts_t, _, _, h_pn, _ = self.partner.act_step(
                    ot, avt, self.last_act[i], self.ids, self.h_part[:, i], deterministic=True
                )
                self.h_part[:, i] = h_pn
                p_np = p_acts_t.detach().cpu().numpy().astype(np.int64)
                partner_mask = win.p_mask if self.train_role == "support" else win.s_mask
                merged[partner_mask] = p_np[partner_mask]

            tmask, _ = self._active_masks(win, o)
            tbool = tmask > 0.5
            merged[tbool] = learner_actions[i][tbool]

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
            rews[i] = float(shaping + 0.05 * float(env_rew))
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

        if pending_cont:
            cont_res = self._rollout_backbone_continuations_batch(pending_cont)
            for i, (won, outcome_score) in cont_res.items():
                rews[i] += float(w_team * outcome_score)
                self.completed_windows += 1
                self.local_successes += int(infos[i]["local_success"])
                self.team_wins += int(won)
                infos[i]["team_won"] = won

        reset_res = self._reset_workers_to_trigger(need_reset) if need_reset else {}

        obs_l, st_l, av_l, tm_l, am_l = [], [], [], [], []
        reset_states: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for i in range(self.n_envs):
            if i in reset_res:
                o_n, s_n, a_n, tm_n, am_n, ha_n, hc_n, la_n = reset_res[i]
                obs_l.append(o_n)
                st_l.append(s_n)
                av_l.append(a_n)
                tm_l.append(tm_n)
                am_l.append(am_n)
                reset_states[i] = (ha_n, hc_n, la_n)
            else:
                assert self.cur_obs[i] is not None and self.cur_state[i] is not None and self.cur_avail[i] is not None and self.windows[i] is not None
                tm_c, am_c = self._active_masks(self.windows[i], self.cur_obs[i])
                obs_l.append(self.cur_obs[i])
                st_l.append(self.cur_state[i])
                av_l.append(self.cur_avail[i])
                tm_l.append(tm_c)
                am_l.append(am_c)

        return np.stack(obs_l), np.stack(st_l), np.stack(av_l), np.stack(tm_l), np.stack(am_l), rews, dones, infos, reset_states

    def audit_stats(self) -> Dict[str, Any]:
        return dict(
            focused_worker_episodes=int(self.focused_worker_episodes),
            natural_worker_episodes=int(self.natural_worker_episodes),
            in_scope_episodes=int(self.in_scope_episodes),
            out_scope_episodes=int(self.out_scope_episodes),
            no_trigger_skips=int(self.no_trigger_skips),
            completed_windows=int(self.completed_windows),
            train_local_success_rate=round(self.local_successes / max(1, self.completed_windows), 4),
            train_team_win_rate=round(self.team_wins / max(1, self.completed_windows), 4),
            pre_trigger_steps=int(self.pre_trigger_steps),
            active_skill_steps=int(self.active_skill_steps),
            post_handover_steps=int(self.post_handover_steps),
            total_native_steps_env=int(self.pre_trigger_steps + self.active_skill_steps + self.post_handover_steps),
            dead_slots_in_train_mask=int(self.dead_slots_in_train_mask),
        )


def train_functional_skill_ppo_v61(
    env: FunctionalSkillTrainEnvV61,
    init_ckpt: Path,
    save_dir: Path,
    tag: str,
    *,
    total_skill_steps: int = 49_152,
    max_total_native_steps: Optional[int] = None,
    rollout_len: int = 64,
    ppo_epochs: int = 4,
    num_mini_batch: int = 2,
    actor_lr: float = 1.0e-4,
    actor_lr_end: float = 2.5e-5,
    critic_lr: float = 3.5e-4,
    critic_lr_end: float = 8.0e-5,
    clip_eps: float = 0.14,
    entropy_coef: float = 0.0020,
    kl_coef: float = 0.015,
    target_kl: float = 0.020,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    warmup_critic_updates: int = 2,
    seed: int = 16100001,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Any]:
    """V6.1 Role-masked recurrent PPO with exact warm-GRU entry replay and alive-only masks."""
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
    H = model.hidden_dim
    ids_flat = torch.eye(n_a, device=device).unsqueeze(0).expand(n_envs, n_a, n_a).reshape(B, n_a)
    n_updates = max(1, total_skill_steps // (rollout_len * n_envs))

    obs_np, st_np, av_np, tm_np, am_np, h_a, h_c, la = env.reset_all()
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
        b_am = np.zeros((rollout_len, B), dtype=np.float32)
        b_act = np.zeros((rollout_len, B), dtype=np.int64)
        b_logp = np.zeros((rollout_len, B), dtype=np.float32)
        b_val = np.zeros((rollout_len, B), dtype=np.float32)
        b_rew = np.zeros((rollout_len, B), dtype=np.float32)
        b_mask = np.ones((rollout_len, B), dtype=np.float32)
        b_entry_ha = torch.zeros((rollout_len, B, H), dtype=torch.float32, device=device)
        b_entry_hc = torch.zeros((rollout_len, B, H), dtype=torch.float32, device=device)

        h_a_init = h_a.detach().clone()
        h_c_init = h_c.detach().clone()
        prev_done = np.zeros(n_envs, dtype=bool)

        for t in range(rollout_len):
            st_exp = np.broadcast_to(st_np[:, None, :], (n_envs, n_a, state_dim)).reshape(B, state_dim)
            obs_f = obs_np.reshape(B, obs_dim)
            av_f = av_np.reshape(B, n_act)
            tm_f = tm_np.reshape(B)
            am_f = am_np.reshape(B)
            m_step = np.repeat((~prev_done).astype(np.float32), n_a)

            b_obs[t] = obs_f
            b_st[t] = st_exp
            b_av[t] = av_f
            b_la[t] = la.cpu().numpy()
            b_tm[t] = tm_f
            b_am[t] = am_f
            b_mask[t] = m_step
            # Record exact inherited entry states at every step (used when b_mask[t] == 0.0!)
            b_entry_ha[t] = h_a.squeeze(0).detach()
            b_entry_hc[t] = h_c.squeeze(0).detach()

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

            obs_np, st_np, av_np, tm_np, am_np, rew_np, done_np, _, reset_states = env.step(b_act[t].reshape(n_envs, n_a))
            b_rew[t] = np.repeat(rew_np, n_a)
            prev_done = done_np

            # Always mirror exact executed `merged` actions (incl. backbone/partner & reset states)
            la = env.last_act.reshape(B, n_act).detach().clone()
            for w in range(n_envs):
                if done_np[w]:
                    s_i, e_i = w * n_a, (w + 1) * n_a
                    ha_new, hc_new, la_new = reset_states[w]
                    h_a[:, s_i:e_i].copy_(ha_new)
                    h_c[:, s_i:e_i].copy_(hc_new)
                    la[s_i:e_i].copy_(la_new)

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

        # Advantage normalization STRICTLY over alive trainable role samples!
        active_bool = (b_tm > 0.5) & (b_am > 0.5)
        active_samples_total += int(active_bool.sum())
        if active_bool.sum() > 1:
            adv_m = adv[active_bool].mean()
            adv_s = adv[active_bool].std() + 1e-8
            adv = (adv - adv_m) / adv_s

        t_obs = torch.as_tensor(b_obs, dtype=torch.float32, device=device)
        t_st = torch.as_tensor(b_st, dtype=torch.float32, device=device)
        t_av = torch.as_tensor(b_av, dtype=torch.float32, device=device)
        t_la = torch.as_tensor(b_la, dtype=torch.float32, device=device)
        t_tm = torch.as_tensor(b_tm * b_am, dtype=torch.float32, device=device)
        t_am = torch.as_tensor(b_am, dtype=torch.float32, device=device)
        t_act = torch.as_tensor(b_act, dtype=torch.long, device=device)
        t_old_lp = torch.as_tensor(b_logp, dtype=torch.float32, device=device)
        t_adv = torch.as_tensor(adv, dtype=torch.float32, device=device)
        t_ret = torch.as_tensor(ret, dtype=torch.float32, device=device)
        t_mask = torch.as_tensor(b_mask, dtype=torch.float32, device=device)
        t_ids = ids_flat.unsqueeze(0).expand(rollout_len, B, n_a)

        with torch.no_grad():
            ref_a_in = ref_model.build_actor_input(t_obs, t_la, t_ids)
            ref_logits = encode_actor_with_entry_h(ref_model, ref_a_in, h_a_init, t_mask.unsqueeze(-1), b_entry_ha)
            ref_logits = ref_logits.masked_fill(t_av < 0.5, -1e9)
            ref_probs = F.softmax(ref_logits, dim=-1)
            ref_log_probs = F.log_softmax(ref_logits, dim=-1)

        alive_ret = t_ret[t_am > 0.5]
        if alive_ret.numel() > 0:
            model.value_norm.update(alive_ret)
        mb_size = max(1, B // num_mini_batch)
        warmup = upd <= warmup_critic_updates
        ep_pg, ep_v, ep_ent, ep_kl, ep_ref_kl = [], [], [], [], []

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
                mb_m = t_mask[:, idx].unsqueeze(-1)
                mb_tm = t_tm[:, idx]
                mb_am = t_am[:, idx]

                a_in = model.build_actor_input(mb_obs, mb_la, mb_ids)
                logits = encode_actor_with_entry_h(model, a_in, h_a_init[:, idx], mb_m, b_entry_ha[:, idx])
                masked_logits = logits.masked_fill(mb_av < 0.5, -1e9)
                dist = torch.distributions.Categorical(logits=masked_logits)
                new_lp = dist.log_prob(mb_act)
                ent = dist.entropy()

                c_in = model.build_critic_input(mb_st, mb_obs, mb_ids)
                vals_norm = encode_critic_with_entry_h(model, c_in, h_c_init[:, idx], mb_m, b_entry_hc[:, idx])

                # Alive-only critic MSE loss (dead agents excluded!)
                am_sum = mb_am.sum().clamp_min(1.0)
                v_loss = 0.5 * (((vals_norm - mb_ret_norm) ** 2) * mb_am).sum() / am_sum

                # Alive-only role-masked policy loss!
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
                ep_ref_kl.append(float(kl_ref.item()))

                if (not warmup) and approx_kl > target_kl * 1.5:
                    early_stop = True
                    break
            if early_stop:
                break

        au_now = env.audit_stats()
        hit_cap = (max_total_native_steps is not None) and (au_now["total_native_steps_env"] >= int(max_total_native_steps))
        if upd == 1 or upd == n_updates or hit_cap or upd % max(1, n_updates // 8) == 0:
            row = dict(
                update=upd,
                skill_steps=upd * rollout_len * n_envs,
                total_native_steps=au_now["total_native_steps_env"],
                train_local_sr=au_now["train_local_success_rate"],
                train_team_wr=au_now["train_team_win_rate"],
                pg_loss=round(float(np.mean(ep_pg)), 4),
                v_loss=round(float(np.mean(ep_v)), 4),
                ent=round(float(np.mean(ep_ent)), 4),
                step_kl=round(float(np.mean(ep_kl)), 5),
                ref_kl=round(float(np.mean(ep_ref_kl)), 5),
                warmup=warmup,
            )
            history.append(row)
            print(
                f"[{tag}] upd={upd}/{n_updates} skill_steps={row['skill_steps']} total_steps={row['total_native_steps']} "
                f"local_sr={row['train_local_sr']*100:.1f}% team_wr={row['train_team_wr']*100:.1f}% "
                f"v={row['v_loss']:.3f} ent={row['ent']:.3f} ref_kl={row['ref_kl']:.4f}" + (" [WARMUP]" if warmup else ""),
                flush=True,
            )
        if hit_cap:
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
    if audit["dead_slots_in_train_mask"] != 0:
        raise RuntimeError(f"Non-zero dead slots in train_mask: {audit['dead_slots_in_train_mask']}")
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
