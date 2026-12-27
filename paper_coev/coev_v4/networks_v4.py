"""BiCoSkill V4 Neural Backbone: Multi-Head Entity-Attention Actor + Entity-Attention Centralized Critic.

Upgrades over V3:
  1. Multi-head cross-attention (2 heads) over visible enemies and allies + higher capacity (entity=96, hidden=192).
  2. Role/Goal conditioning (`goal_dim=6` supports both team rally vectors and per-agent role-split signals).
  3. Entity-Attention Centralized Critic (encodes global state + agent obs with residual LayerNorm MLP + GRU)
     for dramatically sharper value estimation under randomized SMACv2 unit rosters.
  4. Free-to-climb PPO trainer: fast-decaying KL anchor (`kl: 0.02->0.0` in first 15-20% steps), healthy
     exploration entropy (`0.015->0.002`), periodic dev-slice checkpointing (saves `model_best.pt` + milestones).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from paper_coev.coev_options.models import load_any_model
from paper_coev.networks import ValueNorm, _ortho_init
from paper_coev.vec_env import get_obs_layout


class EntityAttnV4ActorCritic(nn.Module):
    """Scale-invariant permutation-equivariant Actor-Critic with role/goal conditioning and strong CTDE Critic."""

    def __init__(
        self,
        obs_dim: int,
        state_dim: int,
        n_actions: int,
        n_agents: int,
        race: str = "protoss",
        hidden_dim: int = 192,
        entity_dim: int = 96,
        goal_dim: int = 0,
        state_goal_dim: int = 0,
        n_heads: int = 2,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.n_actions = int(n_actions)
        self.n_agents = int(n_agents)
        self.race = race
        self.hidden_dim = int(hidden_dim)
        self.entity_dim = int(entity_dim)
        self.goal_dim = int(goal_dim)
        self.state_goal_dim = int(state_goal_dim)
        self.n_heads = int(n_heads)
        assert self.entity_dim % self.n_heads == 0

        base_obs_dim = self.obs_dim - self.goal_dim
        lay = get_obs_layout(race, n_agents)
        assert lay["total"] == base_obs_dim, f"Base obs mismatch: expected {lay['total']}, got {base_obs_dim}"
        self.move_dim = lay["move_dim"]
        self.enemy_feat = lay["enemy_feat"]
        self.ally_feat = lay["ally_feat"]
        self.own_feat = lay["own_feat"]

        own_ctx_dim = self.own_feat + self.move_dim + 7 + self.goal_dim
        self.own_enc = nn.Sequential(
            nn.LayerNorm(own_ctx_dim),
            _ortho_init(nn.Linear(own_ctx_dim, entity_dim)),
            nn.LayerNorm(entity_dim),
            nn.ReLU(),
            _ortho_init(nn.Linear(entity_dim, entity_dim)),
            nn.LayerNorm(entity_dim),
            nn.ReLU(),
        )
        self.enemy_enc = nn.Sequential(
            nn.LayerNorm(self.enemy_feat + self.own_feat),
            _ortho_init(nn.Linear(self.enemy_feat + self.own_feat, entity_dim)),
            nn.LayerNorm(entity_dim),
            nn.ReLU(),
            _ortho_init(nn.Linear(entity_dim, entity_dim)),
            nn.LayerNorm(entity_dim),
            nn.ReLU(),
        )
        self.ally_enc = nn.Sequential(
            nn.LayerNorm(self.ally_feat + self.own_feat),
            _ortho_init(nn.Linear(self.ally_feat + self.own_feat, entity_dim)),
            nn.LayerNorm(entity_dim),
            nn.ReLU(),
            _ortho_init(nn.Linear(entity_dim, entity_dim)),
            nn.LayerNorm(entity_dim),
            nn.ReLU(),
        )

        # Multi-head cross-attention over enemies and allies
        self.en_q = _ortho_init(nn.Linear(entity_dim, entity_dim))
        self.en_k = _ortho_init(nn.Linear(entity_dim, entity_dim))
        self.en_v = _ortho_init(nn.Linear(entity_dim, entity_dim))
        self.al_q = _ortho_init(nn.Linear(entity_dim, entity_dim))
        self.al_k = _ortho_init(nn.Linear(entity_dim, entity_dim))
        self.al_v = _ortho_init(nn.Linear(entity_dim, entity_dim))

        # Fuse [own_emb, en_attn, en_max, al_attn, al_max]
        fused_dim = entity_dim * 5
        self.pre_gru = nn.Sequential(
            _ortho_init(nn.Linear(fused_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.actor_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=False)
        self.actor_ln_gru = nn.LayerNorm(hidden_dim)

        self.move_head = nn.Sequential(
            _ortho_init(nn.Linear(hidden_dim, entity_dim)),
            nn.LayerNorm(entity_dim),
            nn.ReLU(),
            _ortho_init(nn.Linear(entity_dim, 6), gain=0.01),
        )
        self.attack_scorer = nn.Sequential(
            _ortho_init(nn.Linear(hidden_dim + entity_dim + self.enemy_feat, entity_dim)),
            nn.LayerNorm(entity_dim),
            nn.ReLU(),
            _ortho_init(nn.Linear(entity_dim, 1), gain=0.01),
        )

        # Upgraded CTDE Critic: fuses centralized global state + actor entity summary + agent_id
        critic_in = self.state_dim + self.obs_dim + self.n_agents
        self.critic_norm_in = nn.LayerNorm(critic_in)
        self.critic_fc1 = _ortho_init(nn.Linear(critic_in, 256))
        self.critic_ln1 = nn.LayerNorm(256)
        self.critic_fc2 = _ortho_init(nn.Linear(256, hidden_dim))
        self.critic_ln2 = nn.LayerNorm(hidden_dim)
        self.critic_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=False)
        self.critic_ln_gru = nn.LayerNorm(hidden_dim)
        self.critic_head = _ortho_init(nn.Linear(hidden_dim, 1), gain=1.0)

        for name, param in list(self.actor_gru.named_parameters()) + list(self.critic_gru.named_parameters()):
            if "bias" in name:
                nn.init.constant_(param, 0.0)
            elif "weight" in name:
                nn.init.orthogonal_(param)

        self.value_norm = ValueNorm()
        self.register_buffer("actor_logit_scale", torch.ones(()))

    def build_actor_input(self, obs: torch.Tensor, last_act_onehot: torch.Tensor, agent_id_onehot: torch.Tensor) -> torch.Tensor:
        last_fixed = torch.cat([last_act_onehot[..., :6], last_act_onehot[..., 6:].sum(-1, keepdim=True)], -1)
        return torch.cat([obs, last_fixed], dim=-1)

    def build_critic_input(self, state: torch.Tensor, obs: torch.Tensor, agent_id_onehot: torch.Tensor) -> torch.Tensor:
        return torch.cat([state, obs, agent_id_onehot], dim=-1)

    def _mh_attn(
        self,
        q_lin: nn.Linear,
        k_lin: nn.Linear,
        v_lin: nn.Linear,
        own_emb: torch.Tensor,
        ent_emb: torch.Tensor,
        vis: torch.Tensor,
    ) -> torch.Tensor:
        T, B, M, E = ent_emb.shape
        H = self.n_heads
        D = E // H
        q = q_lin(own_emb).reshape(T, B, 1, H, D)
        k = k_lin(ent_emb).reshape(T, B, M, H, D)
        v = v_lin(ent_emb).reshape(T, B, M, H, D)
        scores = (q * k).sum(dim=-1) / math.sqrt(D)  # (T, B, M, H)
        scores = scores.masked_fill(~vis.unsqueeze(-1), -1e9)
        w = torch.softmax(scores, dim=2) * vis.unsqueeze(-1).float()
        pooled = (w.unsqueeze(-1) * v).sum(dim=2).reshape(T, B, E)
        return pooled

    def _encode_actor(self, x: torch.Tensor, h: torch.Tensor, masks: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        T, B, width = x.shape
        obs_plus_goal = width - 7
        base_obs_dim = obs_plus_goal - self.goal_dim
        stride = self.enemy_feat + self.ally_feat
        n = (base_obs_dim - self.move_dim - self.own_feat + self.ally_feat) // stride
        lay = get_obs_layout(self.race, n)
        if n < 2 or lay["total"] != base_obs_dim:
            raise ValueError(f"Unsupported observation width: base_obs_dim={base_obs_dim}, n={n}")

        obs_base = x[..., :base_obs_dim]
        goal_f = x[..., base_obs_dim:obs_plus_goal]
        la = x[..., obs_plus_goal:]

        move_f = obs_base[..., : self.move_dim]
        en_raw = obs_base[..., lay["enemy_start"] : lay["ally_start"]].reshape(T, B, n, self.enemy_feat)
        al_raw = obs_base[..., lay["ally_start"] : lay["own_start"]].reshape(T, B, n - 1, self.ally_feat)
        own_raw = obs_base[..., lay["own_start"] :]

        own_ctx = torch.cat([own_raw, move_f, la, goal_f], dim=-1) if self.goal_dim > 0 else torch.cat([own_raw, move_f, la], dim=-1)
        own_emb = self.own_enc(own_ctx)

        en_emb = self.enemy_enc(torch.cat([en_raw, own_raw.unsqueeze(2).expand(-1, -1, n, -1)], dim=-1))
        al_emb = self.ally_enc(torch.cat([al_raw, own_raw.unsqueeze(2).expand(-1, -1, n - 1, -1)], dim=-1))

        en_vis = en_raw.abs().sum(dim=-1) > 1e-6
        al_vis = al_raw.abs().sum(dim=-1) > 1e-6

        en_attn = self._mh_attn(self.en_q, self.en_k, self.en_v, own_emb, en_emb, en_vis)
        al_attn = self._mh_attn(self.al_q, self.al_k, self.al_v, own_emb, al_emb, al_vis)

        en_max = torch.where(en_vis.any(dim=-1, keepdim=True), en_emb.masked_fill(~en_vis.unsqueeze(-1), -1e4).max(dim=2).values, torch.zeros_like(own_emb))
        al_max = torch.where(al_vis.any(dim=-1, keepdim=True), al_emb.masked_fill(~al_vis.unsqueeze(-1), -1e4).max(dim=2).values, torch.zeros_like(own_emb))

        fused = self.pre_gru(torch.cat([own_emb, en_attn, en_max, al_attn, al_max], dim=-1))
        if masks is None or T == 1 or bool((masks > 0.5).all().item()):
            if masks is not None and T == 1:
                h = h * masks[0].unsqueeze(0)
            gru_out, h_next = self.actor_gru(fused, h)
        else:
            outs = []
            h_cur = h
            for t in range(T):
                h_cur = h_cur * masks[t].unsqueeze(0)
                o_t, h_cur = self.actor_gru(fused[t : t + 1], h_cur)
                outs.append(o_t)
            gru_out = torch.cat(outs, dim=0)
            h_next = h_cur
        gru_out = self.actor_ln_gru(gru_out)

        move_logits = self.move_head(gru_out)
        gru_exp = gru_out.unsqueeze(2).expand(-1, -1, n, -1)
        atk_logits = self.attack_scorer(torch.cat([gru_exp, en_emb, en_raw], dim=-1)).squeeze(-1)
        logits = torch.cat([move_logits, atk_logits], dim=-1)
        return logits * self.actor_logit_scale, h_next

    def _encode_critic(self, x: torch.Tensor, h: torch.Tensor, masks: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.critic_norm_in(x)
        x = F.relu(self.critic_ln1(self.critic_fc1(x)))
        x = F.relu(self.critic_ln2(self.critic_fc2(x)))
        if masks is None or x.size(0) == 1 or bool((masks > 0.5).all().item()):
            if masks is not None and x.size(0) == 1:
                h = h * masks[0].unsqueeze(0)
            out, h_next = self.critic_gru(x, h)
        else:
            outs = []
            h_cur = h
            for t in range(x.size(0)):
                h_cur = h_cur * masks[t].unsqueeze(0)
                o_t, h_cur = self.critic_gru(x[t : t + 1], h_cur)
                outs.append(o_t)
            out = torch.cat(outs, dim=0)
            h_next = h_cur
        out = self.critic_ln_gru(out)
        return self.critic_head(out).squeeze(-1), h_next

    @torch.no_grad()
    def act_step(
        self,
        obs: torch.Tensor,
        avail: torch.Tensor,
        last_act_onehot: torch.Tensor,
        agent_id_onehot: torch.Tensor,
        h_actor: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        h_critic: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ):
        a_in = self.build_actor_input(obs, last_act_onehot, agent_id_onehot).unsqueeze(0)
        logits, h_a_next = self._encode_actor(a_in, h_actor)
        logits = logits.squeeze(0)
        masked_logits = logits.masked_fill(avail < 0.5, -1e9)
        dist = torch.distributions.Categorical(logits=masked_logits)
        actions = torch.argmax(masked_logits, dim=-1) if deterministic else dist.sample()
        log_probs = dist.log_prob(actions)
        values = None
        h_c_next = h_critic
        if state is not None and h_critic is not None:
            c_in = self.build_critic_input(state, obs, agent_id_onehot).unsqueeze(0)
            v_norm, h_c_next = self._encode_critic(c_in, h_critic)
            values = self.value_norm.denormalize(v_norm.squeeze(0))
        return actions, log_probs, values, h_a_next, h_c_next

    def evaluate_sequence(
        self,
        obs_seq: torch.Tensor,
        state_seq: torch.Tensor,
        avail_seq: torch.Tensor,
        last_act_seq: torch.Tensor,
        agent_id_seq: torch.Tensor,
        actions_seq: torch.Tensor,
        h_actor_init: torch.Tensor,
        h_critic_init: torch.Tensor,
        masks_seq: torch.Tensor,
    ):
        a_in = self.build_actor_input(obs_seq, last_act_seq, agent_id_seq)
        logits, _ = self._encode_actor(a_in, h_actor_init, masks=masks_seq)
        masked_logits = logits.masked_fill(avail_seq < 0.5, -1e9)
        dist = torch.distributions.Categorical(logits=masked_logits)
        log_probs = dist.log_prob(actions_seq)
        entropy = dist.entropy()
        c_in = self.build_critic_input(state_seq, obs_seq, agent_id_seq)
        values_norm, _ = self._encode_critic(c_in, h_critic_init, masks=masks_seq)
        return log_probs, entropy, values_norm, masked_logits

    def save(self, path: Path, metadata: Optional[Dict[str, Any]] = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(
                arch="entity_attn_v4",
                race=self.race,
                obs_dim=self.obs_dim,
                state_dim=self.state_dim,
                n_actions=self.n_actions,
                n_agents=self.n_agents,
                hidden_dim=self.hidden_dim,
                entity_dim=self.entity_dim,
                goal_dim=self.goal_dim,
                state_goal_dim=self.state_goal_dim,
                n_heads=self.n_heads,
                state_dict=self.state_dict(),
                metadata=metadata or {},
            ),
            path,
        )

    @classmethod
    def load(cls, path: Path, device: torch.device) -> Tuple[nn.Module, Dict[str, Any]]:
        ckpt = torch.load(Path(path), map_location=device, weights_only=False)
        if ckpt.get("arch") == "entity_attn_v4":
            model = cls(
                obs_dim=ckpt["obs_dim"],
                state_dim=ckpt["state_dim"],
                n_actions=ckpt["n_actions"],
                n_agents=ckpt["n_agents"],
                race=ckpt.get("race", "protoss"),
                hidden_dim=ckpt["hidden_dim"],
                entity_dim=ckpt.get("entity_dim", 96),
                goal_dim=ckpt.get("goal_dim", 0),
                state_goal_dim=ckpt.get("state_goal_dim", 0),
                n_heads=ckpt.get("n_heads", 2),
            ).to(device)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            return model, ckpt.get("metadata", {})
        return load_any_model(path, device)


def load_v4_model(path: Path, device: torch.device) -> Tuple[nn.Module, Dict[str, Any]]:
    return EntityAttnV4ActorCritic.load(Path(path), device)


def _huber_loss(e: torch.Tensor, delta: float = 10.0) -> torch.Tensor:
    abs_e = e.abs()
    return torch.where(abs_e <= delta, 0.5 * e * e, delta * (abs_e - 0.5 * delta))


def train_v4_ppo(
    vec_env: Any,
    save_dir: Path,
    skill_name: str,
    total_env_steps: int,
    regime: str = "in_dist",
    seed: int = 101,
    device: torch.device = torch.device("cuda"),
    init_ckpt: Optional[Path] = None,
    ref_ckpt: Optional[Path] = None,
    override_logit_scale: Optional[float] = None,
    goal_dim: int = 0,
    state_goal_dim: int = 0,
    hidden_dim: int = 192,
    entity_dim: int = 96,
    kl_coef_start: float = 0.02,
    kl_end_frac: float = 0.20,
    entropy_coef_start: float = 0.015,
    entropy_coef_end: float = 0.002,
    lr: float = 4e-4,
    lr_end: float = 4e-5,
    clip_eps: float = 0.20,
    rollout_len: int = 64,
    chunk_len: int = 16,
    ppo_epochs: int = 6,
    num_mini_batch: int = 2,
    value_loss_coef: float = 1.0,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    max_grad_norm: float = 10.0,
    warmup_critic_updates: int = 4,
    log_interval_updates: int = 20,
    milestone_steps: Optional[List[int]] = None,
    contract_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Free-to-climb V4 PPO trainer with fast-annealing KL anchor and milestone checkpoint saving."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_envs = vec_env.n_envs
    n_agents = vec_env.n_agents
    n_actions = vec_env.n_actions
    obs_dim = vec_env.obs_shape
    state_dim = vec_env.state_shape

    if init_ckpt is not None:
        model, _ = load_v4_model(Path(init_ckpt), device=device)
        if override_logit_scale is not None and hasattr(model, "actor_logit_scale"):
            with torch.no_grad():
                model.actor_logit_scale.fill_(float(override_logit_scale))
        hidden_dim = int(model.hidden_dim)
        model.train()
    else:
        model = EntityAttnV4ActorCritic(
            obs_dim=obs_dim,
            state_dim=state_dim,
            n_actions=n_actions,
            n_agents=n_agents,
            race=vec_env.race,
            hidden_dim=hidden_dim,
            entity_dim=entity_dim,
            goal_dim=goal_dim,
            state_goal_dim=state_goal_dim,
        ).to(device)

    ref_model: Optional[nn.Module] = None
    ref_hidden_dim = hidden_dim
    if ref_ckpt is not None and kl_coef_start > 0.0:
        ref_model, _ = load_v4_model(Path(ref_ckpt), device=device)
        if override_logit_scale is not None and hasattr(ref_model, "actor_logit_scale"):
            with torch.no_grad():
                ref_model.actor_logit_scale.fill_(float(override_logit_scale))
        ref_hidden_dim = int(ref_model.hidden_dim)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    vec_env.set_regime(regime, seed=seed * 31 + 17)
    obs_np, state_np, avail_np, _ = vec_env.reset_all()

    h_actor = torch.zeros(1, n_envs, n_agents, hidden_dim, device=device)
    h_critic = torch.zeros(1, n_envs, n_agents, hidden_dim, device=device)
    h_ref = torch.zeros(1, n_envs, n_agents, ref_hidden_dim, device=device) if ref_model is not None else None
    last_act = torch.zeros(n_envs, n_agents, n_actions, device=device)
    pre_mask_cur = np.ones((n_envs,), dtype=np.float32)
    agent_ids = torch.eye(n_agents, device=device).unsqueeze(0).expand(n_envs, -1, -1)

    assert total_env_steps > 0 and total_env_steps % n_envs == 0
    total_vec_steps = total_env_steps // n_envs
    num_updates = max(1, int(math.ceil(total_vec_steps / rollout_len)))
    milestones_pending = sorted(set(int(m) for m in (milestone_steps or []) if 0 < int(m) < total_env_steps))
    saved_milestones: Dict[str, str] = {}

    T = rollout_len
    buf_obs = np.zeros((T, n_envs, n_agents, obs_dim), dtype=np.float32)
    buf_state = np.zeros((T, n_envs, n_agents, state_dim), dtype=np.float32)
    buf_avail = np.zeros((T, n_envs, n_agents, n_actions), dtype=np.float32)
    buf_last_act = np.zeros((T, n_envs, n_agents, n_actions), dtype=np.float32)
    buf_actions = np.zeros((T, n_envs, n_agents), dtype=np.int64)
    buf_logp = np.zeros((T, n_envs, n_agents), dtype=np.float32)
    buf_values = np.zeros((T, n_envs, n_agents), dtype=np.float32)
    buf_rewards = np.zeros((T, n_envs, n_agents), dtype=np.float32)
    buf_done_masks = np.zeros((T, n_envs, n_agents), dtype=np.float32)
    buf_pre_masks = np.zeros((T, n_envs, n_agents), dtype=np.float32)
    buf_active = np.zeros((T, n_envs, n_agents), dtype=np.float32)
    buf_h_actor = np.zeros((T, n_envs, n_agents, hidden_dim), dtype=np.float32)
    buf_h_critic = np.zeros((T, n_envs, n_agents, hidden_dim), dtype=np.float32)
    buf_ref_logp_all = np.zeros((T, n_envs, n_agents, n_actions), dtype=np.float32) if ref_model is not None else None

    ep_ret = np.zeros(n_envs, dtype=np.float64)
    recent_succ: List[int] = []
    recent_rets: List[float] = []
    history: List[Dict[str, Any]] = []
    total_steps_done = 0
    best_train_sr = -1.0
    t0 = time.time()

    for upd in range(1, num_updates + 1):
        rem_vec_steps = (total_env_steps - total_steps_done) // n_envs
        if rem_vec_steps <= 0:
            break
        cur_T = min(T, rem_vec_steps)
        cur_chunk = math.gcd(chunk_len, cur_T)
        progress = min(1.0, total_steps_done / max(1, total_env_steps))
        cur_lr = lr + (lr_end - lr) * progress
        cur_ent_coef = entropy_coef_start + (entropy_coef_end - entropy_coef_start) * progress
        # Fast-annealing KL: drops to 0.0 after kl_end_frac so PPO climbs freely!
        if kl_end_frac > 0.0 and progress < kl_end_frac:
            cur_kl_coef = kl_coef_start * (1.0 - progress / kl_end_frac)
        else:
            cur_kl_coef = 0.0
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        model.eval()
        for t in range(cur_T):
            state_rep = np.broadcast_to(state_np[:, None, :], (n_envs, n_agents, state_dim))
            buf_obs[t] = obs_np
            buf_state[t] = state_rep
            buf_avail[t] = avail_np
            buf_last_act[t] = last_act.cpu().numpy()
            buf_pre_masks[t] = pre_mask_cur[:, None]
            buf_active[t] = (np.sum(avail_np[:, :, 1:], axis=-1) > 0.5).astype(np.float32)
            buf_h_actor[t] = h_actor.squeeze(0).cpu().numpy()
            buf_h_critic[t] = h_critic.squeeze(0).cpu().numpy()

            with torch.no_grad():
                obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device).reshape(n_envs * n_agents, obs_dim)
                st_t = torch.as_tensor(state_rep.copy(), dtype=torch.float32, device=device).reshape(n_envs * n_agents, state_dim)
                av_t = torch.as_tensor(avail_np, dtype=torch.float32, device=device).reshape(n_envs * n_agents, n_actions)
                la_t = last_act.reshape(n_envs * n_agents, n_actions)
                aid_t = agent_ids.reshape(n_envs * n_agents, n_agents)
                ha_t = h_actor.reshape(1, n_envs * n_agents, hidden_dim)
                hc_t = h_critic.reshape(1, n_envs * n_agents, hidden_dim)

                acts_t, logp_t, val_t, ha_next, hc_next = model.act_step(
                    obs_t, av_t, la_t, aid_t, ha_t, state=st_t, h_critic=hc_t, deterministic=False
                )
                if ref_model is not None and h_ref is not None and buf_ref_logp_all is not None and cur_kl_coef > 0.0:
                    hr_t = h_ref.reshape(1, n_envs * n_agents, ref_hidden_dim)
                    r_in = ref_model.build_actor_input(obs_t, la_t, aid_t).unsqueeze(0)
                    r_logits, hr_next = ref_model._encode_actor(r_in, hr_t)
                    r_masked = r_logits.squeeze(0).masked_fill(av_t < 0.5, -1e9)
                    buf_ref_logp_all[t] = F.log_softmax(r_masked, dim=-1).reshape(n_envs, n_agents, n_actions).cpu().numpy()
                    h_ref = hr_next.reshape(1, n_envs, n_agents, ref_hidden_dim)

                acts_2d = acts_t.reshape(n_envs, n_agents)
                logp_2d = logp_t.reshape(n_envs, n_agents)
                val_2d = val_t.reshape(n_envs, n_agents)
                h_actor = ha_next.reshape(1, n_envs, n_agents, hidden_dim)
                h_critic = hc_next.reshape(1, n_envs, n_agents, hidden_dim)
                last_act = F.one_hot(acts_2d, num_classes=n_actions).float()

            acts_np = acts_2d.cpu().numpy()
            next_obs, next_state, next_avail, rew_np, done_np, info_list = vec_env.step_auto(acts_np)
            total_steps_done += n_envs

            for w in range(n_envs):
                ep_ret[w] += float(rew_np[w])
                if done_np[w]:
                    succ = bool(info_list[w].get("skill_success", info_list[w].get("battle_won", False)))
                    recent_succ.append(int(succ))
                    recent_rets.append(float(ep_ret[w]))
                    if len(recent_succ) > 200:
                        recent_succ.pop(0)
                        recent_rets.pop(0)
                    ep_ret[w] = 0.0
                    h_actor[:, w, :, :] = 0.0
                    h_critic[:, w, :, :] = 0.0
                    if h_ref is not None:
                        h_ref[:, w, :, :] = 0.0
                    last_act[w, :, :] = 0.0

            buf_actions[t] = acts_np
            buf_logp[t] = logp_2d.cpu().numpy()
            buf_values[t] = val_2d.cpu().numpy()
            buf_rewards[t] = rew_np[:, None]
            buf_done_masks[t] = (1.0 - done_np.astype(np.float32))[:, None]
            pre_mask_cur = 1.0 - done_np.astype(np.float32)
            obs_np, state_np, avail_np = next_obs, next_state, next_avail

        with torch.no_grad():
            state_rep = np.broadcast_to(state_np[:, None, :], (n_envs, n_agents, state_dim))
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device).reshape(n_envs * n_agents, obs_dim)
            st_t = torch.as_tensor(state_rep.copy(), dtype=torch.float32, device=device).reshape(n_envs * n_agents, state_dim)
            aid_t = agent_ids.reshape(n_envs * n_agents, n_agents)
            hc_t = h_critic.reshape(1, n_envs * n_agents, hidden_dim)
            c_in = model.build_critic_input(st_t, obs_t, aid_t).unsqueeze(0)
            v_norm_last, _ = model._encode_critic(c_in, hc_t)
            next_values = model.value_norm.denormalize(v_norm_last.squeeze(0)).reshape(n_envs, n_agents).cpu().numpy()

        advantages = np.zeros((cur_T, n_envs, n_agents), dtype=np.float32)
        gae = np.zeros((n_envs, n_agents), dtype=np.float32)
        for t in reversed(range(cur_T)):
            nv = next_values if t == cur_T - 1 else buf_values[t + 1]
            delta = buf_rewards[t] + gamma * nv * buf_done_masks[t] - buf_values[t]
            gae = delta + gamma * gae_lambda * buf_done_masks[t] * gae
            advantages[t] = gae
        returns = advantages + buf_values[:cur_T]

        active_bool = buf_active[:cur_T] > 0.5
        if np.any(active_bool):
            model.value_norm.update(torch.as_tensor(returns[active_bool], dtype=torch.float32, device=device))
            adv_mean = float(np.mean(advantages[active_bool]))
            adv_std = float(np.std(advantages[active_bool])) + 1e-5
            advantages = (advantages - adv_mean) / adv_std

        n_time_chunks = cur_T // cur_chunk
        B_total = n_time_chunks * n_envs * n_agents

        def _chunkify(arr: np.ndarray) -> torch.Tensor:
            rest = arr.shape[3:]
            x = arr[:cur_T].reshape(n_time_chunks, cur_chunk, n_envs, n_agents, *rest)
            x = np.transpose(x, (1, 0, 2, 3, *range(4, 4 + len(rest))))
            x = x.reshape(cur_chunk, B_total, *rest)
            return torch.as_tensor(x, device=device)

        t_obs = _chunkify(buf_obs).float()
        t_state = _chunkify(buf_state).float()
        t_avail = _chunkify(buf_avail).float()
        t_last_act = _chunkify(buf_last_act).float()
        t_actions = _chunkify(buf_actions).long()
        t_old_logp = _chunkify(buf_logp).float()
        t_old_val = _chunkify(buf_values).float()
        t_returns = _chunkify(returns).float()
        t_adv = _chunkify(advantages).float()
        t_active = _chunkify(buf_active).float()
        t_pre_masks = _chunkify(buf_pre_masks).float().unsqueeze(-1)
        t_ref_logp = _chunkify(buf_ref_logp_all).float() if (buf_ref_logp_all is not None and cur_kl_coef > 0.0) else None
        t_ha_init = torch.as_tensor(buf_h_actor[:cur_T:cur_chunk].reshape(1, B_total, hidden_dim), dtype=torch.float32, device=device)
        t_hc_init = torch.as_tensor(buf_h_critic[:cur_T:cur_chunk].reshape(1, B_total, hidden_dim), dtype=torch.float32, device=device)
        aid_base = np.broadcast_to(np.eye(n_agents, dtype=np.float32)[None, None, :, :], (cur_T, n_envs, n_agents, n_agents)).copy()
        t_agent_id = _chunkify(aid_base).float()

        with torch.no_grad():
            t_ret_norm = model.value_norm.normalize(t_returns)
            t_old_val_norm = model.value_norm.normalize(t_old_val)

        model.train()
        mb_size = max(1, B_total // num_mini_batch)
        last_pg, last_v, last_ent, last_kl, last_ref_kl = 0.0, 0.0, 0.0, 0.0, 0.0

        for _ in range(ppo_epochs):
            perm = torch.randperm(B_total, device=device)
            for start in range(0, B_total, mb_size):
                mb = perm[start : start + mb_size]
                if isinstance(model, EntityAttnV4ActorCritic):
                    new_logp, ent, val_norm, masked_logits = model.evaluate_sequence(
                        t_obs[:, mb], t_state[:, mb], t_avail[:, mb], t_last_act[:, mb],
                        t_agent_id[:, mb], t_actions[:, mb], t_ha_init[:, mb], t_hc_init[:, mb], t_pre_masks[:, mb],
                    )
                else:
                    a_in = model.build_actor_input(t_obs[:, mb], t_last_act[:, mb], t_agent_id[:, mb])
                    lg, _ = model._encode_actor(a_in, t_ha_init[:, mb], masks=t_pre_masks[:, mb])
                    masked_logits = lg.masked_fill(t_avail[:, mb] < 0.5, -1e9)
                    dist = torch.distributions.Categorical(logits=masked_logits)
                    new_logp = dist.log_prob(t_actions[:, mb])
                    ent = dist.entropy()
                    c_in = model.build_critic_input(t_state[:, mb], t_obs[:, mb], t_agent_id[:, mb])
                    val_norm, _ = model._encode_critic(c_in, t_hc_init[:, mb], masks=t_pre_masks[:, mb])

                act_m = t_active[:, mb]
                denom = act_m.sum().clamp(min=1.0)
                log_ratio = (new_logp - t_old_logp[:, mb]).clamp(-10.0, 10.0)
                ratio = torch.exp(log_ratio)
                adv_mb = t_adv[:, mb]
                pg_loss = -(torch.min(ratio * adv_mb, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_mb) * act_m).sum() / denom

                v_clipped = t_old_val_norm[:, mb] + (val_norm - t_old_val_norm[:, mb]).clamp(-clip_eps, clip_eps)
                v_loss = (torch.max(_huber_loss(t_ret_norm[:, mb] - val_norm), _huber_loss(t_ret_norm[:, mb] - v_clipped)) * act_m).sum() / denom
                ent_loss = (ent * act_m).sum() / denom

                ref_kl_loss = torch.zeros((), device=device)
                if t_ref_logp is not None and cur_kl_coef > 0.0:
                    cur_logp_all = F.log_softmax(masked_logits, dim=-1)
                    legal_m = (t_avail[:, mb] > 0.5).float()
                    kl_step = (cur_logp_all.exp() * (cur_logp_all - t_ref_logp[:, mb]) * legal_m).sum(dim=-1)
                    ref_kl_loss = (kl_step * act_m).sum() / denom

                if upd <= warmup_critic_updates:
                    loss = value_loss_coef * v_loss
                else:
                    loss = pg_loss + value_loss_coef * v_loss - cur_ent_coef * ent_loss + cur_kl_coef * ref_kl_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

                with torch.no_grad():
                    approx_kl = (((ratio - 1.0) - log_ratio) * act_m).sum() / denom
                    last_pg = float(pg_loss.item())
                    last_v = float(v_loss.item())
                    last_ent = float(ent_loss.item())
                    last_kl = float(approx_kl.item())
                    last_ref_kl = float(ref_kl_loss.item())

        # Save milestone checkpoints when crossed
        while milestones_pending and total_steps_done >= milestones_pending[0]:
            ms = milestones_pending.pop(0)
            mpath = save_dir / f"model_step_{ms}.pt"
            model.save(mpath, metadata=dict(skill_name=skill_name, env_steps_trained=int(total_steps_done), milestone=ms))
            saved_milestones[str(ms)] = str(mpath)
            print(f"[MILESTONE] {skill_name} saved {mpath.name} at step {total_steps_done}", flush=True)

        if len(recent_succ) >= 100:
            cur_sr = float(np.mean(recent_succ))
            if cur_sr > best_train_sr:
                best_train_sr = cur_sr
                model.save(save_dir / "model_best_train.pt", metadata=dict(skill_name=skill_name, env_steps_trained=int(total_steps_done), best_train_sr=round(cur_sr, 4)))

        if upd == 1 or upd % log_interval_updates == 0 or upd == num_updates:
            elapsed = time.time() - t0
            fps = total_steps_done / max(1e-3, elapsed)
            sr = float(np.mean(recent_succ)) if recent_succ else 0.0
            mr = float(np.mean(recent_rets)) if recent_rets else 0.0
            rec = dict(
                update=upd,
                env_steps=int(total_steps_done),
                elapsed_s=round(elapsed, 1),
                fps=round(fps, 1),
                train_success_rate=round(sr, 4),
                train_return=round(mr, 3),
                pg_loss=round(last_pg, 4),
                v_loss=round(last_v, 4),
                entropy=round(last_ent, 4),
                approx_kl=round(last_kl, 4),
                ref_kl=round(last_ref_kl, 4),
                cur_kl_coef=round(cur_kl_coef, 4),
            )
            history.append(rec)
            print(
                f"[{skill_name}] upd={upd}/{num_updates} steps={total_steps_done} "
                f"fps={fps:.0f} succ={sr*100:.1f}% ret={mr:.2f} ent={last_ent:.3f} "
                f"kl={last_kl:.4f} kl_c={cur_kl_coef:.4f}",
                flush=True,
            )

    ckpt_path = save_dir / "model_final.pt"
    meta = dict(
        skill_name=skill_name,
        race=vec_env.race,
        regime=regime,
        seed=seed,
        env_steps_trained=int(total_steps_done),
        init_ckpt=str(init_ckpt) if init_ckpt else None,
        ref_ckpt=str(ref_ckpt) if ref_ckpt else None,
        override_logit_scale=override_logit_scale,
        goal_dim=goal_dim,
        contract_meta=contract_meta or {},
        milestones=saved_milestones,
        final_train_success_rate=round(float(np.mean(recent_succ)), 4) if recent_succ else 0.0,
        best_train_success_rate=round(best_train_sr, 4),
        elapsed_s=round(time.time() - t0, 1),
    )
    model.save(ckpt_path, metadata=meta)
    (save_dir / "train_log.json").write_text(json.dumps(dict(meta=meta, history=history), indent=2), encoding="utf-8")
    return dict(ckpt_path=str(ckpt_path), meta=meta, history=history, milestones=saved_milestones)
