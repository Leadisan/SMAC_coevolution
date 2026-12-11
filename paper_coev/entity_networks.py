"""Permutation-Equivariant Entity-Attention CTDE Actor-Critic (UPDeT/HPN-style) for SMACv2.

Eliminates slot-permutation overfitting in flat MLPs:
  - Shared Enemy Encoder processes every enemy slot e in {0..M-1} identically.
  - Shared Ally Encoder processes every ally slot identically with visibility masking.
  - Shared Per-Enemy Attack Head scores each enemy slot from [gru_hidden, enemy_emb_e],
    providing exact permutation equivariance and dramatic OOD roster / sample-efficiency gains.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .networks import ValueNorm, _ortho_init
from .vec_env import get_obs_layout


class EntityCTDEActorCritic(nn.Module):
    """Drop-in replacement for RecurrentCTDEActorCritic with permutation-equivariant entity heads."""

    def __init__(
        self,
        obs_dim: int,
        state_dim: int,
        n_actions: int,
        n_agents: int,
        race: str = "protoss",
        hidden_dim: int = 128,
        entity_dim: int = 64,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.n_actions = int(n_actions)
        self.n_agents = int(n_agents)
        self.race = race
        self.hidden_dim = int(hidden_dim)
        self.entity_dim = int(entity_dim)

        lay = get_obs_layout(race, n_agents)
        assert lay["total"] == obs_dim, f"Obs dim mismatch for {race}: expected {lay['total']}, got {obs_dim}"
        self.move_dim = lay["move_dim"]
        self.enemy_start = lay["enemy_start"]
        self.enemy_feat = lay["enemy_feat"]
        self.ally_start = lay["ally_start"]
        self.ally_feat = lay["ally_feat"]
        self.own_start = lay["own_start"]
        self.own_feat = lay["own_feat"]
        self.n_enemies = n_agents
        self.n_allies = n_agents - 1

        # Shared Entity Encoders (weight-tied across all enemy / ally slots!)
        own_ctx_dim = self.own_feat + self.move_dim + 7
        self.own_enc = nn.Sequential(
            nn.LayerNorm(own_ctx_dim),
            _ortho_init(nn.Linear(own_ctx_dim, entity_dim)),
            nn.LayerNorm(entity_dim),
            nn.ReLU(),
        )
        # Enemy encoder receives [enemy_feat, own_feat] -> slot-invariant relational embedding
        self.enemy_enc = nn.Sequential(
            nn.LayerNorm(self.enemy_feat + self.own_feat),
            _ortho_init(nn.Linear(self.enemy_feat + self.own_feat, entity_dim)),
            nn.LayerNorm(entity_dim),
            nn.ReLU(),
            _ortho_init(nn.Linear(entity_dim, entity_dim)),
            nn.LayerNorm(entity_dim),
            nn.ReLU(),
        )
        # Ally encoder receives [ally_feat, own_feat]
        self.ally_enc = nn.Sequential(
            nn.LayerNorm(self.ally_feat + self.own_feat),
            _ortho_init(nn.Linear(self.ally_feat + self.own_feat, entity_dim)),
            nn.LayerNorm(entity_dim),
            nn.ReLU(),
        )

        # Cross-attention query from own_emb over enemies and allies
        self.en_attn_q = _ortho_init(nn.Linear(entity_dim, entity_dim))
        self.en_attn_k = _ortho_init(nn.Linear(entity_dim, entity_dim))
        self.al_attn_q = _ortho_init(nn.Linear(entity_dim, entity_dim))
        self.al_attn_k = _ortho_init(nn.Linear(entity_dim, entity_dim))

        # Core recurrent GRU fuses [own_emb, en_attn_pool, en_max_pool, al_attn_pool]
        fused_dim = entity_dim * 4
        self.pre_gru = nn.Sequential(
            _ortho_init(nn.Linear(fused_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.actor_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=False)
        self.actor_ln_gru = nn.LayerNorm(hidden_dim)

        # Action heads:
        #   - Non-attack head (actions 0..5: noop, stop, N, S, E, W)
        #   - Shared permutation-equivariant Per-Enemy Attack Head (actions 6..6+M-1)
        self.move_head = _ortho_init(nn.Linear(hidden_dim, 6), gain=0.01)
        self.attack_scorer = nn.Sequential(
            _ortho_init(nn.Linear(hidden_dim + entity_dim, entity_dim)),
            nn.LayerNorm(entity_dim),
            nn.ReLU(),
            _ortho_init(nn.Linear(entity_dim, 1), gain=0.01),
        )

        # Centralized Agent-Specific Global State GRU Critic (same strong CTDE critic)
        critic_in = self.state_dim + self.obs_dim + self.n_agents
        self.critic_norm_in = nn.LayerNorm(critic_in)
        self.critic_fc1 = _ortho_init(nn.Linear(critic_in, hidden_dim))
        self.critic_ln1 = nn.LayerNorm(hidden_dim)
        self.critic_fc2 = _ortho_init(nn.Linear(hidden_dim, hidden_dim))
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

    def build_actor_input(
        self,
        obs: torch.Tensor,
        last_act_onehot: torch.Tensor,
        agent_id_onehot: torch.Tensor,
    ) -> torch.Tensor:
        last_fixed = torch.cat([last_act_onehot[..., :6], last_act_onehot[..., 6:].sum(-1, keepdim=True)], -1)
        return torch.cat([obs, last_fixed], dim=-1)

    def build_critic_input(
        self,
        state: torch.Tensor,
        obs: torch.Tensor,
        agent_id_onehot: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat([state, obs, agent_id_onehot], dim=-1)

    def _encode_actor(
        self,
        x: torch.Tensor,
        h: torch.Tensor,
        masks: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        T, B, width = x.shape
        obs_dim = width - 7
        # Layout grows linearly with one enemy and one ally slot per new unit.
        stride = self.enemy_feat + self.ally_feat
        n = (obs_dim - self.move_dim - self.own_feat + self.ally_feat) // stride
        lay = get_obs_layout(self.race, n)
        if n < 2 or lay["total"] != obs_dim:
            raise ValueError(f"Unsupported observation width: {obs_dim}")
        obs, la = x[..., :obs_dim], x[..., obs_dim:]
        move_f = obs[..., :self.move_dim]
        en_raw = obs[..., lay["enemy_start"]:lay["ally_start"]].reshape(T, B, n, self.enemy_feat)
        al_raw = obs[..., lay["ally_start"]:lay["own_start"]].reshape(T, B, n - 1, self.ally_feat)
        own_raw = obs[..., lay["own_start"]:]
        own_ctx = torch.cat([own_raw, move_f, la], dim=-1)
        own_emb = self.own_enc(own_ctx)  # (T, B, E)

        own_exp_e = own_raw.unsqueeze(2).expand(-1, -1, n, -1)
        en_emb = self.enemy_enc(torch.cat([en_raw, own_exp_e], dim=-1))  # (T, B, M, E)

        own_exp_a = own_raw.unsqueeze(2).expand(-1, -1, n - 1, -1)
        al_emb = self.ally_enc(torch.cat([al_raw, own_exp_a], dim=-1))   # (T, B, A, E)

        # Visibility masks (purely from local obs: any non-zero feature means visible)
        en_vis = (en_raw.abs().sum(dim=-1) > 1e-6)  # (T, B, M)
        al_vis = (al_raw.abs().sum(dim=-1) > 1e-6)  # (T, B, A)

        scale = 1.0 / math.sqrt(self.entity_dim)
        # Cross-attention over enemies
        q_e = self.en_attn_q(own_emb).unsqueeze(2)  # (T, B, 1, E)
        k_e = self.en_attn_k(en_emb)                # (T, B, M, E)
        en_scores = (q_e * k_e).sum(dim=-1) * scale
        en_scores = en_scores.masked_fill(~en_vis, -1e9)
        en_w = torch.softmax(en_scores, dim=-1) * en_vis.float()
        en_attn = (en_w.unsqueeze(-1) * en_emb).sum(dim=2)  # (T, B, E)

        en_masked = en_emb.masked_fill(~en_vis.unsqueeze(-1), -1e4)
        en_max = torch.where(en_vis.any(dim=-1, keepdim=True), en_masked.max(dim=2).values, torch.zeros_like(own_emb))

        # Cross-attention over allies
        q_a = self.al_attn_q(own_emb).unsqueeze(2)
        k_a = self.al_attn_k(al_emb)
        al_scores = (q_a * k_a).sum(dim=-1) * scale
        al_scores = al_scores.masked_fill(~al_vis, -1e9)
        al_w = torch.softmax(al_scores, dim=-1) * al_vis.float()
        al_attn = (al_w.unsqueeze(-1) * al_emb).sum(dim=2)

        fused = self.pre_gru(torch.cat([own_emb, en_attn, en_max, al_attn], dim=-1))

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
        gru_out = self.actor_ln_gru(gru_out)  # (T, B, H)

        move_logits = self.move_head(gru_out)  # (T, B, 6)
        gru_exp = gru_out.unsqueeze(2).expand(-1, -1, n, -1)
        atk_logits = self.attack_scorer(torch.cat([gru_exp, en_emb], dim=-1)).squeeze(-1)  # (T, B, M)
        logits = torch.cat([move_logits, atk_logits], dim=-1)  # (T, B, 6+M)
        return logits * self.actor_logit_scale, h_next

    def _encode_critic(
        self,
        x: torch.Tensor,
        h: torch.Tensor,
        masks: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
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
        values = self.critic_head(out).squeeze(-1)
        return values, h_next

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
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
        a_in = self.build_actor_input(obs, last_act_onehot, agent_id_onehot).unsqueeze(0)
        logits, h_a_next = self._encode_actor(a_in, h_actor)
        logits = logits.squeeze(0)
        masked_logits = logits.masked_fill(avail < 0.5, -1e9)
        dist = torch.distributions.Categorical(logits=masked_logits)
        if deterministic:
            actions = torch.argmax(masked_logits, dim=-1)
        else:
            actions = dist.sample()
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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        a_in = self.build_actor_input(obs_seq, last_act_seq, agent_id_seq)
        logits, _ = self._encode_actor(a_in, h_actor_init, masks=masks_seq)
        masked_logits = logits.masked_fill(avail_seq < 0.5, -1e9)
        dist = torch.distributions.Categorical(logits=masked_logits)
        log_probs = dist.log_prob(actions_seq)
        entropy = dist.entropy()

        c_in = self.build_critic_input(state_seq, obs_seq, agent_id_seq)
        values_norm, _ = self._encode_critic(c_in, h_critic_init, masks=masks_seq)
        return log_probs, entropy, values_norm

    def save(self, path: Path, metadata: Optional[Dict[str, Any]] = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(
            arch="entity_ctde_v2",
            race=self.race,
            obs_dim=self.obs_dim,
            state_dim=self.state_dim,
            n_actions=self.n_actions,
            n_agents=self.n_agents,
            hidden_dim=self.hidden_dim,
            entity_dim=self.entity_dim,
            state_dict=self.state_dict(),
            metadata=metadata or {},
        )
        torch.save(payload, path)

    @classmethod
    def load(cls, path: Path, device: torch.device) -> Tuple["EntityCTDEActorCritic", Dict[str, Any]]:
        ckpt = torch.load(Path(path), map_location=device, weights_only=False)
        if ckpt.get("arch") != "entity_ctde_v2":
            raise ValueError("Legacy entity checkpoint has scale-dependent actor inputs; retraining required")
        model = cls(
            obs_dim=ckpt["obs_dim"],
            state_dim=ckpt["state_dim"],
            n_actions=ckpt["n_actions"],
            n_agents=ckpt["n_agents"],
            race=ckpt.get("race", "protoss"),
            hidden_dim=ckpt["hidden_dim"],
            entity_dim=ckpt.get("entity_dim", 64),
        ).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model, ckpt.get("metadata", {})
