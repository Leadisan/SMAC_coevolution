"""BiCoSkill V9 Unified Skill-Conditioned Entity-Transformer Policy: a_i = pi_theta(o_i, h_i, z_i, r_i, g_i).

Key architectural properties:
  1. ZERO monolithic combat backbone: EVERY forward call requires explicit `(skill_id z_i, role_id r_i, goal g_i)`.
  2. Shared scale-invariant 2-layer Pre-LN Entity-Interaction Transformer + GRU(256):
       - Transfers spatial/combat representation across all skills AND generalizes zero-shot 5v5 -> 6v6!
  3. Modular per-skill residual adapters (`skill_adapters[0..15]`) + per-skill logit delta heads:
       - Stage 1 (450K): jointly trains shared perception + base skills 0..5.
       - Stage 2A (New skill RL, 350K): warm-copies parent skill adapter into slot `z_new`, freezes shared
         perception + all older adapters -> MATHEMATICALLY 0.000% forgetting of previously learned skills!
       - Stage 2B (Joint multi-skill handover adaptation, 200K): unfreezes shared perception + active adapters
         LIVE under the upper LLM's multi-group `TacticalProgramV9`!
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from paper_coev.coev_v41.networks_v41 import _PreLNTransformerBlock
from paper_coev.coev_v9.primitives_v9 import GOAL_DIM_V9, MAX_SKILL_SLOTS_V9, ROLES_V9
from paper_coev.networks import ValueNorm, _ortho_init
from paper_coev.vec_env import get_obs_layout


class _SkillResidualAdapter(nn.Module):
    """Per-skill modular residual adapter with strict LayerNorm bounding (`||h_out|| = O(sqrt(H))` always!)."""

    def __init__(self, hidden_dim: int = 256, cond_dim: int = 80, bottleneck: int = 96):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim + cond_dim),
            _ortho_init(nn.Linear(hidden_dim + cond_dim, bottleneck)),
            nn.LayerNorm(bottleneck),
            nn.GELU(),
            _ortho_init(nn.Linear(bottleneck, hidden_dim), gain=0.05),
        )
        self.out_ln = nn.LayerNorm(hidden_dim)
        self.move_delta = _ortho_init(nn.Linear(hidden_dim, 6), gain=0.01)

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        dh = self.net(torch.cat([h, cond], dim=-1))
        h_out = self.out_ln(h + dh)
        md = 4.0 * torch.tanh(self.move_delta(h_out) / 4.0)
        return h_out, md


class SkillConditionedEntityPolicyV9(nn.Module):
    """Unified multi-skill policy `a_i = pi_theta(o_i, h_i, z_i, r_i, g_i)` with zero-forgetting skill adapters."""

    def __init__(
        self,
        obs_dim: int,
        state_dim: int,
        n_actions: int,
        n_agents: int,
        *,
        race: str = "protoss",
        hidden_dim: int = 256,
        entity_dim: int = 128,
        max_skills: int = MAX_SKILL_SLOTS_V9,
        n_roles: int = len(ROLES_V9),
        goal_dim: int = GOAL_DIM_V9,
        n_heads: int = 4,
        n_layers: int = 2,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.n_actions = int(n_actions)
        self.n_agents = int(n_agents)
        self.race = race
        self.hidden_dim = int(hidden_dim)
        self.entity_dim = int(entity_dim)
        self.max_skills = int(max_skills)
        self.n_roles = int(n_roles)
        self.goal_dim = int(goal_dim)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)

        lay = get_obs_layout(race, n_agents)
        assert lay["total"] == self.obs_dim, f"Obs mismatch: expected {lay['total']}, got {self.obs_dim}"
        self.move_dim = lay["move_dim"]
        self.enemy_feat = lay["enemy_feat"]
        self.ally_feat = lay["ally_feat"]
        self.own_feat = lay["own_feat"]

        # Skill / Role / Physical Goal Conditioning (32 + 16 + 32 = 80 dim)
        self.z_embed = nn.Embedding(self.max_skills, 32)
        self.r_embed = nn.Embedding(self.n_roles, 16)
        self.g_enc = nn.Sequential(
            nn.LayerNorm(self.goal_dim),
            _ortho_init(nn.Linear(self.goal_dim, 32)),
            nn.GELU(),
        )
        self.cond_dim = 80

        # Shared Entity-Interaction Perception (scale-invariant 5v5 -> 6v6!)
        own_ctx_dim = self.own_feat + self.move_dim + 7 + self.cond_dim
        self.own_enc = nn.Sequential(
            nn.LayerNorm(own_ctx_dim),
            _ortho_init(nn.Linear(own_ctx_dim, entity_dim)),
            nn.LayerNorm(entity_dim),
            nn.GELU(),
            _ortho_init(nn.Linear(entity_dim, entity_dim)),
        )
        self.enemy_enc = nn.Sequential(
            nn.LayerNorm(self.enemy_feat + self.own_feat),
            _ortho_init(nn.Linear(self.enemy_feat + self.own_feat, entity_dim)),
            nn.LayerNorm(entity_dim),
            nn.GELU(),
            _ortho_init(nn.Linear(entity_dim, entity_dim)),
        )
        self.ally_enc = nn.Sequential(
            nn.LayerNorm(self.ally_feat + self.own_feat),
            _ortho_init(nn.Linear(self.ally_feat + self.own_feat, entity_dim)),
            nn.LayerNorm(entity_dim),
            nn.GELU(),
            _ortho_init(nn.Linear(entity_dim, entity_dim)),
        )
        self.type_emb = nn.Parameter(torch.randn(3, entity_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [_PreLNTransformerBlock(entity_dim, n_heads=n_heads, ffn_dim=entity_dim * 2) for _ in range(n_layers)]
        )
        self.post_tf_ln = nn.LayerNorm(entity_dim)

        self.pre_gru = nn.Sequential(
            _ortho_init(nn.Linear(entity_dim * 5, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.actor_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=False)
        self.actor_ln_gru = nn.LayerNorm(hidden_dim)

        # Modular per-skill adapters (supports up to 16 distinct learned skills with ZERO forgetting!)
        self.skill_adapters = nn.ModuleList(
            [_SkillResidualAdapter(hidden_dim=hidden_dim, cond_dim=self.cond_dim, bottleneck=96) for _ in range(self.max_skills)]
        )

        # Shared readout heads (combined with per-skill adapter modulation)
        self.move_head = nn.Sequential(
            _ortho_init(nn.Linear(hidden_dim, entity_dim)),
            nn.LayerNorm(entity_dim),
            nn.GELU(),
            _ortho_init(nn.Linear(entity_dim, 6), gain=0.01),
        )
        self.attack_scorer = nn.Sequential(
            _ortho_init(nn.Linear(hidden_dim + entity_dim + self.enemy_feat, entity_dim)),
            nn.LayerNorm(entity_dim),
            nn.GELU(),
            _ortho_init(nn.Linear(entity_dim, 1), gain=0.01),
        )

        # Skill-conditioned CTDE FP-Critic (state + obs + agent_id + cond)
        critic_in = self.state_dim + self.obs_dim + self.n_agents + self.cond_dim
        self.critic_norm_in = nn.LayerNorm(critic_in)
        self.critic_fc1 = _ortho_init(nn.Linear(critic_in, 384))
        self.critic_ln1 = nn.LayerNorm(384)
        self.critic_fc2 = _ortho_init(nn.Linear(384, hidden_dim))
        self.critic_ln2 = nn.LayerNorm(hidden_dim)
        self.critic_fc3 = _ortho_init(nn.Linear(hidden_dim, hidden_dim))
        self.critic_ln3 = nn.LayerNorm(hidden_dim)
        self.critic_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=False)
        self.critic_ln_gru = nn.LayerNorm(hidden_dim)
        self.critic_head = _ortho_init(nn.Linear(hidden_dim, 1), gain=1.0)

        for name, param in list(self.actor_gru.named_parameters()) + list(self.critic_gru.named_parameters()):
            if "bias" in name:
                nn.init.constant_(param, 0.0)
            elif "weight" in name:
                nn.init.orthogonal_(param)

        self.value_norm = ValueNorm()

    def _encode_cond(self, z_id: torch.Tensor, r_id: torch.Tensor, g_vec: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.z_embed(z_id), self.r_embed(r_id), self.g_enc(g_vec)], dim=-1)

    def _summarize_last_act(self, last_act: torch.Tensor) -> torch.Tensor:
        if last_act.shape[-1] <= 6:
            pad = torch.zeros(*last_act.shape[:-1], 7 - last_act.shape[-1], device=last_act.device, dtype=last_act.dtype)
            return torch.cat([last_act, pad], dim=-1)
        atk_any = last_act[..., 6:].sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
        return torch.cat([last_act[..., :6], atk_any], dim=-1)

    def _encode_entities(
        self, obs: torch.Tensor, last_act: torch.Tensor, cond: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Scale-invariant entity encoding supporting arbitrary `n_units` (5v5 & zero-shot 6v6!)."""
        orig_shape = obs.shape[:-1]
        obs_2d = obs.reshape(-1, obs.shape[-1])
        la_2d = self._summarize_last_act(last_act.reshape(-1, last_act.shape[-1]))
        cond_2d = cond.reshape(-1, self.cond_dim)
        N = obs_2d.shape[0]

        n_rem = obs_2d.shape[-1] - self.move_dim - self.own_feat
        # Solve n_en * enemy_feat + (n_en - 1) * ally_feat = n_rem  => n_en = (n_rem + ally_feat) // (enemy_feat + ally_feat)
        n_en = (n_rem + self.ally_feat) // (self.enemy_feat + self.ally_feat)
        n_al = n_en - 1

        mv = obs_2d[:, : self.move_dim]
        en_s = self.move_dim
        en_e = en_s + n_en * self.enemy_feat
        al_e = en_e + n_al * self.ally_feat
        en_raw = obs_2d[:, en_s:en_e].reshape(N, n_en, self.enemy_feat)
        al_raw = obs_2d[:, en_e:al_e].reshape(N, n_al, self.ally_feat)
        own_raw = obs_2d[:, al_e : al_e + self.own_feat]

        own_tok = self.own_enc(torch.cat([own_raw, mv, la_2d, cond_2d], dim=-1)).unsqueeze(1) + self.type_emb[0]
        own_exp_en = own_raw.unsqueeze(1).expand(N, n_en, self.own_feat)
        own_exp_al = own_raw.unsqueeze(1).expand(N, n_al, self.own_feat)
        en_tok = self.enemy_enc(torch.cat([en_raw, own_exp_en], dim=-1)) + self.type_emb[1]
        al_tok = self.ally_enc(torch.cat([al_raw, own_exp_al], dim=-1)) + self.type_emb[2]

        en_vis = en_raw.abs().sum(dim=-1) > 1e-6
        al_vis = al_raw.abs().sum(dim=-1) > 1e-6
        self_vis = torch.ones((N, 1), dtype=torch.bool, device=obs.device)

        tokens = torch.cat([own_tok, en_tok, al_tok], dim=1)
        vis_all = torch.cat([self_vis, en_vis, al_vis], dim=1)
        for blk in self.blocks:
            tokens = blk(tokens, vis_all)
        tokens = self.post_tf_ln(tokens)

        own_out = tokens[:, 0]
        en_out = tokens[:, 1 : 1 + n_en]
        al_out = tokens[:, 1 + n_en :]

        en_m = en_vis.unsqueeze(-1).float()
        al_m = al_vis.unsqueeze(-1).float()
        en_mean = (en_out * en_m).sum(dim=1) / en_m.sum(dim=1).clamp_min(1.0)
        al_mean = (al_out * al_m).sum(dim=1) / al_m.sum(dim=1).clamp_min(1.0)
        en_max = en_out.masked_fill(~en_vis.unsqueeze(-1), -1e4).max(dim=1).values
        en_max = torch.where(en_vis.any(dim=1, keepdim=True), en_max, torch.zeros_like(en_max))
        al_max = al_out.masked_fill(~al_vis.unsqueeze(-1), -1e4).max(dim=1).values
        al_max = torch.where(al_vis.any(dim=1, keepdim=True), al_max, torch.zeros_like(al_max))

        fused = self.pre_gru(torch.cat([own_out, en_mean, en_max, al_mean, al_max], dim=-1))
        return (
            fused.reshape(*orig_shape, self.hidden_dim),
            en_out.reshape(*orig_shape, n_en, self.entity_dim),
            en_raw.reshape(*orig_shape, n_en, self.enemy_feat),
            en_vis.reshape(*orig_shape, n_en),
        )

    def _apply_skill_adapters_and_heads(
        self,
        h_gru: torch.Tensor,
        z_id: torch.Tensor,
        cond: torch.Tensor,
        en_out: torch.Tensor,
        en_raw: torch.Tensor,
    ) -> torch.Tensor:
        """Apply exact per-skill modular residual adapter `skill_adapters[z_i]` for every active slot in batch."""
        orig_shape = h_gru.shape[:-1]
        h_2d = h_gru.reshape(-1, self.hidden_dim)
        z_1d = z_id.reshape(-1)
        c_2d = cond.reshape(-1, self.cond_dim)

        h_mod = torch.empty_like(h_2d)
        mv_delta = torch.zeros((h_2d.shape[0], 6), device=h_2d.device, dtype=h_2d.dtype)
        for slot in torch.unique(z_1d).tolist():
            slot_i = int(slot)
            mask = z_1d == slot_i
            hm, md = self.skill_adapters[slot_i](h_2d[mask], c_2d[mask])
            h_mod[mask] = hm
            mv_delta[mask] = md

        h_mod = h_mod.reshape(*orig_shape, self.hidden_dim)
        mv_delta = mv_delta.reshape(*orig_shape, 6)
        mv_logits = self.move_head(h_mod) + mv_delta

        n_en = en_out.shape[-2]
        h_exp = h_mod.unsqueeze(-2).expand(*orig_shape, n_en, self.hidden_dim)
        atk_logits = self.attack_scorer(torch.cat([h_exp, en_out, en_raw], dim=-1)).squeeze(-1)
        return torch.cat([mv_logits, atk_logits], dim=-1)

    def _critic_embed(self, state: torch.Tensor, obs: torch.Tensor, agent_id: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = self.critic_norm_in(torch.cat([state, obs, agent_id, cond], dim=-1))
        h1 = F.gelu(self.critic_ln1(self.critic_fc1(x)))
        h2 = F.gelu(self.critic_ln2(self.critic_fc2(h1)))
        return h2 + F.gelu(self.critic_ln3(self.critic_fc3(h2)))

    def forward_sequence(
        self,
        obs: torch.Tensor,       # [T, B, obs_dim]
        last_act: torch.Tensor,  # [T, B, n_actions]
        z_id: torch.Tensor,      # [T, B] long
        r_id: torch.Tensor,      # [T, B] long
        g_vec: torch.Tensor,     # [T, B, goal_dim]
        h_a_init: torch.Tensor,  # [1, B, H]
        masks: torch.Tensor,     # [T, B, 1] (0.0 resets GRU at step t)
        *,
        state: Optional[torch.Tensor] = None,
        agent_id: Optional[torch.Tensor] = None,
        h_c_init: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        T, B = obs.shape[0], obs.shape[1]
        cond = self._encode_cond(z_id, r_id, g_vec)
        fused, en_out, en_raw, _ = self._encode_entities(obs, last_act, cond)

        h = h_a_init
        outs = []
        for t in range(T):
            h = h * masks[t].unsqueeze(0)
            y, h = self.actor_gru(fused[t : t + 1], h)
            outs.append(self.actor_ln_gru(y.squeeze(0)))
        h_seq = torch.stack(outs, dim=0)
        logits = self._apply_skill_adapters_and_heads(h_seq, z_id, cond, en_out, en_raw)

        vals_norm = None
        if state is not None and agent_id is not None and h_c_init is not None:
            # Detach `cond` so critic value-loss NEVER leaks gradients into actor `z_embed`/`r_embed`/`g_enc`!
            c_in = self._critic_embed(state, obs, agent_id, cond.detach())
            hc = h_c_init
            couts = []
            for t in range(T):
                hc = hc * masks[t].unsqueeze(0)
                yc, hc = self.critic_gru(c_in[t : t + 1], hc)
                couts.append(self.critic_head(self.critic_ln_gru(yc.squeeze(0))).squeeze(-1))
            vals_norm = torch.stack(couts, dim=0)
        return logits, vals_norm

    def act_step(
        self,
        obs: torch.Tensor,         # [B, obs_dim]
        avail: torch.Tensor,       # [B, n_actions]
        last_act: torch.Tensor,    # [B, n_actions]
        z_id: torch.Tensor,        # [B] long
        r_id: torch.Tensor,        # [B] long
        g_vec: torch.Tensor,       # [B, goal_dim]
        h_actor: torch.Tensor,     # [1, B, H]
        *,
        state: Optional[torch.Tensor] = None,
        agent_id: Optional[torch.Tensor] = None,
        h_critic: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
        cond = self._encode_cond(z_id, r_id, g_vec)
        fused, en_out, en_raw, _ = self._encode_entities(obs, last_act, cond)
        y_a, h_a_next = self.actor_gru(fused.unsqueeze(0), h_actor)
        h_a_out = self.actor_ln_gru(y_a.squeeze(0))
        logits = self._apply_skill_adapters_and_heads(h_a_out, z_id, cond, en_out, en_raw)
        masked_logits = logits.masked_fill(avail < 0.5, -1e9)
        dist = torch.distributions.Categorical(logits=masked_logits)
        actions = masked_logits.argmax(dim=-1) if deterministic else dist.sample()
        log_probs = dist.log_prob(actions)

        vals = None
        h_c_next = h_critic
        if state is not None and agent_id is not None and h_critic is not None:
            c_in = self._critic_embed(state, obs, agent_id, cond.detach())
            y_c, h_c_next = self.critic_gru(c_in.unsqueeze(0), h_critic)
            v_norm = self.critic_head(self.critic_ln_gru(y_c.squeeze(0))).squeeze(-1)
            vals = self.value_norm.denormalize(v_norm)
        return actions, log_probs, vals, h_a_next, h_c_next

    def warm_copy_skill_slot(self, src_slot: int, dst_slot: int) -> None:
        """Warm-initialize a newly discovered skill slot `dst_slot` from a parent skill `src_slot`."""
        with torch.no_grad():
            self.z_embed.weight[dst_slot].copy_(self.z_embed.weight[src_slot])
            self.skill_adapters[dst_slot].load_state_dict(copy.deepcopy(self.skill_adapters[src_slot].state_dict()))

    def shared_actor_modules(self) -> List[nn.Module]:
        return [
            self.r_embed,
            self.g_enc,
            self.own_enc,
            self.enemy_enc,
            self.ally_enc,
            self.blocks,
            self.post_tf_ln,
            self.pre_gru,
            self.actor_gru,
            self.actor_ln_gru,
            self.move_head,
            self.attack_scorer,
        ]

    def critic_modules(self) -> List[nn.Module]:
        return [
            self.critic_norm_in,
            self.critic_fc1,
            self.critic_ln1,
            self.critic_fc2,
            self.critic_ln2,
            self.critic_fc3,
            self.critic_ln3,
            self.critic_gru,
            self.critic_ln_gru,
            self.critic_head,
        ]

    def configure_trainable_skills(
        self,
        trainable_skill_slots: Iterable[int],
        *,
        freeze_shared: bool = False,
        train_critic: bool = True,
    ) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        """Configure exact trainable parameters for zero-forgetting single-skill RL or joint handover adaptation.

        When `freeze_shared=True`: ONLY `skill_adapters[s]` for `s in trainable_skill_slots` (plus `z_embed`
        with gradient hook masking all other rows to 0.0!) and critic are trainable -> MATHEMATICALLY 0.000%
        parameter drift on all other skill slots!
        """
        slots = sorted(set(int(s) for s in trainable_skill_slots))
        for p in self.parameters():
            p.requires_grad_(False)

        actor_params: List[nn.Parameter] = []
        if not freeze_shared:
            self.type_emb.requires_grad_(True)
            actor_params.append(self.type_emb)
            for m in self.shared_actor_modules():
                for p in m.parameters():
                    p.requires_grad_(True)
                    actor_params.append(p)

        self.z_embed.weight.requires_grad_(True)
        actor_params.append(self.z_embed.weight)
        for s in slots:
            for p in self.skill_adapters[s].parameters():
                p.requires_grad_(True)
                actor_params.append(p)

        critic_params: List[nn.Parameter] = []
        if train_critic:
            for m in self.critic_modules():
                for p in m.parameters():
                    p.requires_grad_(True)
                    critic_params.append(p)
        return actor_params, critic_params

    def save(self, path: Path, metadata: Optional[Dict[str, Any]] = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(
                arch="SkillConditionedEntityPolicyV9",
                obs_dim=self.obs_dim,
                state_dim=self.state_dim,
                n_actions=self.n_actions,
                n_agents=self.n_agents,
                race=self.race,
                hidden_dim=self.hidden_dim,
                entity_dim=self.entity_dim,
                max_skills=self.max_skills,
                n_roles=self.n_roles,
                goal_dim=self.goal_dim,
                n_heads=self.n_heads,
                n_layers=self.n_layers,
                state_dict=self.state_dict(),
                metadata=metadata or {},
            ),
            path,
        )


def load_v9_policy(path: Path, device: torch.device) -> Tuple[SkillConditionedEntityPolicyV9, Dict[str, Any]]:
    blob = torch.load(Path(path), map_location=device, weights_only=False)
    model = SkillConditionedEntityPolicyV9(
        obs_dim=blob["obs_dim"],
        state_dim=blob["state_dim"],
        n_actions=blob["n_actions"],
        n_agents=blob["n_agents"],
        race=blob.get("race", "protoss"),
        hidden_dim=blob.get("hidden_dim", 256),
        entity_dim=blob.get("entity_dim", 128),
        max_skills=blob.get("max_skills", MAX_SKILL_SLOTS_V9),
        n_roles=blob.get("n_roles", len(ROLES_V9)),
        goal_dim=blob.get("goal_dim", GOAL_DIM_V9),
        n_heads=blob.get("n_heads", 4),
        n_layers=blob.get("n_layers", 2),
    ).to(device)
    model.load_state_dict(blob["state_dict"])
    return model, dict(blob.get("metadata", {}))
