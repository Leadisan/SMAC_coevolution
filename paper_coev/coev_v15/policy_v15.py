"""BiCoSkill V15 Clean-Trunk Dual-Head Multi-Skill Policy (`CleanTrunkMultiSkillPolicyV15`).

Eliminates BOTH V8/V9's handover GRU shock AND V10-V14's memoryless 7K-MLP bottleneck:
  1. Skill-Agnostic Shared Entity-Interaction Perception + GRU(256):
       - Takes ONLY physical observations `(obs, last_act, rhythm_6)` — 100% invariant to `z_id`!
       - Dynamic mid-battle skill switches (`z_A -> z_B`) NEVER perturb the GRU hidden state `h_a`,
         preserving exact recurrent weapon-cooldown & enemy-velocity tracking across handovers!
       - Scale-invariant entity attention supports both `5v5` AND zero-shot `6v6`!
  2. Modular Dual-Head Per-Skill Policies (`skill_heads[0..15]`):
       - Each skill slot `z` has its own LayerNorm-bounded representation adapter PLUS both an
         independent `move_head` (6-dim) AND an independent per-enemy `attack_scorer` (`E`-dim),
         conditioned on `(r_embed(r_i), g_enc(g_i))`.
       - Soft logit bounding `10.0 * tanh(raw / 10.0)` prevents BC/PPO logit explosion while
         maintaining crisp deterministic argmax execution.
  3. Detached Residual CTDE FP-Critic (`state + obs + agent_id`, zero shared weights with actor!).
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from paper_coev.coev_v41.networks_v41 import _PreLNTransformerBlock
from paper_coev.coev_v15.features_v15 import (
    GOAL_DIM_V15,
    MAX_SKILL_SLOTS_V15,
    ROLES_V15,
    TRUNK_RHYTHM_DIM_V15,
)
from paper_coev.networks import ValueNorm, _ortho_init
from paper_coev.vec_env import get_obs_layout


class _DualSkillHeadV15(nn.Module):
    """Per-skill modular readout with BOTH independent move logits AND per-enemy attack scoring!"""

    def __init__(self, hidden_dim: int = 256, entity_dim: int = 128, enemy_feat: int = 9, rg_dim: int = 48):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.LayerNorm(hidden_dim + rg_dim),
            _ortho_init(nn.Linear(hidden_dim + rg_dim, 128)),
            nn.LayerNorm(128),
            nn.GELU(),
            _ortho_init(nn.Linear(128, hidden_dim), gain=0.05),
        )
        self.out_ln = nn.LayerNorm(hidden_dim)
        self.move_head = nn.Sequential(
            _ortho_init(nn.Linear(hidden_dim + rg_dim, entity_dim)),
            nn.LayerNorm(entity_dim),
            nn.GELU(),
            _ortho_init(nn.Linear(entity_dim, 6), gain=0.01),
        )
        self.attack_scorer = nn.Sequential(
            _ortho_init(nn.Linear(hidden_dim + rg_dim + entity_dim + enemy_feat, entity_dim)),
            nn.LayerNorm(entity_dim),
            nn.GELU(),
            _ortho_init(nn.Linear(entity_dim, 1), gain=0.01),
        )

    def forward(
        self,
        h_gru: torch.Tensor,   # [M, H]
        rg: torch.Tensor,      # [M, rg_dim]
        en_out: torch.Tensor,  # [M, n_en, D]
        en_raw: torch.Tensor,  # [M, n_en, ef]
    ) -> torch.Tensor:
        hrg = torch.cat([h_gru, rg], dim=-1)
        h_sk = self.out_ln(h_gru + self.adapter(hrg))
        h_cat = torch.cat([h_sk, rg], dim=-1)
        mv = self.move_head(h_cat)

        n_en = en_out.shape[1]
        h_exp = h_cat.unsqueeze(1).expand(-1, n_en, h_cat.shape[-1])
        atk = self.attack_scorer(torch.cat([h_exp, en_out, en_raw], dim=-1)).squeeze(-1)
        raw = torch.cat([mv, atk], dim=-1)
        return 10.0 * torch.tanh(raw / 10.0)


class CleanTrunkMultiSkillPolicyV15(nn.Module):
    """Unified multi-skill policy with skill-agnostic recurrent trunk & 16 dual-head skill modules."""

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
        max_skills: int = MAX_SKILL_SLOTS_V15,
        n_roles: int = len(ROLES_V15),
        goal_dim: int = GOAL_DIM_V15,
        rhythm_dim: int = TRUNK_RHYTHM_DIM_V15,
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
        self.rhythm_dim = int(rhythm_dim)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)

        lay = get_obs_layout(race, n_agents)
        assert lay["total"] == self.obs_dim, f"Obs mismatch: expected {lay['total']}, got {self.obs_dim}"
        self.move_dim = lay["move_dim"]
        self.enemy_feat = lay["enemy_feat"]
        self.ally_feat = lay["ally_feat"]
        self.own_feat = lay["own_feat"]

        # 1. Skill-Agnostic Shared Entity-Interaction Perception + GRU(256)
        own_ctx_dim = self.own_feat + self.move_dim + 7 + self.rhythm_dim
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

        # 2. Role & Physical Goal Encoder + 16 Modular Dual-Head Skill Readouts
        self.r_embed = nn.Embedding(self.n_roles, 16)
        self.g_enc = nn.Sequential(
            nn.LayerNorm(self.goal_dim),
            _ortho_init(nn.Linear(self.goal_dim, 32)),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.rg_dim = 48
        self.skill_heads = nn.ModuleList(
            [
                _DualSkillHeadV15(
                    hidden_dim=hidden_dim,
                    entity_dim=entity_dim,
                    enemy_feat=self.enemy_feat,
                    rg_dim=self.rg_dim,
                )
                for _ in range(self.max_skills)
            ]
        )

        # 3. Detached CTDE Residual FP-Critic (ZERO shared weights with actor!)
        critic_in = self.state_dim + self.obs_dim + self.n_agents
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

    def _summarize_last_act(self, last_act: torch.Tensor) -> torch.Tensor:
        if last_act.shape[-1] <= 6:
            pad = torch.zeros(*last_act.shape[:-1], 7 - last_act.shape[-1], device=last_act.device, dtype=last_act.dtype)
            return torch.cat([last_act, pad], dim=-1)
        atk_any = last_act[..., 6:].sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
        return torch.cat([last_act[..., :6], atk_any], dim=-1)

    def _encode_trunk_entities(
        self,
        obs: torch.Tensor,
        last_act: torch.Tensor,
        rhythm: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strictly skill-agnostic entity encoding (supports arbitrary `n_units`: 5v5 & zero-shot 6v6!)."""
        orig_shape = obs.shape[:-1]
        obs_2d = obs.reshape(-1, obs.shape[-1])
        la_2d = self._summarize_last_act(last_act.reshape(-1, last_act.shape[-1]))
        rh_2d = rhythm.reshape(-1, self.rhythm_dim)
        N = obs_2d.shape[0]

        n_rem = obs_2d.shape[-1] - self.move_dim - self.own_feat
        n_en = (n_rem + self.ally_feat) // (self.enemy_feat + self.ally_feat)
        n_al = n_en - 1

        mv = obs_2d[:, : self.move_dim]
        en_s = self.move_dim
        en_e = en_s + n_en * self.enemy_feat
        al_e = en_e + n_al * self.ally_feat
        en_raw = obs_2d[:, en_s:en_e].reshape(N, n_en, self.enemy_feat)
        al_raw = obs_2d[:, en_e:al_e].reshape(N, n_al, self.ally_feat)
        own_raw = obs_2d[:, al_e : al_e + self.own_feat]

        own_tok = self.own_enc(torch.cat([own_raw, mv, la_2d, rh_2d], dim=-1)).unsqueeze(1) + self.type_emb[0]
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
        )

    def _apply_dual_skill_heads(
        self,
        h_gru: torch.Tensor,
        z_id: torch.Tensor,
        r_id: torch.Tensor,
        g_vec: torch.Tensor,
        en_out: torch.Tensor,
        en_raw: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = h_gru.shape[:-1]
        n_en = en_out.shape[-2]
        rg = torch.cat([self.r_embed(r_id), self.g_enc(g_vec)], dim=-1)

        h_2d = h_gru.reshape(-1, self.hidden_dim)
        rg_2d = rg.reshape(-1, self.rg_dim)
        z_1d = z_id.reshape(-1)
        eo_3d = en_out.reshape(-1, n_en, self.entity_dim)
        er_3d = en_raw.reshape(-1, n_en, self.enemy_feat)

        logits_2d = torch.empty((h_2d.shape[0], 6 + n_en), device=h_2d.device, dtype=h_2d.dtype)
        for slot in torch.unique(z_1d).tolist():
            s_i = int(slot)
            m = z_1d == s_i
            logits_2d[m] = self.skill_heads[s_i](h_2d[m], rg_2d[m], eo_3d[m], er_3d[m])
        return logits_2d.reshape(*orig_shape, 6 + n_en)

    def _critic_embed(self, state: torch.Tensor, obs: torch.Tensor, agent_id: torch.Tensor) -> torch.Tensor:
        x = self.critic_norm_in(torch.cat([state, obs, agent_id], dim=-1))
        h1 = F.gelu(self.critic_ln1(self.critic_fc1(x)))
        h2 = F.gelu(self.critic_ln2(self.critic_fc2(h1)))
        return h2 + F.gelu(self.critic_ln3(self.critic_fc3(h2)))

    def forward_sequence(
        self,
        obs: torch.Tensor,       # [T, B, obs_dim]
        last_act: torch.Tensor,  # [T, B, n_actions]
        rhythm: torch.Tensor,    # [T, B, rhythm_dim]
        z_id: torch.Tensor,      # [T, B] long
        r_id: torch.Tensor,      # [T, B] long
        g_vec: torch.Tensor,     # [T, B, goal_dim]
        h_a_init: torch.Tensor,  # [1, B, H]
        masks: torch.Tensor,     # [T, B, 1]
        *,
        state: Optional[torch.Tensor] = None,
        agent_id: Optional[torch.Tensor] = None,
        h_c_init: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        T = obs.shape[0]
        fused, en_out, en_raw = self._encode_trunk_entities(obs, last_act, rhythm)
        h = h_a_init
        outs = []
        for t in range(T):
            h = h * masks[t].unsqueeze(0)
            y, h = self.actor_gru(fused[t : t + 1], h)
            outs.append(self.actor_ln_gru(y.squeeze(0)))
        h_seq = torch.stack(outs, dim=0)
        logits = self._apply_dual_skill_heads(h_seq, z_id, r_id, g_vec, en_out, en_raw)

        vals_norm = None
        if state is not None and agent_id is not None and h_c_init is not None:
            c_in = self._critic_embed(state, obs, agent_id)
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
        obs: torch.Tensor,       # [B, obs_dim]
        avail: torch.Tensor,     # [B, n_actions]
        last_act: torch.Tensor,  # [B, n_actions]
        rhythm: torch.Tensor,    # [B, rhythm_dim]
        z_id: torch.Tensor,      # [B] long
        r_id: torch.Tensor,      # [B] long
        g_vec: torch.Tensor,     # [B, goal_dim]
        h_actor: torch.Tensor,   # [1, B, H]
        *,
        state: Optional[torch.Tensor] = None,
        agent_id: Optional[torch.Tensor] = None,
        h_critic: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
        fused, en_out, en_raw = self._encode_trunk_entities(obs, last_act, rhythm)
        y_a, h_a_next = self.actor_gru(fused.unsqueeze(0), h_actor)
        h_a_out = self.actor_ln_gru(y_a.squeeze(0))
        logits = self._apply_dual_skill_heads(h_a_out, z_id, r_id, g_vec, en_out, en_raw)
        masked_logits = logits.masked_fill(avail < 0.5, -1e9)
        dist = torch.distributions.Categorical(logits=masked_logits)
        actions = masked_logits.argmax(dim=-1) if deterministic else dist.sample()
        log_probs = dist.log_prob(actions)

        vals = None
        h_c_next = h_critic
        if state is not None and agent_id is not None and h_critic is not None:
            c_in = self._critic_embed(state, obs, agent_id)
            y_c, h_c_next = self.critic_gru(c_in.unsqueeze(0), h_critic)
            v_norm = self.critic_head(self.critic_ln_gru(y_c.squeeze(0))).squeeze(-1)
            vals = self.value_norm.denormalize(v_norm)
        return actions, log_probs, vals, h_a_next, h_c_next

    def warm_copy_skill_slot(self, src_slot: int, dst_slot: int) -> None:
        with torch.no_grad():
            self.skill_heads[dst_slot].load_state_dict(copy.deepcopy(self.skill_heads[src_slot].state_dict()))

    def trunk_and_cond_modules(self) -> List[nn.Module]:
        return [
            self.own_enc,
            self.enemy_enc,
            self.ally_enc,
            self.blocks,
            self.post_tf_ln,
            self.pre_gru,
            self.actor_gru,
            self.actor_ln_gru,
            self.r_embed,
            self.g_enc,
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

    def configure_trainable(
        self,
        trainable_skill_slots: Iterable[int],
        *,
        freeze_trunk: bool = False,
        train_critic: bool = True,
    ) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        """When `freeze_trunk=True`, ONLY `skill_heads[s]` for `s in trainable_skill_slots` move -> 0.0% drift on all other skills!"""
        slots = sorted(set(int(s) for s in trainable_skill_slots))
        for p in self.parameters():
            p.requires_grad_(False)

        actor_params: List[nn.Parameter] = []
        if not freeze_trunk:
            self.type_emb.requires_grad_(True)
            actor_params.append(self.type_emb)
            for m in self.trunk_and_cond_modules():
                for p in m.parameters():
                    p.requires_grad_(True)
                    actor_params.append(p)

        for s in slots:
            for p in self.skill_heads[s].parameters():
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
                arch="CleanTrunkMultiSkillPolicyV15",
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
                rhythm_dim=self.rhythm_dim,
                n_heads=self.n_heads,
                n_layers=self.n_layers,
                state_dict=self.state_dict(),
                metadata=metadata or {},
            ),
            path,
        )


def load_v15_policy(path: Path, device: torch.device) -> Tuple[CleanTrunkMultiSkillPolicyV15, Dict[str, Any]]:
    blob = torch.load(Path(path), map_location=device, weights_only=False)
    model = CleanTrunkMultiSkillPolicyV15(
        obs_dim=blob["obs_dim"],
        state_dim=blob["state_dim"],
        n_actions=blob["n_actions"],
        n_agents=blob["n_agents"],
        race=blob.get("race", "protoss"),
        hidden_dim=blob.get("hidden_dim", 256),
        entity_dim=blob.get("entity_dim", 128),
        max_skills=blob.get("max_skills", MAX_SKILL_SLOTS_V15),
        n_roles=blob.get("n_roles", len(ROLES_V15)),
        goal_dim=blob.get("goal_dim", GOAL_DIM_V15),
        rhythm_dim=blob.get("rhythm_dim", TRUNK_RHYTHM_DIM_V15),
        n_heads=blob.get("n_heads", 4),
        n_layers=blob.get("n_layers", 2),
    ).to(device)
    model.load_state_dict(blob["state_dict"])
    return model, dict(blob.get("metadata", {}))
