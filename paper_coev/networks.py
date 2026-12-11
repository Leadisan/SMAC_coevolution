"""Recurrent CTDE Actor-Critic (MAPPO), LLM-Only zero-RL policy, and shadow-GRU HierarchicalSkillRunner."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import RACE_META, UNIT_ATTRIBUTES
from .vec_env import classify_opening_regime, extract_public_step_info, get_obs_layout


def _ortho_init(layer: nn.Linear, gain: float = math.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class ValueNorm(nn.Module):
    """Running mean/variance normalizer for value targets (PopArt-style MAPPO standard)."""

    def __init__(self, beta: float = 0.99999, eps: float = 1e-5):
        super().__init__()
        self.beta = float(beta)
        self.eps = float(eps)
        self.register_buffer("running_mean", torch.zeros(1))
        self.register_buffer("running_mean_sq", torch.zeros(1))
        self.register_buffer("debiasing_term", torch.zeros(1))

    def running_mean_var(self) -> Tuple[torch.Tensor, torch.Tensor]:
        debiased_mean = self.running_mean / self.debiasing_term.clamp(min=self.eps)
        debiased_mean_sq = self.running_mean_sq / self.debiasing_term.clamp(min=self.eps)
        var = (debiased_mean_sq - debiased_mean ** 2).clamp(min=1e-2)
        return debiased_mean, var

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        batch_mean = x.mean()
        batch_sq = (x ** 2).mean()
        self.running_mean.mul_(self.beta).add_(batch_mean * (1.0 - self.beta))
        self.running_mean_sq.mul_(self.beta).add_(batch_sq * (1.0 - self.beta))
        self.debiasing_term.mul_(self.beta).add_(1.0 - self.beta)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        mean, var = self.running_mean_var()
        return (x - mean) / torch.sqrt(var)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        mean, var = self.running_mean_var()
        return x * torch.sqrt(var) + mean


class RecurrentCTDEActorCritic(nn.Module):
    """Standard MAPPO recurrent policy: decentralized GRU Actor + Agent-Specific Global State GRU Critic."""

    def __init__(
        self,
        obs_dim: int,
        state_dim: int,
        n_actions: int,
        n_agents: int,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.n_actions = int(n_actions)
        self.n_agents = int(n_agents)
        self.hidden_dim = int(hidden_dim)

        actor_in = self.obs_dim + self.n_actions + self.n_agents
        critic_in = self.state_dim + self.obs_dim + self.n_agents

        self.actor_norm_in = nn.LayerNorm(actor_in)
        self.actor_fc1 = _ortho_init(nn.Linear(actor_in, hidden_dim))
        self.actor_ln1 = nn.LayerNorm(hidden_dim)
        self.actor_fc2 = _ortho_init(nn.Linear(hidden_dim, hidden_dim))
        self.actor_ln2 = nn.LayerNorm(hidden_dim)
        self.actor_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=False)
        self.actor_ln_gru = nn.LayerNorm(hidden_dim)
        self.actor_head = _ortho_init(nn.Linear(hidden_dim, n_actions), gain=0.01)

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
        return torch.cat([obs, last_act_onehot, agent_id_onehot], dim=-1)

    def build_critic_input(
        self,
        state: torch.Tensor,
        obs: torch.Tensor,
        agent_id_onehot: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat([state, obs, agent_id_onehot], dim=-1)

    def _encode_actor(self, x: torch.Tensor, h: torch.Tensor, masks: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (T, B, actor_in), h: (1, B, H), masks: (T, B, 1) where 0 resets hidden state
        x = self.actor_norm_in(x)
        x = F.relu(self.actor_ln1(self.actor_fc1(x)))
        x = F.relu(self.actor_ln2(self.actor_fc2(x)))
        if masks is None or x.size(0) == 1 or bool((masks > 0.5).all().item()):
            if masks is not None and x.size(0) == 1:
                h = h * masks[0].unsqueeze(0)
            out, h_next = self.actor_gru(x, h)
        else:
            outs = []
            h_cur = h
            for t in range(x.size(0)):
                h_cur = h_cur * masks[t].unsqueeze(0)
                o_t, h_cur = self.actor_gru(x[t : t + 1], h_cur)
                outs.append(o_t)
            out = torch.cat(outs, dim=0)
            h_next = h_cur
        out = self.actor_ln_gru(out)
        logits = self.actor_head(out)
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
        """Single-step batched action selection. Inputs shape (B, D), h shape (1, B, H)."""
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
        """Evaluate T-step chunk for PPO update. Shapes: (T, B, ...)."""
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
            arch="flat",
            obs_dim=self.obs_dim,
            state_dim=self.state_dim,
            n_actions=self.n_actions,
            n_agents=self.n_agents,
            hidden_dim=self.hidden_dim,
            state_dict=self.state_dict(),
            metadata=metadata or {},
        )
        torch.save(payload, path)

    @classmethod
    def load(cls, path: Path, device: torch.device) -> Tuple["RecurrentCTDEActorCritic", Dict[str, Any]]:
        ckpt = torch.load(Path(path), map_location=device, weights_only=False)
        if ckpt.get("arch", "flat").startswith("entity"):
            from .entity_networks import EntityCTDEActorCritic
            return EntityCTDEActorCritic.load(path, device)
        model = cls(
            obs_dim=ckpt["obs_dim"],
            state_dim=ckpt["state_dim"],
            n_actions=ckpt["n_actions"],
            n_agents=ckpt["n_agents"],
            hidden_dim=ckpt["hidden_dim"],
        ).to(device)
        ckpt["state_dict"].setdefault("actor_logit_scale", torch.ones(()))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model, ckpt.get("metadata", {})


# ---------------------------------------------------------------------------
# Policy Runners for Vectorized Evaluation
# ---------------------------------------------------------------------------

class SinglePolicyRunner:
    """Runs one RecurrentCTDEActorCritic policy across N parallel evaluation envs."""

    def __init__(self, model: RecurrentCTDEActorCritic, n_envs: int, device: torch.device):
        self.model = model
        self.model.eval()
        self.n_envs = int(n_envs)
        self.n_agents = model.n_agents
        self.n_actions = model.n_actions
        self.device = device
        self.h = torch.zeros(1, self.n_envs, self.n_agents, model.hidden_dim, device=device)
        self.last_act = torch.zeros(self.n_envs, self.n_agents, self.n_actions, device=device)
        self.agent_ids = torch.eye(self.n_agents, device=device).unsqueeze(0).expand(self.n_envs, -1, -1)

    def reset_envs(self, env_indices: Sequence[int], obs_batch: np.ndarray, avail_batch: np.ndarray) -> None:
        _resize_runner(self, obs_batch, avail_batch)
        idx = torch.as_tensor(list(env_indices), dtype=torch.long, device=self.device)
        self.h[:, idx, :, :] = 0.0
        self.last_act[idx, :, :] = 0.0

    @torch.no_grad()
    def act(
        self,
        obs_batch: np.ndarray,
        avail_batch: np.ndarray,
        env_indices: Sequence[int],
        deterministic: bool = True,
    ) -> np.ndarray:
        idx = torch.as_tensor(list(env_indices), dtype=torch.long, device=self.device)
        k = len(env_indices)
        obs_t = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device).reshape(k * self.n_agents, -1)
        avail_t = torch.as_tensor(avail_batch, dtype=torch.float32, device=self.device).reshape(k * self.n_agents, -1)
        la_t = self.last_act[idx].reshape(k * self.n_agents, -1)
        aid_t = self.agent_ids[idx].reshape(k * self.n_agents, -1)
        h_t = self.h[:, idx].reshape(1, k * self.n_agents, -1)

        acts, _, _, h_next, _ = self.model.act_step(
            obs_t, avail_t, la_t, aid_t, h_t, deterministic=deterministic
        )
        acts_2d = acts.reshape(k, self.n_agents)
        self.h[:, idx] = h_next.reshape(1, k, self.n_agents, -1)
        self.last_act[idx] = F.one_hot(acts_2d, num_classes=self.n_actions).float()
        return acts_2d.cpu().numpy()


class LLMOnlyPolicyRunner:
    """Fair zero-RL baseline representing direct textbook LLM tactical rules using ONLY local obs + avail.

    Rules (pure domain prior, zero RL weights, zero privileged state):
      1. If any enemy is shootable: focus the lowest-HP (health+shield) shootable enemy,
         tie-breaking by closest distance.
      2. Exception (ranged kiting): if unit is ranged, critically low vitality (<0.30),
         and closest visible enemy is very near (dist < 0.35), step away from enemy if legal.
      3. If no enemy is shootable but at least one enemy is visible: move toward closest visible enemy.
      4. If no enemy is visible: move toward map center (0.5, 0.5).
    """

    def __init__(self, race: str, n_agents: int = 5):
        self.race = race
        self.n_agents = int(n_agents)
        self.lay = get_obs_layout(race, n_agents)
        meta = RACE_META[race]
        attrs = UNIT_ATTRIBUTES[race]
        self.ranged_ids = {i for i, u in enumerate(meta["unit_types"]) if attrs[u]["ranged"] == 1}

    def reset_envs(self, env_indices: Sequence[int], obs_batch: np.ndarray, avail_batch: np.ndarray) -> None:
        if obs_batch is not None and obs_batch.ndim >= 2 and obs_batch.shape[1] != self.n_agents:
            self.n_agents = int(obs_batch.shape[1])
            self.lay = get_obs_layout(self.race, self.n_agents)
        return None

    def _move_dir(self, dx: float, dy: float, avail_i: np.ndarray) -> Optional[int]:
        # SMAC action ids: 2=North (+y), 3=South (-y), 4=East (+x), 5=West (-x)
        prefs = []
        if abs(dx) >= abs(dy):
            prefs = [4 if dx >= 0 else 5, 2 if dy >= 0 else 3, 3 if dy >= 0 else 2, 5 if dx >= 0 else 4]
        else:
            prefs = [2 if dy >= 0 else 3, 4 if dx >= 0 else 5, 5 if dx >= 0 else 4, 3 if dy >= 0 else 2]
        for a in prefs:
            if avail_i[a] > 0.5:
                return a
        return None

    def act(
        self,
        obs_batch: np.ndarray,
        avail_batch: np.ndarray,
        env_indices: Sequence[int],
        deterministic: bool = True,
    ) -> np.ndarray:
        k = len(env_indices)
        out = np.zeros((k, self.n_agents), dtype=np.int64)
        en_s = self.lay["enemy_start"]
        ef = self.lay["enemy_feat"]
        own_s = self.lay["own_start"]
        has_sh = self.lay["has_shield"]

        for b in range(k):
            obs = obs_batch[b]
            avail = avail_batch[b]
            for i in range(self.n_agents):
                av = avail[i]
                if av[0] > 0.5 and np.sum(av[1:]) < 0.5:
                    out[b, i] = 0
                    continue
                own_hp = float(obs[i, own_s])
                own_sh = float(obs[i, own_s + 1]) if has_sh else 0.0
                vit = 0.5 * (own_hp + own_sh) if has_sh else own_hp
                pos_x = float(obs[i, own_s + 1 + has_sh])
                pos_y = float(obs[i, own_s + 2 + has_sh])
                tbits = obs[i, own_s + 3 + has_sh : own_s + 6 + has_sh]
                tid = int(np.argmax(tbits)) if np.sum(tbits) > 0.5 else 0
                is_ranged = tid in self.ranged_ids

                enemies = obs[i, en_s : en_s + self.n_agents * ef].reshape(self.n_agents, ef)
                shootable = []
                visible = []
                for e in range(self.n_agents):
                    dist = float(enemies[e, 1])
                    rx = float(enemies[e, 2])
                    ry = float(enemies[e, 3])
                    eh = float(enemies[e, 4])
                    es = float(enemies[e, 5]) if has_sh else 0.0
                    evit = 0.5 * (eh + es) if has_sh else eh
                    if av[6 + e] > 0.5:
                        shootable.append((evit, dist, e, rx, ry))
                    if dist > 1e-6 or eh > 1e-6 or av[6 + e] > 0.5:
                        visible.append((dist, evit, e, rx, ry))

                # Ranged low-HP kite attempt if enemy is right on top of us
                if is_ranged and vit < 0.30 and visible:
                    visible.sort(key=lambda t: t[0])
                    if visible[0][0] < 0.35:
                        mv = self._move_dir(-visible[0][3], -visible[0][4], av)
                        if mv is not None:
                            out[b, i] = mv
                            continue

                if shootable:
                    shootable.sort(key=lambda t: (t[0], t[1]))
                    out[b, i] = 6 + shootable[0][2]
                    continue

                if visible:
                    visible.sort(key=lambda t: t[0])
                    mv = self._move_dir(visible[0][3], visible[0][4], av)
                    if mv is not None:
                        out[b, i] = mv
                        continue

                # Regroup toward center (0.5, 0.5)
                mv = self._move_dir(0.5 - pos_x, 0.5 - pos_y, av)
                if mv is not None:
                    out[b, i] = mv
                else:
                    legal = np.where(av > 0.5)[0]
                    out[b, i] = int(legal[0]) if len(legal) > 0 else 1
        return out


class HierarchicalSkillRunner:
    """Executes an ExecutablePlanner P_t over a Skill Library K = {skill_id: model} with shadow-GRU sync.

    CRITICAL DESIGN PROPERTY:
      - ALL skills in K advance their GRU hidden states on EVERY beat using the actual observations
        and actual executed team actions, so mid-battle skill handovers NEVER suffer stale/zero hidden states!
      - Strictly reads ONLY public step features (NEVER env.get_state() or hidden enemies).
      - Executable identically on K0 and K1 (falling back cleanly to default_skill if a referenced skill
        is absent in K0), enabling exact 2x2 causal cross-evaluation (P0/P1 x K0/K1).
    """

    def __init__(
        self,
        skills: Dict[str, RecurrentCTDEActorCritic],
        planner_spec: Dict[str, Any],
        race: str,
        n_envs: int,
        device: torch.device,
    ):
        assert len(skills) >= 1, "Skill library cannot be empty"
        self.skills = skills
        for m in self.skills.values():
            m.eval()
        self.skill_ids = sorted(skills.keys())
        self.planner_spec = planner_spec
        self.race = race
        self.n_envs = int(n_envs)
        self.device = device

        first = next(iter(skills.values()))
        self.n_agents = first.n_agents
        self.n_actions = first.n_actions
        self.hidden_dim = first.hidden_dim

        self.h: Dict[str, torch.Tensor] = {
            sid: torch.zeros(1, self.n_envs, self.n_agents, self.hidden_dim, device=device)
            for sid in self.skill_ids
        }
        self.last_act = torch.zeros(self.n_envs, self.n_agents, self.n_actions, device=device)
        self.agent_ids = torch.eye(self.n_agents, device=device).unsqueeze(0).expand(self.n_envs, -1, -1)

        # Per-env planner state & telemetry
        self.opening_regime: List[Dict[str, Any]] = [{} for _ in range(self.n_envs)]
        self.cur_skill: List[str] = [self._resolve_skill(planner_spec.get("default_skill", self.skill_ids[0])) for _ in range(self.n_envs)]
        self.step_count: List[int] = [0] * self.n_envs
        self.last_switch_step: List[int] = [-999] * self.n_envs
        self.switch_count: List[int] = [0] * self.n_envs
        self.skill_beats: List[Dict[str, int]] = [{} for _ in range(self.n_envs)]

    def _resolve_skill(self, requested: Optional[str]) -> str:
        if requested and requested in self.skills:
            return requested
        default = self.planner_spec.get("default_skill")
        if default and default in self.skills:
            return default
        return self.skill_ids[0]

    def _select_skill_for_env(self, w: int, step_info: Dict[str, Any], is_opening: bool) -> str:
        spec = self.planner_spec
        op = self.opening_regime[w]
        cooldown = int(spec.get("switch_cooldown", 6))

        # 1. Opening regime routing (always evaluated at beat 0; forms baseline for this episode)
        base_skill = self._resolve_skill(spec.get("default_skill"))
        for rule in spec.get("regime_rules", []):
            cond = rule.get("when", {})
            match = True
            for k, v in cond.items():
                if k in op:
                    if isinstance(v, list):
                        if op[k] not in v:
                            match = False
                            break
                    elif op[k] != v:
                        match = False
                        break
                elif k == "min_rare_count":
                    if int(op.get("rare_count", 0)) < int(v):
                        match = False
                        break
                elif k == "min_melee_count":
                    if int(op.get("melee_count", 0)) < int(v):
                        match = False
                        break
                elif k == "min_spread":
                    if float(op.get("max_ally_spread", 0.0)) < float(v):
                        match = False
                        break
                elif k == "max_spread":
                    if float(op.get("max_ally_spread", 0.0)) > float(v):
                        match = False
                        break
                else:
                    match = False
                    break
            if match:
                base_skill = self._resolve_skill(rule.get("skill"))
                break

        if is_opening:
            return base_skill

        # 2. Optional mid-battle phase transition rules (with cooldown hysteresis)
        chosen = self.cur_skill[w]
        if self.step_count[w] - self.last_switch_step[w] < cooldown:
            return chosen

        # Determine public battle phase
        in_contact = step_info["in_contact"] > 0.5
        hp_frac = float(step_info["team_hp_frac"])
        alive_cnt = int(step_info["alive_count"])
        phase = "opening" if not in_contact else ("attrition" if (hp_frac < 0.55 or alive_cnt <= 3) else "contact")

        for prule in spec.get("phase_rules", []):
            cond = prule.get("when", {})
            ok = True
            if "phase" in cond and cond["phase"] != phase:
                ok = False
            if "regime_4" in cond and op.get("regime_4") != cond["regime_4"]:
                ok = False
            if "spawn_layout" in cond and op.get("spawn_layout") != cond["spawn_layout"]:
                ok = False
            if "max_hp_frac" in cond and hp_frac > float(cond["max_hp_frac"]):
                ok = False
            if "min_ally_spread" in cond and float(step_info["ally_spread"]) < float(cond["min_ally_spread"]):
                ok = False
            if "max_ally_spread" in cond and float(step_info["ally_spread"]) > float(cond["max_ally_spread"]):
                ok = False
            if "min_step" in cond and self.step_count[w] < int(cond["min_step"]):
                ok = False
            if ok:
                target = self._resolve_skill(prule.get("skill"))
                if target != chosen:
                    self.switch_count[w] += 1
                    self.last_switch_step[w] = self.step_count[w]
                return target
        return chosen

    def reset_envs(self, env_indices: Sequence[int], obs_batch: np.ndarray, avail_batch: np.ndarray) -> None:
        _resize_runner(self, obs_batch, avail_batch)
        idx = torch.as_tensor(list(env_indices), dtype=torch.long, device=self.device)
        for sid in self.skill_ids:
            self.h[sid][:, idx, :, :] = 0.0
        self.last_act[idx, :, :] = 0.0
        for b_i, w in enumerate(env_indices):
            info0 = extract_public_step_info(obs_batch[b_i], avail_batch[b_i], self.race)
            self.opening_regime[w] = classify_opening_regime(info0)
            self.step_count[w] = 0
            self.last_switch_step[w] = -999
            self.switch_count[w] = 0
            self.skill_beats[w] = {}
            self.cur_skill[w] = self._select_skill_for_env(w, info0, is_opening=True)

    @torch.no_grad()
    def act(
        self,
        obs_batch: np.ndarray,
        avail_batch: np.ndarray,
        env_indices: Sequence[int],
        deterministic: bool = True,
    ) -> np.ndarray:
        k = len(env_indices)
        idx = torch.as_tensor(list(env_indices), dtype=torch.long, device=self.device)

        # Update planner skill selection from public observations
        selected_skills = []
        for b_i, w in enumerate(env_indices):
            if self.step_count[w] > 0:
                s_info = extract_public_step_info(obs_batch[b_i], avail_batch[b_i], self.race)
                self.cur_skill[w] = self._select_skill_for_env(w, s_info, is_opening=False)
            sid = self.cur_skill[w]
            selected_skills.append(sid)
            self.skill_beats[w][sid] = self.skill_beats[w].get(sid, 0) + 1
            self.step_count[w] += 1

        obs_t = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device).reshape(k * self.n_agents, -1)
        avail_t = torch.as_tensor(avail_batch, dtype=torch.float32, device=self.device).reshape(k * self.n_agents, -1)
        la_t = self.last_act[idx].reshape(k * self.n_agents, -1)
        aid_t = self.agent_ids[idx].reshape(k * self.n_agents, -1)

        # Shadow-GRU synchronized forward pass across ALL skills in library
        skill_actions: Dict[str, torch.Tensor] = {}
        for sid in self.skill_ids:
            h_t = self.h[sid][:, idx].reshape(1, k * self.n_agents, -1)
            acts, _, _, h_next, _ = self.skills[sid].act_step(
                obs_t, avail_t, la_t, aid_t, h_t, deterministic=deterministic
            )
            self.h[sid][:, idx] = h_next.reshape(1, k, self.n_agents, -1)
            skill_actions[sid] = acts.reshape(k, self.n_agents)

        # Pick each env's active skill actions and feed actual executed action back to shared last_act
        chosen_acts = torch.zeros((k, self.n_agents), dtype=torch.long, device=self.device)
        for b_i, sid in enumerate(selected_skills):
            chosen_acts[b_i] = skill_actions[sid][b_i]
        self.last_act[idx] = F.one_hot(chosen_acts, num_classes=self.n_actions).float()
        return chosen_acts.cpu().numpy()

    def get_env_telemetry(self, w: int) -> Dict[str, Any]:
        return dict(
            opening_regime=self.opening_regime[w],
            switches=int(self.switch_count[w]),
            skill_beats=dict(self.skill_beats[w]),
        )


def make_model(*, arch="entity", race="protoss", **kwargs):
    if arch == "entity":
        from .entity_networks import EntityCTDEActorCritic
        return EntityCTDEActorCritic(race=race, **kwargs)
    if arch == "flat":
        return RecurrentCTDEActorCritic(**kwargs)
    raise ValueError(f"Unknown architecture {arch}")


def _resize_runner(runner, obs, avail):
    n, a = obs.shape[-2], avail.shape[-1]
    if (n, a) == (runner.n_agents, runner.n_actions):
        return
    models = runner.skills if hasattr(runner, "skills") else {"policy": runner.model}
    if any(not hasattr(m, "entity_dim") for m in models.values()):
        raise ValueError("Cross-scale inference requires entity actor")
    runner.n_agents, runner.n_actions = n, a
    runner.last_act = torch.zeros(runner.n_envs, n, a, device=runner.device)
    runner.agent_ids = torch.eye(n, device=runner.device).unsqueeze(0).expand(runner.n_envs, -1, -1)
    hs = {sid: torch.zeros(1, runner.n_envs, n, m.hidden_dim, device=runner.device) for sid, m in models.items()}
    runner.h = hs if hasattr(runner, "skills") else hs["policy"]
