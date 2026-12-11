"""Vectorized Recurrent CTDE MAPPO trainer and AST-sandboxed property-level exploration reward."""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .networks import LLMOnlyPolicyRunner, RecurrentCTDEActorCritic
from .vec_env import EpisodeTracker, SubprocSMACVecEnv, public_sandbox_view


# Strictly whitelisted public-observation keys readable by AST reward contracts
ALLOWED_SANDBOX_VARS = frozenset({
    "alive_count",
    "team_hp_frac",
    "ally_spread",
    "max_ally_spread",
    "rare_alive",
    "melee_alive",
    "ranged_alive",
    "visible_enemy_count",
    "min_enemy_dist",
    "mean_enemy_dist",
    "visible_enemy_hp_mean",
    "shootable_ally_frac",
    "any_shootable",
    "in_contact",
    "attack_frac",
    "move_frac",
    "kite_frac",
    "focus_concentration",
    "wasted_move_when_shootable",
    "multi_ally_drop",
    "ally_damage_taken",
    "ally_deaths_step",
    "step_frac",
})

ALLOWED_SANDBOX_FUNCS = {
    "min": min,
    "max": max,
    "abs": abs,
    "clip": lambda x, lo, hi: max(lo, min(hi, x)),
}

_ALLOWED_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.BoolOp,
    ast.IfExp,
    ast.Call,
    ast.Name,
    ast.Constant,
    ast.Load,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Pow,
    ast.USub,
    ast.UAdd,
    ast.And,
    ast.Or,
    ast.Not,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Eq,
    ast.NotEq,
)


class RewardContractSandbox:
    """Strictly audited, bounded, annealing AST evaluator for property-level exploration rewards.

    Safety guarantees:
      - Zero imports, attributes, subscripts, comprehensions, lambdas, or hidden state keys.
      - Per-step hard clip [-step_cap, +step_cap].
      - Per-episode L1 absolute shaping budget <= ep_cap (<= 10% of SMACv2 win bonus 20.0).
      - Linearly anneals weight from 1.0 to 0.0 over the first `anneal_end_frac` (default 0.75)
        of training steps, so the final 25% of training optimizes PURE SMACv2 win rate!
    """

    def __init__(
        self,
        expr: Optional[str],
        step_cap: float = 0.08,
        ep_cap: float = 2.0,
        anneal_end_frac: float = 0.75,
    ):
        self.expr = (expr or "").strip()
        self.step_cap = float(step_cap)
        self.ep_cap = float(ep_cap)
        self.anneal_end_frac = float(anneal_end_frac)
        self._tree: Optional[ast.Expression] = None
        if self.expr:
            self._tree = self._parse_and_validate(self.expr)

    @staticmethod
    def _parse_and_validate(expr: str) -> ast.Expression:
        tree = ast.parse(expr, mode="eval")
        for node in ast.walk(tree):
            if not isinstance(node, _ALLOWED_NODES):
                raise ValueError(f"Disallowed AST node in reward contract: {type(node).__name__}")
            if isinstance(node, ast.Name):
                if node.id not in ALLOWED_SANDBOX_VARS and node.id not in ALLOWED_SANDBOX_FUNCS:
                    raise ValueError(f"Disallowed identifier in reward contract: {node.id!r}")
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_SANDBOX_FUNCS:
                    raise ValueError("Only min/max/abs/clip calls allowed in reward contract")
                if node.keywords:
                    raise ValueError("Keyword arguments disallowed in reward contract")
            if isinstance(node, ast.Constant):
                if not isinstance(node.value, (int, float, bool)):
                    raise ValueError(f"Disallowed constant type: {type(node.value).__name__}")
        return tree

    def _eval_node(self, node: ast.AST, env: Dict[str, float]) -> float:
        if isinstance(node, ast.Expression):
            return self._eval_node(node.body, env)
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            return float(env[node.id])
        if isinstance(node, ast.UnaryOp):
            v = self._eval_node(node.operand, env)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.Not):
                return 0.0 if v != 0.0 else 1.0
        if isinstance(node, ast.BinOp):
            l = self._eval_node(node.left, env)
            r = self._eval_node(node.right, env)
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, ast.Div):
                return l / (r if abs(r) > 1e-6 else (1e-6 if r >= 0 else -1e-6))
            if isinstance(node.op, ast.Pow):
                return float(l ** max(-3.0, min(3.0, r)))
        if isinstance(node, ast.Compare):
            left = self._eval_node(node.left, env)
            for op, comp in zip(node.ops, node.comparators):
                right = self._eval_node(comp, env)
                ok = (
                    (left < right) if isinstance(op, ast.Lt) else
                    (left <= right) if isinstance(op, ast.LtE) else
                    (left > right) if isinstance(op, ast.Gt) else
                    (left >= right) if isinstance(op, ast.GtE) else
                    (left == right) if isinstance(op, ast.Eq) else
                    (left != right)
                )
                if not ok:
                    return 0.0
                left = right
            return 1.0
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                return 1.0 if all(self._eval_node(v, env) != 0.0 for v in node.values) else 0.0
            if isinstance(node.op, ast.Or):
                return 1.0 if any(self._eval_node(v, env) != 0.0 for v in node.values) else 0.0
        if isinstance(node, ast.IfExp):
            cond = self._eval_node(node.test, env) != 0.0
            return self._eval_node(node.body if cond else node.orelse, env)
        if isinstance(node, ast.Call):
            fn = ALLOWED_SANDBOX_FUNCS[node.func.id]
            args = [self._eval_node(a, env) for a in node.args]
            return float(fn(*args))
        raise ValueError(f"Unsupported AST node at eval: {type(node).__name__}")

    def anneal_scale(self, progress: float) -> float:
        if not self.expr or self.anneal_end_frac <= 0.0:
            return 0.0
        return max(0.0, 1.0 - float(progress) / self.anneal_end_frac)

    def evaluate_step(
        self,
        public_vars: Dict[str, float],
        progress: float,
        ep_l1_used: float,
    ) -> Tuple[float, float]:
        """Return (bounded_shaped_reward, updated_ep_l1_used)."""
        if self._tree is None:
            return 0.0, ep_l1_used
        scale = self.anneal_scale(progress)
        if scale <= 0.0 or ep_l1_used >= self.ep_cap:
            return 0.0, ep_l1_used
        raw = self._eval_node(self._tree, public_vars)
        if not math.isfinite(raw):
            raw = 0.0
        clipped = max(-self.step_cap, min(self.step_cap, raw)) * scale
        rem = max(0.0, self.ep_cap - ep_l1_used)
        if abs(clipped) > rem:
            clipped = math.copysign(rem, clipped)
        return float(clipped), float(ep_l1_used + abs(clipped))


def _huber_loss(e: torch.Tensor, delta: float = 10.0) -> torch.Tensor:
    abs_e = e.abs()
    return torch.where(abs_e <= delta, 0.5 * e * e, delta * (abs_e - 0.5 * delta))


from .networks import make_model


def train_mappo_skill(
    vec_env: SubprocSMACVecEnv,
    save_dir: Path,
    skill_name: str,
    total_env_steps: int,
    regime: str = "in_dist",
    seed: int = 101,
    device: torch.device = torch.device("cuda"),
    init_ckpt: Optional[Path] = None,
    reward_expr: Optional[str] = None,
    reward_step_cap: float = 0.08,
    reward_ep_cap: float = 2.0,
    anneal_end_frac: float = 0.75,
    rollout_len: int = 64,
    chunk_len: int = 16,
    ppo_epochs: int = 5,
    num_mini_batch: int = 2,
    lr: float = 5e-4,
    lr_end: float = 5e-5,
    clip_eps: float = 0.2,
    entropy_coef: float = 0.025,
    value_loss_coef: float = 1.0,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    max_grad_norm: float = 10.0,
    hidden_dim: int = 128,
    log_interval_updates: int = 20,
    warmup_critic_updates: int = 0,
    save_every_updates: int = 50,
    contract_meta: Optional[Dict[str, Any]] = None,
    arch: str = "entity",
) -> Dict[str, Any]:
    """Train a Recurrent CTDE MAPPO policy/skill for exact `total_env_steps` real SMACv2 env steps."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    np.random.seed(seed)

    n_envs = vec_env.n_envs
    n_agents = vec_env.n_agents
    n_actions = vec_env.n_actions
    obs_dim = vec_env.obs_shape
    state_dim = vec_env.state_shape

    resume_path = save_dir / "resume_state.pt"
    start_upd = 1
    total_steps_done = 0
    history: List[Dict[str, Any]] = []

    if resume_path.exists():
        res_ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        if res_ckpt.get("arch", "flat") != arch:
            raise ValueError("Resume architecture mismatch")
        model = make_model(arch=arch, race=vec_env.race,
            obs_dim=obs_dim,
            state_dim=state_dim,
            n_actions=n_actions,
            n_agents=n_agents,
            hidden_dim=hidden_dim,
        ).to(device)
        model.load_state_dict(res_ckpt["model_state"])
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)
        optimizer.load_state_dict(res_ckpt["opt_state"])
        start_upd = int(res_ckpt["next_upd"])
        total_steps_done = int(res_ckpt["total_steps_done"])
        history = list(res_ckpt.get("history", []))
        print(f"[RESUME] {skill_name} from upd={start_upd} steps={total_steps_done}", flush=True)
    else:
        if init_ckpt is not None:
            model, _ = RecurrentCTDEActorCritic.load(Path(init_ckpt), device=device)
            model.train()
        else:
            model = make_model(arch=arch, race=vec_env.race,
                obs_dim=obs_dim,
                state_dim=state_dim,
                n_actions=n_actions,
                n_agents=n_agents,
                hidden_dim=hidden_dim,
            ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    sandbox = RewardContractSandbox(
        expr=reward_expr,
        step_cap=reward_step_cap,
        ep_cap=reward_ep_cap,
        anneal_end_frac=anneal_end_frac,
    )

    vec_env.set_regime(regime, seed=seed * 31 + 17 + start_upd)
    obs_np, state_np, avail_np, _ = vec_env.reset_all()

    trackers = [EpisodeTracker(vec_env.race) for _ in range(n_envs)]
    for w in range(n_envs):
        trackers[w].on_reset(obs_np[w], avail_np[w])
    ep_ret_raw = np.zeros(n_envs, dtype=np.float64)
    ep_ret_shaped = np.zeros(n_envs, dtype=np.float64)
    ep_l1_used = np.zeros(n_envs, dtype=np.float64)

    h_actor = torch.zeros(1, n_envs, n_agents, hidden_dim, device=device)
    h_critic = torch.zeros(1, n_envs, n_agents, hidden_dim, device=device)
    last_act = torch.zeros(n_envs, n_agents, n_actions, device=device)
    pre_mask_cur = np.ones((n_envs,), dtype=np.float32)  # 0 at first step of new episode
    agent_ids = torch.eye(n_agents, device=device).unsqueeze(0).expand(n_envs, -1, -1)

    if total_env_steps <= 0 or total_env_steps % n_envs:
        raise ValueError("Exact vector budget must be positive and divisible by n_envs")
    total_vec_steps = total_env_steps // n_envs
    num_updates = max(1, int(math.ceil(total_vec_steps / rollout_len)))

    recent_wins: List[int] = []
    recent_rets: List[float] = []
    recent_bds: List[Dict[str, float]] = []
    t0 = time.time()

    # Pre-allocated rollout buffers (CPU numpy for zero fragmentation, transferred per update)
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

    for upd in range(start_upd, num_updates + 1):
        rem_vec_steps = (total_env_steps - total_steps_done) // n_envs
        if rem_vec_steps <= 0:
            break
        cur_T = min(T, rem_vec_steps)
        cur_chunk = math.gcd(chunk_len, cur_T)
        cur_steps_this_upd = n_envs * cur_T
        progress = min(1.0, total_steps_done / max(1, total_env_steps))
        cur_lr = lr + (lr_end - lr) * progress
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        model.eval()
        shaping_abs_sum = 0.0
        for t in range(cur_T):
            # Broadcast global state to per-agent dim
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
                acts_2d = acts_t.reshape(n_envs, n_agents)
                logp_2d = logp_t.reshape(n_envs, n_agents)
                val_2d = val_t.reshape(n_envs, n_agents)
                h_actor = ha_next.reshape(1, n_envs, n_agents, hidden_dim)
                h_critic = hc_next.reshape(1, n_envs, n_agents, hidden_dim)
                last_act = F.one_hot(acts_2d, num_classes=n_actions).float()

            acts_np = acts_2d.cpu().numpy()
            next_obs, next_state, next_avail, rew_np, done_np, info_list = vec_env.step_auto(acts_np)
            total_steps_done += n_envs

            step_rewards = rew_np.copy()
            need_detail = bool(sandbox.expr) or (upd > num_updates - 30) or (upd <= 2)
            for w in range(n_envs):
                ep_ret_raw[w] += float(rew_np[w])
                if need_detail:
                    if done_np[w]:
                        term_obs = info_list[w]["obs_term"]
                        term_avail = info_list[w]["avail_term"]
                        step_info = trackers[w].on_step(term_obs, term_avail, acts_np[w])
                    else:
                        step_info = trackers[w].on_step(next_obs[w], next_avail[w], acts_np[w])

                    if sandbox.expr:
                        pub = public_sandbox_view(step_info)
                        pub["step_frac"] = min(1.0, trackers[w].steps / max(1.0, float(vec_env.episode_limit)))
                        shaped, new_l1 = sandbox.evaluate_step(pub, progress, float(ep_l1_used[w]))
                        ep_l1_used[w] = new_l1
                        step_rewards[w] += shaped
                        ep_ret_shaped[w] += shaped
                        shaping_abs_sum += abs(shaped)

                if done_np[w]:
                    won = bool(info_list[w].get("battle_won", False))
                    recent_wins.append(int(won))
                    recent_rets.append(float(ep_ret_raw[w]))
                    if need_detail:
                        ep_sum = trackers[w].summarize(won, float(ep_ret_raw[w]))
                        recent_bds.append(ep_sum["bd"])
                        if len(recent_bds) > 200:
                            recent_bds.pop(0)
                    if len(recent_wins) > 200:
                        recent_wins.pop(0)
                        recent_rets.pop(0)

                    # Reset per-env state for the auto-reset fresh episode
                    ep_ret_raw[w] = 0.0
                    ep_ret_shaped[w] = 0.0
                    ep_l1_used[w] = 0.0
                    if need_detail:
                        trackers[w].on_reset(next_obs[w], next_avail[w])
                    h_actor[:, w, :, :] = 0.0
                    h_critic[:, w, :, :] = 0.0
                    last_act[w, :, :] = 0.0

            buf_actions[t] = acts_np
            buf_logp[t] = logp_2d.cpu().numpy()
            buf_values[t] = val_2d.cpu().numpy()
            buf_rewards[t] = step_rewards[:, None]
            buf_done_masks[t] = (1.0 - done_np.astype(np.float32))[:, None]
            pre_mask_cur = (1.0 - done_np.astype(np.float32))

            obs_np = next_obs
            state_np = next_state
            avail_np = next_avail

        # Bootstrap final value for GAE
        with torch.no_grad():
            state_rep = np.broadcast_to(state_np[:, None, :], (n_envs, n_agents, state_dim))
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=device).reshape(n_envs * n_agents, obs_dim)
            st_t = torch.as_tensor(state_rep.copy(), dtype=torch.float32, device=device).reshape(n_envs * n_agents, state_dim)
            aid_t = agent_ids.reshape(n_envs * n_agents, n_agents)
            hc_t = h_critic.reshape(1, n_envs * n_agents, hidden_dim)
            c_in = model.build_critic_input(st_t, obs_t, aid_t).unsqueeze(0)
            v_norm_last, _ = model._encode_critic(c_in, hc_t)
            next_values = model.value_norm.denormalize(v_norm_last.squeeze(0)).reshape(n_envs, n_agents).cpu().numpy()

        # GAE calculation
        advantages = np.zeros((cur_T, n_envs, n_agents), dtype=np.float32)
        gae = np.zeros((n_envs, n_agents), dtype=np.float32)
        for t in reversed(range(cur_T)):
            nv = next_values if t == cur_T - 1 else buf_values[t + 1]
            delta = buf_rewards[t] + gamma * nv * buf_done_masks[t] - buf_values[t]
            gae = delta + gamma * gae_lambda * buf_done_masks[t] * gae
            advantages[t] = gae
        returns = advantages + buf_values[:cur_T]

        # Update ValueNorm on active returns
        active_bool = buf_active[:cur_T] > 0.5
        if np.any(active_bool):
            ret_active_t = torch.as_tensor(returns[active_bool], dtype=torch.float32, device=device)
            model.value_norm.update(ret_active_t)
            adv_mean = float(np.mean(advantages[active_bool]))
            adv_std = float(np.std(advantages[active_bool])) + 1e-5
            advantages = (advantages - adv_mean) / adv_std

        # Chunk into (L=cur_chunk, N_chunks, ...) for fast recurrent PPO epochs
        assert cur_T % cur_chunk == 0, "cur_T must be divisible by cur_chunk"
        n_time_chunks = cur_T // cur_chunk
        B_total = n_time_chunks * n_envs * n_agents

        def _chunkify(arr: np.ndarray) -> torch.Tensor:
            # arr: (cur_T, n_envs, n_agents, ...) -> (cur_chunk, n_time_chunks * n_envs * n_agents, ...)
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
        # Initial hidden state at start of each chunk (t=0, cur_chunk, 2*cur_chunk, ...)
        ha_starts = buf_h_actor[:cur_T:cur_chunk].reshape(1, B_total, hidden_dim)
        hc_starts = buf_h_critic[:cur_T:cur_chunk].reshape(1, B_total, hidden_dim)
        t_ha_init = torch.as_tensor(ha_starts, dtype=torch.float32, device=device)
        t_hc_init = torch.as_tensor(hc_starts, dtype=torch.float32, device=device)
        aid_base = np.broadcast_to(
            np.eye(n_agents, dtype=np.float32)[None, None, :, :],
            (cur_T, n_envs, n_agents, n_agents),
        ).copy()
        t_agent_id = _chunkify(aid_base).float()

        with torch.no_grad():
            t_ret_norm = model.value_norm.normalize(t_returns)
            t_old_val_norm = model.value_norm.normalize(t_old_val)

        model.train()
        mb_size = max(1, B_total // num_mini_batch)
        last_pg_loss = 0.0
        last_v_loss = 0.0
        last_ent = 0.0
        last_kl = 0.0

        for _ in range(ppo_epochs):
            perm = torch.randperm(B_total, device=device)
            for start in range(0, B_total, mb_size):
                mb = perm[start : start + mb_size]
                new_logp, ent, val_norm = model.evaluate_sequence(
                    t_obs[:, mb],
                    t_state[:, mb],
                    t_avail[:, mb],
                    t_last_act[:, mb],
                    t_agent_id[:, mb],
                    t_actions[:, mb],
                    t_ha_init[:, mb],
                    t_hc_init[:, mb],
                    t_pre_masks[:, mb],
                )
                act_m = t_active[:, mb]
                denom = act_m.sum().clamp(min=1.0)
                log_ratio = (new_logp - t_old_logp[:, mb]).clamp(-10.0, 10.0)
                ratio = torch.exp(log_ratio)
                adv_mb = t_adv[:, mb]
                surr1 = ratio * adv_mb
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_mb
                pg_loss = -(torch.min(surr1, surr2) * act_m).sum() / denom

                # Clipped Huber value loss on normalized targets (MAPPO standard)
                v_clipped = t_old_val_norm[:, mb] + (val_norm - t_old_val_norm[:, mb]).clamp(-clip_eps, clip_eps)
                v_loss1 = _huber_loss(t_ret_norm[:, mb] - val_norm, delta=10.0)
                v_loss2 = _huber_loss(t_ret_norm[:, mb] - v_clipped, delta=10.0)
                v_loss = (torch.max(v_loss1, v_loss2) * act_m).sum() / denom

                ent_loss = (ent * act_m).sum() / denom
                if upd <= warmup_critic_updates:
                    loss = value_loss_coef * v_loss
                else:
                    loss = pg_loss + value_loss_coef * v_loss - entropy_coef * ent_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

                with torch.no_grad():
                    approx_kl = (((ratio - 1.0) - log_ratio) * act_m).sum() / denom
                    last_pg_loss = float(pg_loss.item())
                    last_v_loss = float(v_loss.item())
                    last_ent = float(ent_loss.item())
                    last_kl = float(approx_kl.item())

        if upd == 1 or upd % log_interval_updates == 0 or upd == num_updates:
            elapsed = time.time() - t0
            fps = total_steps_done / max(1e-3, elapsed)
            wr = float(np.mean(recent_wins)) if recent_wins else 0.0
            mr = float(np.mean(recent_rets)) if recent_rets else 0.0
            bd_snap = {}
            if recent_bds:
                for bk in ("engage_spread", "focus_conc", "move_ratio", "kite_ratio"):
                    bd_snap[bk] = round(float(np.mean([b[bk] for b in recent_bds])), 3)
            rec = dict(
                update=upd,
                env_steps=int(total_steps_done),
                elapsed_s=round(elapsed, 1),
                fps=round(fps, 1),
                train_win_rate=round(wr, 4),
                train_return=round(mr, 3),
                pg_loss=round(last_pg_loss, 4),
                v_loss=round(last_v_loss, 4),
                entropy=round(last_ent, 4),
                approx_kl=round(last_kl, 4),
                shaping_abs_per_step=round(shaping_abs_sum / max(1, cur_steps_this_upd), 5),
                bd_recent=bd_snap,
            )
            history.append(rec)
            print(
                f"[{skill_name}] upd={upd}/{num_updates} steps={total_steps_done} "
                f"fps={fps:.0f} wr={wr*100:.1f}% ret={mr:.2f} ent={last_ent:.3f} kl={last_kl:.4f} "
                f"bd={bd_snap}",
                flush=True,
            )

        if save_every_updates > 0 and upd % save_every_updates == 0 and upd < num_updates:
            tmp_res = save_dir / "resume_state.tmp.pt"
            torch.save(
                dict(
                    arch=arch,
                    model_state=model.state_dict(),
                    opt_state=optimizer.state_dict(),
                    next_upd=upd + 1,
                    total_steps_done=int(total_steps_done),
                    history=history,
                ),
                tmp_res,
            )
            tmp_res.replace(resume_path)

    if resume_path.exists():
        try:
            resume_path.unlink()
        except Exception:
            pass

    ckpt_path = save_dir / "model_final.pt"
    meta = dict(
        skill_name=skill_name,
        race=vec_env.race,
        regime=regime,
        seed=seed,
        env_steps_trained=int(total_steps_done),
        init_ckpt=str(init_ckpt) if init_ckpt else None,
        reward_expr=reward_expr,
        reward_step_cap=reward_step_cap,
        reward_ep_cap=reward_ep_cap,
        anneal_end_frac=anneal_end_frac,
        contract_meta=contract_meta or {},
        final_train_win_rate=round(float(np.mean(recent_wins)), 4) if recent_wins else 0.0,
        elapsed_s=round(time.time() - t0, 1),
    )
    model.save(ckpt_path, metadata=meta)
    (save_dir / "train_log.json").write_text(
        json.dumps(dict(meta=meta, history=history), indent=2),
        encoding="utf-8",
    )
    return dict(ckpt_path=str(ckpt_path), meta=meta, history=history)


def collect_and_distill_llm_prior(
    vec_env: SubprocSMACVecEnv,
    save_dir: Path,
    n_demo_episodes: int = 200,
    regime: str = "in_dist",
    seed: int = 101,
    device: torch.device = torch.device("cuda"),
    hidden_dim: int = 128,
    bc_epochs: int = 25,
    bc_lr: float = 1e-3,
    gamma: float = 0.99,
    arch: str = "entity",
    bc_temperature: float = 1.5,
    patience: int = 5,
) -> Dict[str, Any]:
    """Collect real SMACv2 trajectories from the zero-RL LLMOnlyPolicyRunner and distill into a GRU init.

    Every single environment step spent collecting demos is counted and returned as `env_steps_used`
    so the parent caller strictly deducts it from the total 400K budget (100% fair accounting!).
    Also pre-fits the CTDE Critic + ValueNorm on Monte-Carlo returns to prevent early PPO value shock.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = save_dir / "model_final.pt"
    log_path = save_dir / "bc_log.json"
    if ckpt_path.exists() and log_path.exists():
        log = json.loads(log_path.read_text(encoding="utf-8"))
        print(f"[CACHE] LLM-Prior BC init already exists ({ckpt_path}, demo_steps={log['env_steps_used']})", flush=True)
        return dict(ckpt_path=str(ckpt_path), **log)

    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    n_envs = vec_env.n_envs
    n_agents = vec_env.n_agents
    n_actions = vec_env.n_actions
    obs_dim = vec_env.obs_shape
    state_dim = vec_env.state_shape

    vec_env.set_regime(regime, seed=seed * 53 + 7)
    obs_np, state_np, avail_np, _ = vec_env.reset_all()
    teacher = LLMOnlyPolicyRunner(race=vec_env.race, n_agents=n_agents)

    cur_ep: List[Dict[str, List[Any]]] = [
        dict(obs=[], state=[], avail=[], last_act=[], act=[], active=[], rew=[])
        for _ in range(n_envs)
    ]
    last_act_np = np.zeros((n_envs, n_agents, n_actions), dtype=np.float32)

    episodes: List[Dict[str, np.ndarray]] = []
    wins = 0
    total_env_steps = 0
    env_idx_all = list(range(n_envs))

    while len(episodes) < n_demo_episodes:
        acts_np = teacher.act(obs_np, avail_np, env_idx_all, deterministic=True)
        next_obs, next_state, next_avail, rew_np, done_np, info_list = vec_env.step_auto(acts_np)
        total_env_steps += n_envs

        for w in range(n_envs):
            st_rep = np.broadcast_to(state_np[w : w + 1], (n_agents, state_dim)).copy()
            active = (np.sum(avail_np[w, :, 1:], axis=-1) > 0.5).astype(np.float32)
            cur_ep[w]["obs"].append(obs_np[w].copy())
            cur_ep[w]["state"].append(st_rep)
            cur_ep[w]["avail"].append(avail_np[w].copy())
            cur_ep[w]["last_act"].append(last_act_np[w].copy())
            cur_ep[w]["act"].append(acts_np[w].copy())
            cur_ep[w]["active"].append(active)
            cur_ep[w]["rew"].append(float(rew_np[w]))

            oh = np.zeros((n_agents, n_actions), dtype=np.float32)
            oh[np.arange(n_agents), acts_np[w]] = 1.0
            last_act_np[w] = oh

            if done_np[w]:
                if len(episodes) < n_demo_episodes:
                    T_ep = len(cur_ep[w]["rew"])
                    rews = np.asarray(cur_ep[w]["rew"], dtype=np.float32)
                    mc_ret = np.zeros(T_ep, dtype=np.float32)
                    g = 0.0
                    for t in reversed(range(T_ep)):
                        g = rews[t] + gamma * g
                        mc_ret[t] = g
                    episodes.append(dict(
                        obs=np.stack(cur_ep[w]["obs"], axis=0),
                        state=np.stack(cur_ep[w]["state"], axis=0),
                        avail=np.stack(cur_ep[w]["avail"], axis=0),
                        last_act=np.stack(cur_ep[w]["last_act"], axis=0),
                        act=np.stack(cur_ep[w]["act"], axis=0),
                        active=np.stack(cur_ep[w]["active"], axis=0),
                        mc_ret=np.broadcast_to(mc_ret[:, None], (T_ep, n_agents)).copy(),
                    ))
                    if info_list[w].get("battle_won", False):
                        wins += 1
                cur_ep[w] = dict(obs=[], state=[], avail=[], last_act=[], act=[], active=[], rew=[])
                last_act_np[w] = 0.0

        obs_np, state_np, avail_np = next_obs, next_state, next_avail

    # Pad episodes to batch tensor (T_max, N_ep * n_agents, ...) for clean recurrent BC + critic pretrain
    T_max = max(ep["obs"].shape[0] for ep in episodes)
    N_ep = len(episodes)
    B = N_ep * n_agents

    b_obs = np.zeros((T_max, N_ep, n_agents, obs_dim), dtype=np.float32)
    b_state = np.zeros((T_max, N_ep, n_agents, state_dim), dtype=np.float32)
    b_avail = np.ones((T_max, N_ep, n_agents, n_actions), dtype=np.float32)
    b_la = np.zeros((T_max, N_ep, n_agents, n_actions), dtype=np.float32)
    b_act = np.zeros((T_max, N_ep, n_agents), dtype=np.int64)
    b_active = np.zeros((T_max, N_ep, n_agents), dtype=np.float32)
    b_ret = np.zeros((T_max, N_ep, n_agents), dtype=np.float32)

    for e_i, ep in enumerate(episodes):
        L = ep["obs"].shape[0]
        b_obs[:L, e_i] = ep["obs"]
        b_state[:L, e_i] = ep["state"]
        b_avail[:L, e_i] = ep["avail"]
        b_la[:L, e_i] = ep["last_act"]
        b_act[:L, e_i] = ep["act"]
        b_active[:L, e_i] = ep["active"]
        b_ret[:L, e_i] = ep["mc_ret"]

    aid_base = np.broadcast_to(
        np.eye(n_agents, dtype=np.float32)[None, None, :, :],
        (T_max, N_ep, n_agents, n_agents),
    ).copy()

    t_obs = torch.as_tensor(b_obs.reshape(T_max, B, obs_dim), device=device)
    t_state = torch.as_tensor(b_state.reshape(T_max, B, state_dim), device=device)
    t_avail = torch.as_tensor(b_avail.reshape(T_max, B, n_actions), device=device)
    t_la = torch.as_tensor(b_la.reshape(T_max, B, n_actions), device=device)
    t_aid = torch.as_tensor(aid_base.reshape(T_max, B, n_agents), device=device)
    t_act = torch.as_tensor(b_act.reshape(T_max, B), device=device)
    t_active = torch.as_tensor(b_active.reshape(T_max, B), device=device)
    t_ret = torch.as_tensor(b_ret.reshape(T_max, B), device=device)

    model = make_model(arch=arch, race=vec_env.race,
        obs_dim=obs_dim, state_dim=state_dim, n_actions=n_actions, n_agents=n_agents, hidden_dim=hidden_dim
    ).to(device)

    from .distillation import distill
    bc_metrics = distill(model, dict(obs=t_obs, state=t_state, avail=t_avail, la=t_la,
                                    aid=t_aid, act=t_act, active=t_active, ret=t_ret),
                         n_agents, epochs=bc_epochs, lr=bc_lr, temperature=bc_temperature,
                         patience=patience, seed=seed)
    final_acc = float(bc_metrics["validation_action_acc"])
    final_bc_loss = float(bc_metrics["validation_ce"])
    final_v_loss = float(bc_metrics["validation_v_loss"])

    elapsed = time.time() - t0
    info = dict(
        **bc_metrics,
        arch=arch,
        env_steps_used=int(total_env_steps),
        n_demo_episodes=int(N_ep),
        demo_win_rate=round(wins / max(1, N_ep), 4),
        bc_action_acc=round(final_acc, 4),
        bc_loss=round(final_bc_loss, 4),
        v_loss=round(final_v_loss, 4),
        elapsed_s=round(elapsed, 1),
    )
    model.save(ckpt_path, metadata=dict(skill_name="llm_prior_bc_init", **info))
    log_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(
        f"[LLM-Prior BC] collected {N_ep} eps ({total_env_steps} real env steps, teacher WR={wins/N_ep*100:.1f}%), "
        f"BC acc={final_acc*100:.1f}%, v_loss={final_v_loss:.3f} ({elapsed:.1f}s)",
        flush=True,
    )
    return dict(ckpt_path=str(ckpt_path), **info)
