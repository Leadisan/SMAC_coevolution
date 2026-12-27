"""BiCoSkill V4 Modular Sub-Skills (Independent Short-Horizon Contracts + True Role Assignment).

Three orthogonal tactical sub-skills + RoleAwareCoordinatorRunner:
  - omega_1: low_damage_regroup  (opening formation for dispersed spawns; H=24, native_reward=0)
  - omega_2: anti_splash_fanout  (opening radial fan-out for clumped rare/Colossus spawns; H=12, native_reward=0)
  - omega_3: role_split_peel     (mid-battle per-agent role assignment: PEEL low-HP ranged vs COVER healthy allies; H=12, native_reward=0)
  - omega_c: entity_focus_combat (upgraded EntityAttnV4ActorCritic post-handover engagement controller)
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from paper_coev.coev_options.options import (
    OptionSubprocVecEnv,
    RegroupTask,
    extract_ally_xy_vit,
    rally_goal_from_xy,
)
from paper_coev.networks import LLMOnlyPolicyRunner, SinglePolicyRunner
from paper_coev.protocol import case_to_spec
from paper_coev.vec_env import (
    SMACv2EpisodeFactory,
    classify_opening_regime,
    extract_public_step_info,
    get_obs_layout,
    wilson_ci,
)


def _pairwise_min_dist(xy: np.ndarray, alive: np.ndarray) -> float:
    pts = xy[alive]
    if len(pts) < 2:
        return 10.0
    diff = pts[:, None, :] - pts[None, :, :]
    d = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(d, 999.0)
    return float(d.min())


def _extract_unit_types(obs: np.ndarray, race: str = "protoss") -> np.ndarray:
    lay = get_obs_layout(race, obs.shape[0])
    own_s = lay["own_start"]
    has_sh = lay["has_shield"]
    tbits = obs[:, own_s + 3 + has_sh : own_s + 6 + has_sh]
    return np.argmax(tbits, axis=-1)


def _nearest_visible_enemy_per_agent(obs: np.ndarray, race: str = "protoss") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (min_dist_norm, rel_x, rel_y) to closest visible enemy per agent from strictly local obs."""
    n = obs.shape[0]
    lay = get_obs_layout(race, n)
    en_s, ef = lay["enemy_start"], lay["enemy_feat"]
    en = obs[:, en_s : en_s + n * ef].reshape(n, n, ef)
    dists = en[:, :, 1].astype(np.float64)
    vis = (en[:, :, 1] > 1e-6) | (en[:, :, 4] > 1e-6) | (en[:, :, 0] > 0.5)
    min_d = np.full(n, 2.0, dtype=np.float64)
    rx = np.zeros(n, dtype=np.float64)
    ry = np.zeros(n, dtype=np.float64)
    for i in range(n):
        idx = np.where(vis[i])[0]
        if len(idx) > 0:
            j = idx[int(np.argmin(dists[i, idx]))]
            min_d[i] = float(dists[i, j])
            rx[i] = float(en[i, j, 2])
            ry[i] = float(en[i, j, 3])
    return min_d, rx, ry


# ---------------------------------------------------------------------------
# Sub-Skill 2: Anti-Splash Fan-Out (H=12, native_reward=0, goal_dim=6)
# ---------------------------------------------------------------------------

class AntiSplashFanoutTask:
    """Short-horizon anti-splash arc formation contract for clumped rare/Colossus fights.

    Assigns each ally a non-overlapping radial arc target (spacing >= 2.4 around team centroid)
    so enemy Colossus splash beams cannot hit multiple allies simultaneously, while rewarding
    keeping enemies shootable and preserving vitality.
    """

    def __init__(
        self,
        obs: np.ndarray,
        race: str = "protoss",
        horizon: int = 12,
        target_min_sep: float = 2.2,
        min_health: float = 0.78,
    ):
        self.race = race
        self.horizon = int(horizon)
        self.target_min_sep = float(target_min_sep)
        self.min_health = float(min_health)
        self.n_agents = int(obs.shape[0])

        xy, vit, alive = extract_ally_xy_vit(obs, race)
        center = xy[alive].mean(axis=0) if alive.any() else np.array([16.0, 16.0])
        # Assign distinct evenly spaced arc slots at radius 2.6 around centroid (sorted by angle to minimize crossings)
        angles = np.arctan2(xy[:, 1] - center[1], xy[:, 0] - center[0])
        order = np.argsort(angles)
        slot_targets = np.zeros_like(xy)
        ring_r = 2.6
        for rank, agent_i in enumerate(order):
            theta = (2.0 * math.pi * rank) / max(1, self.n_agents)
            slot_targets[agent_i] = np.clip(
                center + np.array([ring_r * math.cos(theta), ring_r * math.sin(theta)]),
                [1.5, 1.5], [30.5, 30.5],
            )
        self.slot_targets = slot_targets
        self.center = center
        self.t = 0
        self.streak = 0
        self.total_mdrop = 0
        self.prev_vit = vit.copy()
        self.previous = self.measure(obs)
        self.initial = dict(self.previous)

    def measure(self, obs: np.ndarray) -> Dict[str, Any]:
        xy, vit, alive = extract_ally_xy_vit(obs, self.race)
        min_sep = _pairwise_min_dist(xy, alive)
        slot_dist = np.linalg.norm(xy - self.slot_targets, axis=1)
        slot_dist = np.where(alive, slot_dist, 16.0)
        return dict(
            alive=int(alive.sum()),
            health=float(vit.mean()),
            min_sep=float(min_sep),
            slot_deficit=float(np.maximum(slot_dist - 1.0, 0.0).mean() / 8.0),
        )

    def observe(self, obs: np.ndarray) -> np.ndarray:
        xy, _, _ = extract_ally_xy_vit(obs, self.race)
        n = obs.shape[0]
        extra = np.column_stack([
            (self.slot_targets[:, 0] - xy[:, 0]) / 8.0,
            (self.slot_targets[:, 1] - xy[:, 1]) / 8.0,
            self.slot_targets[:, 0] / 32.0,
            self.slot_targets[:, 1] / 32.0,
            np.full(n, max(0.0, (self.horizon - self.t) / max(1, self.horizon))),
            np.zeros(n),  # role channel = 0 for symmetric fan-out
        ]).astype(np.float32)
        return np.concatenate([obs, extra], axis=-1)

    def state(self, state: np.ndarray) -> np.ndarray:
        extra = np.array(
            [self.center[0] / 32.0, self.center[1] / 32.0, max(0.0, (self.horizon - self.t) / max(1, self.horizon))],
            dtype=np.float32,
        )
        return np.concatenate([state, extra], axis=-1)

    def advance(self, obs: np.ndarray, avail: np.ndarray, actions: Optional[np.ndarray] = None, native_done: bool = False) -> Tuple[float, bool, Dict[str, Any]]:
        self.t += 1
        xy, vit, alive = extract_ally_xy_vit(obs, self.race)
        dropped = int(np.sum((self.prev_vit - vit) > 0.04))
        mdrop = 1 if dropped >= 2 else 0
        self.total_mdrop += mdrop
        self.prev_vit = vit.copy()

        m = self.measure(obs)
        eligible = (m["alive"] == self.n_agents) and (m["health"] >= self.min_health)
        spread_ok = m["min_sep"] >= self.target_min_sep
        self.streak = self.streak + 1 if (eligible and spread_ok) else 0
        success = self.streak >= 2
        failed = (not success) and ((not eligible) or native_done or (self.t >= self.horizon))
        done = success or failed

        sep_prog = 2.0 * (min(m["min_sep"], 3.0) - min(self.previous["min_sep"], 3.0))
        slot_prog = 2.5 * (self.previous["slot_deficit"] - m["slot_deficit"])
        hp_cost = 3.0 * max(0.0, self.previous["health"] - m["health"])
        # Bonus if units keep firing while maintaining separation
        fire_bonus = 0.0
        if actions is not None:
            atk_frac = float(np.mean(np.asarray(actions) >= 6))
            fire_bonus = 0.15 * atk_frac
        reward = sep_prog + slot_prog + fire_bonus - hp_cost - 0.35 * mdrop - 0.02 + (2.0 if success else 0.0) - (1.0 if failed else 0.0)
        reason = (
            "success" if success else
            "casualty" if m["alive"] < self.n_agents else
            "health_limit" if m["health"] < self.min_health else
            "native_terminal" if native_done else
            "timeout" if failed else "active"
        )
        self.previous = m
        return float(reward), bool(done), dict(
            **m,
            total_mdrop=int(self.total_mdrop),
            skill_success=bool(success),
            skill_steps=int(self.t),
            reason=reason,
            initial=self.initial,
        )


class AntiSplashFanoutEnv:
    """Short-horizon vectorized env for training omega_2 (anti_splash_fanout) with native_reward=0."""

    def __init__(self, vec: OptionSubprocVecEnv):
        self.vec = vec
        self.obs_shape = vec.obs_shape + 6
        self.state_shape = vec.state_shape + 3
        self.n_envs = vec.n_envs
        self.n_agents = vec.n_agents
        self.n_actions = vec.n_actions
        self.race = vec.race
        self.episode_limit = 12
        self.tasks: List[Optional[AntiSplashFanoutTask]] = [None] * self.n_envs
        self.factories: List[SMACv2EpisodeFactory] = []
        self.steps = 0

    def set_regime(self, regime: str, seed: int) -> None:
        self.vec.set_regime(regime, seed)
        self.factories = [
            SMACv2EpisodeFactory(race=self.race, regime="pure_surrounded", n_units=self.n_agents, seed=seed + 10007 * (i + 1))
            for i in range(self.n_envs)
        ]

    def _next_clumped_rare_spec(self, i: int) -> Dict[str, Any]:
        for _ in range(96):
            sp = self.factories[i].next_spec()
            if sp["meta"]["rare_count"] >= 1:
                return sp
        return self.factories[i].next_spec()

    def reset_all(self):
        specs = [self._next_clumped_rare_spec(i) for i in range(self.n_envs)]
        o, s, a, m = self.vec.reset_all(specs)
        self.tasks = [AntiSplashFanoutTask(o[i], race=self.race) for i in range(self.n_envs)]
        return (
            np.stack([t.observe(o[i]) for i, t in enumerate(self.tasks)]),
            np.stack([t.state(s[i]) for i, t in enumerate(self.tasks)]),
            a, m,
        )

    def step_auto(self, actions: np.ndarray):
        for c, act in zip(self.vec.parents, actions):
            c.send(("step", [int(x) for x in act]))
        results = [c.recv() for c in self.vec.parents]
        out_o, out_s, out_a, out_r, out_d, out_info = [], [], [], [], [], []
        to_reset = []
        for i, (o, s, a, _nr, ndone, _inf) in enumerate(results):
            self.steps += 1
            r, d, rec = self.tasks[i].advance(o, a, actions[i], native_done=bool(ndone))
            info = {}
            if d:
                info = dict(skill_success=rec["skill_success"], battle_won=rec["skill_success"])
                self.vec.parents[i].send(("reset", self._next_clumped_rare_spec(i)))
                to_reset.append(i)
            out_o.append(o); out_s.append(s); out_a.append(a); out_r.append(r); out_d.append(d); out_info.append(info)
        for i in to_reset:
            o, s, a, _ = self.vec.parents[i].recv()
            out_o[i], out_s[i], out_a[i] = o, s, a
            self.tasks[i] = AntiSplashFanoutTask(o, race=self.race)
        return (
            np.stack([self.tasks[i].observe(out_o[i]) for i in range(self.n_envs)]),
            np.stack([self.tasks[i].state(out_s[i]) for i in range(self.n_envs)]),
            np.stack(out_a), np.asarray(out_r, np.float32), np.asarray(out_d, bool), out_info,
        )


# ---------------------------------------------------------------------------
# Sub-Skill 3: Per-Agent Role-Split Peel & Cover (H=12, native_reward=0, goal_dim=6)
# ---------------------------------------------------------------------------

class RoleSplitPeelTask:
    """True role-assignment mid-battle option:
      - Role 1 (PEEL): Threatened low-HP ranged/Colossus ally -> pull back to safety without dying.
      - Role 0 (COVER): Healthy teammates -> maintain focus fire on enemy threat while PEEL repositions.
    """

    def __init__(self, obs: np.ndarray, race: str = "protoss", horizon: int = 12, peel_hp_thresh: float = 0.65):
        self.race = race
        self.horizon = int(horizon)
        self.peel_hp_thresh = float(peel_hp_thresh)
        self.n_agents = int(obs.shape[0])
        self.t = 0

        xy, vit, alive = extract_ally_xy_vit(obs, race)
        utypes = _extract_unit_types(obs, race)
        min_d, rx, ry = _nearest_visible_enemy_per_agent(obs, race)
        # Assign role=1 (PEEL) to threatened ranged/Colossus (type 0=stalker, 2=colossus)
        is_ranged = (utypes == 0) | (utypes == 2)
        peel_mask = alive & is_ranged & (vit < self.peel_hp_thresh) & (min_d < 0.70)
        if not peel_mask.any():
            # Fallback: lowest vitality alive ranged unit
            cand = np.where(alive & is_ranged)[0]
            if len(cand) > 0:
                peel_mask[cand[int(np.argmin(vit[cand]))]] = True
        self.peel_mask = peel_mask
        self.peel_ids = np.where(peel_mask)[0].tolist()
        self.cover_ids = np.where(alive & (~peel_mask))[0].tolist()
        self.init_peel_sep = float(min_d[self.peel_ids].mean()) if self.peel_ids else 1.0
        self.prev_peel_sep = self.init_peel_sep
        self.prev_peel_vit = float(vit[self.peel_ids].mean()) if self.peel_ids else 1.0
        self.cover_attack_steps = 0
        self.total_steps_with_cover = 0

    def observe(self, obs: np.ndarray) -> np.ndarray:
        xy, vit, alive = extract_ally_xy_vit(obs, self.race)
        min_d, rx, ry = _nearest_visible_enemy_per_agent(obs, self.race)
        n = obs.shape[0]
        # Goal vector: PEEL points AWAY from enemy (-rx, -ry); COVER points TOWARD enemy (+rx, +ry)
        role = self.peel_mask.astype(np.float32)
        sign = np.where(self.peel_mask, -1.0, 1.0)
        gx = sign * rx
        gy = sign * ry
        extra = np.column_stack([
            gx, gy,
            min_d,
            vit,
            np.full(n, max(0.0, (self.horizon - self.t) / max(1, self.horizon))),
            role,
        ]).astype(np.float32)
        return np.concatenate([obs, extra], axis=-1)

    def state(self, state: np.ndarray) -> np.ndarray:
        extra = np.array([
            float(len(self.peel_ids)) / max(1, self.n_agents),
            self.prev_peel_vit,
            max(0.0, (self.horizon - self.t) / max(1, self.horizon)),
        ], dtype=np.float32)
        return np.concatenate([state, extra], axis=-1)

    def advance(self, obs: np.ndarray, actions: Optional[np.ndarray] = None, native_done: bool = False) -> Tuple[float, bool, Dict[str, Any]]:
        self.t += 1
        _xy, vit, alive = extract_ally_xy_vit(obs, self.race)
        min_d, _, _ = _nearest_visible_enemy_per_agent(obs, self.race)

        peel_alive = all(bool(alive[i]) for i in self.peel_ids) if self.peel_ids else True
        cur_sep = float(min_d[self.peel_ids].mean()) if (self.peel_ids and peel_alive) else 0.0
        cur_pvit = float(vit[self.peel_ids].mean()) if (self.peel_ids and peel_alive) else 0.0

        cover_atk = 0.0
        if actions is not None and self.cover_ids:
            alive_cov = [i for i in self.cover_ids if alive[i]]
            if alive_cov:
                cover_atk = float(np.mean([int(actions[i]) >= 6 for i in alive_cov]))
                self.total_steps_with_cover += 1
                if cover_atk >= 0.5:
                    self.cover_attack_steps += 1

        sep_gain = cur_sep - self.prev_peel_sep
        pvit_loss = max(0.0, self.prev_peel_vit - cur_pvit)
        self.prev_peel_sep = cur_sep
        self.prev_peel_vit = cur_pvit

        # Success: PEEL unit survives full window or reaches safe separation >= 0.72 while cover units engage!
        safe_reached = peel_alive and (cur_sep >= 0.72) and (self.t >= 4)
        survived_window = peel_alive and (self.t >= self.horizon)
        success = (safe_reached or survived_window) and (not native_done)
        failed = (not peel_alive) or (native_done and not success)
        done = success or failed

        reward = 2.0 * sep_gain + 0.35 * cover_atk - 4.0 * pvit_loss + (2.0 if success else 0.0) - (2.0 if not peel_alive else 0.0)
        reason = "success" if success else ("peel_died" if not peel_alive else ("native_terminal" if native_done else "active"))
        return float(reward), bool(done), dict(
            skill_success=bool(success),
            peel_alive=bool(peel_alive),
            peel_sep=round(cur_sep, 3),
            cover_fire_rate=round(self.cover_attack_steps / max(1, self.total_steps_with_cover), 3),
            skill_steps=int(self.t),
            reason=reason,
        )


class RoleSplitPeelEnv:
    """Generates authentic mid-battle threat states (by running base combat until a ranged unit is threatened)
    and trains omega_3 (role_split_peel) purely on its short-horizon role-split reward."""

    def __init__(self, vec: OptionSubprocVecEnv, warmup_runner: Optional[LLMOnlyPolicyRunner] = None):
        self.vec = vec
        self.warmup_runner = warmup_runner or LLMOnlyPolicyRunner(race=vec.race, n_agents=vec.n_agents)
        self.obs_shape = vec.obs_shape + 6
        self.state_shape = vec.state_shape + 3
        self.n_envs = vec.n_envs
        self.n_agents = vec.n_agents
        self.n_actions = vec.n_actions
        self.race = vec.race
        self.episode_limit = 12
        self.tasks: List[Optional[RoleSplitPeelTask]] = [None] * self.n_envs
        self.factories: List[SMACv2EpisodeFactory] = []
        self.warmup_steps = 0
        self.skill_steps = 0

    def set_regime(self, regime: str, seed: int) -> None:
        self.vec.set_regime(regime, seed)
        self.factories = [
            SMACv2EpisodeFactory(race=self.race, regime="in_dist", n_units=self.n_agents, seed=seed + 10007 * (i + 1))
            for i in range(self.n_envs)
        ]

    def _next_ranged_spec(self, i: int) -> Dict[str, Any]:
        for _ in range(48):
            sp = self.factories[i].next_spec()
            if any(u in ("stalker", "colossus") for u in sp["ally_team"]):
                return sp
        return self.factories[i].next_spec()

    def _roll_to_threat(self, i: int, o: np.ndarray, s: np.ndarray, a: np.ndarray):
        """Advance an episode using simple prior until a ranged ally is threatened (vit < 0.70, enemy < 0.70)."""
        for _attempt in range(3):
            cur_o, cur_s, cur_a = o, s, a
            for _step in range(35):
                _xy, vit, alive = extract_ally_xy_vit(cur_o, self.race)
                ut = _extract_unit_types(cur_o, self.race)
                md, _, _ = _nearest_visible_enemy_per_agent(cur_o, self.race)
                is_r = (ut == 0) | (ut == 2)
                if int(alive.sum()) >= 3 and np.any(alive & is_r & (vit < 0.72) & (md < 0.70)):
                    return cur_o, cur_s, cur_a
                acts = self.warmup_runner.act(cur_o[None], cur_a[None], [0], deterministic=True)[0]
                self.vec.parents[i].send(("step", [int(x) for x in acts]))
                no, ns, na, _nr, ndone, _inf = self.vec.parents[i].recv()
                self.warmup_steps += 1
                if ndone or ns is None:
                    self.vec.parents[i].send(("reset", self._next_ranged_spec(i)))
                    o, s, a, _ = self.vec.parents[i].recv()
                    break
                cur_o, cur_s, cur_a = no, ns, na
            else:
                return cur_o, cur_s, cur_a
        return o, s, a

    def reset_all(self):
        specs = [self._next_ranged_spec(i) for i in range(self.n_envs)]
        o, s, a, m = self.vec.reset_all(specs)
        out_o, out_s, out_a = [], [], []
        for i in range(self.n_envs):
            oi, si, ai = self._roll_to_threat(i, o[i], s[i], a[i])
            self.tasks[i] = RoleSplitPeelTask(oi, race=self.race)
            out_o.append(self.tasks[i].observe(oi))
            out_s.append(self.tasks[i].state(si))
            out_a.append(ai)
        return np.stack(out_o), np.stack(out_s), np.stack(out_a), m

    def step_auto(self, actions: np.ndarray):
        for c, act in zip(self.vec.parents, actions):
            c.send(("step", [int(x) for x in act]))
        results = [c.recv() for c in self.vec.parents]
        out_o, out_s, out_a, out_r, out_d, out_info = [], [], [], [], [], []
        for i, (o, s, a, _nr, ndone, _inf) in enumerate(results):
            self.skill_steps += 1
            r, d, rec = self.tasks[i].advance(o, actions[i], native_done=bool(ndone))
            if d:
                self.vec.parents[i].send(("reset", self._next_ranged_spec(i)))
                no, ns, na, _ = self.vec.parents[i].recv()
                no, ns, na = self._roll_to_threat(i, no, ns, na)
                self.tasks[i] = RoleSplitPeelTask(no, race=self.race)
                out_o.append(self.tasks[i].observe(no))
                out_s.append(self.tasks[i].state(ns))
                out_a.append(na)
                out_r.append(r)
                out_d.append(True)
                out_info.append(dict(skill_success=rec["skill_success"], battle_won=rec["skill_success"]))
            else:
                out_o.append(self.tasks[i].observe(o))
                out_s.append(self.tasks[i].state(s))
                out_a.append(a)
                out_r.append(r)
                out_d.append(False)
                out_info.append({})
        return np.stack(out_o), np.stack(out_s), np.stack(out_a), np.asarray(out_r, np.float32), np.asarray(out_d, bool), out_info


# ---------------------------------------------------------------------------
# V4 Combat Training Environment (Exact Handover Alignment with Deployed Coordinator)
# ---------------------------------------------------------------------------

class V4CombatEnv:
    """Trains omega_combat WITH admitted Phase-1 opening options (regroup on spread, fanout on rare compact)."""

    def __init__(
        self,
        vec: OptionSubprocVecEnv,
        regroup_model: Optional[torch.nn.Module] = None,
        fanout_model: Optional[torch.nn.Module] = None,
        device: torch.device = torch.device("cuda"),
        vitality_potential_weight: float = 1.5,
        early_contact_handover: bool = True,
        gamma: float = 0.99,
    ):
        self.vec = vec
        self.regroup_model = regroup_model
        self.fanout_model = fanout_model
        self.device = device
        self.vit_w = float(vitality_potential_weight)
        self.early_contact_handover = bool(early_contact_handover)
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
        self.pre_option_steps = 0
        self.combat_steps = 0

    def set_regime(self, regime: str, seed: int) -> None:
        self.vec.set_regime(regime, seed)
        self.factories = [
            SMACv2EpisodeFactory(race=self.race, regime=regime, n_units=self.n_agents, seed=seed + 10007 * (i + 1))
            for i in range(self.n_envs)
        ]

    def _phi(self, obs: np.ndarray) -> float:
        if self.vit_w <= 0.0:
            return 0.0
        _, vit, _ = extract_ally_xy_vit(obs, self.race)
        return self.vit_w * float(vit.mean())

    @torch.no_grad()
    def _advance_opening_options(self, i: int, obs: np.ndarray, state: np.ndarray, avail: np.ndarray):
        for _retry in range(4):
            info0 = extract_public_step_info(obs, avail, self.race)
            op = classify_opening_regime(info0)
            xy, _, alive = extract_ally_xy_vit(obs, self.race)
            max_d = float(np.linalg.norm(xy - rally_goal_from_xy(xy), axis=1).max())
            min_sep = _pairwise_min_dist(xy, alive)

            # Match exact deployed opening policy: spread -> regroup; clumped compact_with_rare -> fanout
            chosen_mode = None
            if self.regroup_model is not None and op["spawn_layout"] == "spread" and max_d >= 7.0:
                chosen_mode = "regroup"
            elif self.fanout_model is not None and op["spawn_layout"] == "compact" and op["rare_count"] >= 1 and min_sep < 2.2:
                chosen_mode = "fanout"

            if chosen_mode is None:
                return obs, state, avail

            model = self.regroup_model if chosen_mode == "regroup" else self.fanout_model
            task = RegroupTask(obs, race=self.race) if chosen_mode == "regroup" else AntiSplashFanoutTask(obs, race=self.race)
            h = torch.zeros(1, self.n_agents, model.hidden_dim, device=self.device)
            la = torch.zeros(self.n_agents, self.n_actions, device=self.device)
            aid = torch.eye(self.n_agents, device=self.device)
            cur_o, cur_s, cur_a = obs, state, avail
            model.eval()
            native_done = False
            while True:
                go = torch.as_tensor(task.observe(cur_o), dtype=torch.float32, device=self.device)
                av = torch.as_tensor(cur_a, dtype=torch.float32, device=self.device)
                acts, _, _, h, _ = model.act_step(go, av, la, aid, h, deterministic=True)
                la = F.one_hot(acts, num_classes=self.n_actions).float()
                acts_np = acts.cpu().numpy()
                self.vec.parents[i].send(("step", [int(x) for x in acts_np]))
                cur_o, cur_s, cur_a, _nr, ndone, _inf = self.vec.parents[i].recv()
                self.pre_option_steps += 1
                native_done = bool(ndone)
                if chosen_mode == "regroup":
                    _r, done, rec = task.advance(cur_o, native_done=native_done)
                    if (not done) and self.early_contact_handover:
                        si = extract_public_step_info(cur_o, cur_a, self.race)
                        if rec["max_distance"] <= 5.0 and si["shootable_ally_frac"] >= 0.4:
                            done = True
                else:
                    _r, done, _rec = task.advance(cur_o, cur_a, acts_np, native_done=native_done)
                if done:
                    break
            if not native_done and cur_s is not None:
                return cur_o, cur_s, cur_a
            self.vec.parents[i].send(("reset", self.factories[i].next_spec()))
            obs, state, avail, _ = self.vec.parents[i].recv()
        return obs, state, avail

    def reset_all(self):
        specs = [self.factories[i].next_spec() for i in range(self.n_envs)]
        o, s, a, m = self.vec.reset_all(specs)
        out_o, out_s, out_a = [], [], []
        for i in range(self.n_envs):
            oi, si, ai = self._advance_opening_options(i, o[i], s[i], a[i])
            self.prev_phi[i] = self._phi(oi)
            out_o.append(oi); out_s.append(si); out_a.append(ai)
        return np.stack(out_o), np.stack(out_s), np.stack(out_a), m

    def step_auto(self, actions: np.ndarray):
        for c, act in zip(self.vec.parents, actions):
            c.send(("step", [int(x) for x in act]))
        results = [c.recv() for c in self.vec.parents]
        out_o, out_s, out_a, out_r, out_d, out_info = [], [], [], [], [], []
        for i, (o, s, a, nr, ndone, info) in enumerate(results):
            self.combat_steps += 1
            r = float(nr)
            phi_next = 0.0 if ndone else self._phi(o)
            r += self.gamma * phi_next - self.prev_phi[i]
            self.prev_phi[i] = phi_next
            if ndone:
                won = bool(info.get("battle_won", False))
                self.vec.parents[i].send(("reset", self.factories[i].next_spec()))
                no, ns, na, _ = self.vec.parents[i].recv()
                no, ns, na = self._advance_opening_options(i, no, ns, na)
                self.prev_phi[i] = self._phi(no)
                out_o.append(no); out_s.append(ns); out_a.append(na)
                out_r.append(r); out_d.append(True)
                out_info.append(dict(battle_won=won, skill_success=won))
            else:
                out_o.append(o); out_s.append(s); out_a.append(a)
                out_r.append(r); out_d.append(False); out_info.append({})
        return np.stack(out_o), np.stack(out_s), np.stack(out_a), np.asarray(out_r, np.float32), np.asarray(out_d, bool), out_info


# ---------------------------------------------------------------------------
# Role-Aware Multi-Phase Coordinator Runner (Unified Interface for 2x2 & Ablations)
# ---------------------------------------------------------------------------

class RoleAwareCoordinatorRunner:
    """Executes a structured upper-level coordination plan over modular neural skills:
      - Phase 1A: regroup option (spread openings)
      - Phase 1B: anti_splash_fanout option (clumped with_rare openings)
      - Phase 2:  combat option + mid-battle per-agent role_split_peel interrupt!

    Supports exact training handover semantics (`reset_gru_on_handover=True` or `False`),
    zero runtime LLM API calls, zero global state access, and 5v5 -> 6v6/8v8 zero-shot scaling.
    """

    def __init__(
        self,
        skills: Dict[str, Optional[torch.nn.Module]],
        plan: Dict[str, Any],
        race: str,
        n_envs: int,
        device: torch.device,
    ):
        self.skills = {k: v for k, v in skills.items() if v is not None}
        for m in self.skills.values():
            m.eval()
        self.plan = plan
        self.race = race
        self.n_envs = int(n_envs)
        self.device = device
        self.reset_on_handover = bool(plan.get("reset_gru_on_handover", True))
        self.llm_fallback = LLMOnlyPolicyRunner(race=race, n_agents=5)

        self.n_agents = 5
        self.n_actions = 11
        self._init_buffers(5, 11)

        self.opening_info: List[Dict[str, Any]] = [{} for _ in range(self.n_envs)]
        self.phase: List[str] = ["combat"] * self.n_envs  # 'regroup' | 'fanout' | 'peel' | 'combat'
        self.active_task: List[Any] = [None] * self.n_envs
        self.step_count: List[int] = [0] * self.n_envs
        self.peel_cooldown_until: List[int] = [0] * self.n_envs
        self.peel_triggers: List[int] = [0] * self.n_envs
        self.skill_beats: List[Dict[str, int]] = [{} for _ in range(self.n_envs)]
        self.handover_log: List[List[str]] = [[] for _ in range(self.n_envs)]

    def _init_buffers(self, n_agents: int, n_actions: int) -> None:
        self.n_agents = int(n_agents)
        self.n_actions = int(n_actions)
        self.h = {
            sid: torch.zeros(1, self.n_envs, n_agents, m.hidden_dim, device=self.device)
            for sid, m in self.skills.items()
        }
        self.last_act = torch.zeros(self.n_envs, n_agents, n_actions, device=self.device)
        self.agent_ids = torch.eye(n_agents, device=self.device).unsqueeze(0).expand(self.n_envs, -1, -1)

    def reset_envs(self, env_indices: Sequence[int], obs_batch: np.ndarray, avail_batch: np.ndarray) -> None:
        n_a, n_act = int(obs_batch.shape[-2]), int(avail_batch.shape[-1])
        if (n_a, n_act) != (self.n_agents, self.n_actions):
            self._init_buffers(n_a, n_act)
        self.llm_fallback.reset_envs(env_indices, obs_batch, avail_batch)

        idx = torch.as_tensor(list(env_indices), dtype=torch.long, device=self.device)
        for h in self.h.values():
            h[:, idx, :, :] = 0.0
        self.last_act[idx, :, :] = 0.0

        rg_cfg = self.plan.get("regroup", {})
        fo_cfg = self.plan.get("fanout", {})

        for b_i, w in enumerate(env_indices):
            o0 = obs_batch[b_i]
            info0 = extract_public_step_info(o0, avail_batch[b_i], self.race)
            op = classify_opening_regime(info0)
            xy, _, alive = extract_ally_xy_vit(o0, self.race)
            init_max_d = float(np.linalg.norm(xy - rally_goal_from_xy(xy), axis=1).max())
            init_min_sep = _pairwise_min_dist(xy, alive)
            op["init_max_dist"] = round(init_max_d, 3)
            op["init_min_sep"] = round(init_min_sep, 3)

            self.opening_info[w] = op
            self.step_count[w] = 0
            self.peel_cooldown_until[w] = 0
            self.peel_triggers[w] = 0
            self.skill_beats[w] = {}
            self.handover_log[w] = []
            self.phase[w] = "combat"
            self.active_task[w] = None

            # Upper-level conditional Phase-1 dispatch
            if (
                rg_cfg.get("enabled", False)
                and "regroup" in self.skills
                and op["spawn_layout"] in rg_cfg.get("allowed_layouts", ["spread"])
                and float(rg_cfg.get("min_dist", 7.0)) <= init_max_d <= float(rg_cfg.get("max_dist", 99.0))
            ):
                self.phase[w] = "regroup"
                self.active_task[w] = RegroupTask(
                    o0, race=self.race,
                    horizon=int(rg_cfg.get("horizon", 24)),
                    radius=float(rg_cfg.get("radius", 3.5)),
                    min_health=float(rg_cfg.get("min_health", 0.85)),
                )
            elif (
                fo_cfg.get("enabled", False)
                and "fanout" in self.skills
                and op["spawn_layout"] in fo_cfg.get("allowed_layouts", ["compact"])
                and op["rare_count"] >= int(fo_cfg.get("min_rare", 1))
                and init_min_sep < float(fo_cfg.get("max_init_sep", 2.2))
            ):
                self.phase[w] = "fanout"
                self.active_task[w] = AntiSplashFanoutTask(
                    o0, race=self.race,
                    horizon=int(fo_cfg.get("horizon", 12)),
                    target_min_sep=float(fo_cfg.get("target_min_sep", 2.2)),
                )

    @torch.no_grad()
    def act(self, obs_batch: np.ndarray, avail_batch: np.ndarray, env_indices: Sequence[int], deterministic: bool = True) -> np.ndarray:
        k = len(env_indices)
        idx = torch.as_tensor(list(env_indices), dtype=torch.long, device=self.device)
        rg_cfg = self.plan.get("regroup", {})
        pl_cfg = self.plan.get("peel", {})

        # 1. Advance active option termination & check mid-battle role-split trigger
        for b_i, w in enumerate(env_indices):
            o = obs_batch[b_i]
            a = avail_batch[b_i]
            if self.step_count[w] > 0 and self.phase[w] in ("regroup", "fanout", "peel") and self.active_task[w] is not None:
                if self.phase[w] == "regroup":
                    _r, done, rec = self.active_task[w].advance(o, native_done=False)
                    if (not done) and rg_cfg.get("early_contact_handover", True):
                        si = extract_public_step_info(o, a, self.race)
                        if rec["max_distance"] <= 5.0 and si["shootable_ally_frac"] >= 0.4:
                            done = True
                            rec["reason"] = "early_contact_handover"
                elif self.phase[w] == "fanout":
                    _r, done, rec = self.active_task[w].advance(o, a, None, native_done=False)
                else:
                    _r, done, rec = self.active_task[w].advance(o, None, native_done=False)
                if done:
                    self.handover_log[w].append(f"{self.phase[w]}->{rec['reason']}@{self.step_count[w]}")
                    if self.phase[w] == "peel":
                        self.peel_cooldown_until[w] = self.step_count[w] + int(pl_cfg.get("cooldown", 10))
                    self.phase[w] = "combat"
                    self.active_task[w] = None
                    if self.reset_on_handover and "combat" in self.h:
                        self.h["combat"][:, w, :, :] = 0.0
                        self.last_act[w, :, :] = 0.0

            # Mid-battle role-split peel trigger when in combat phase
            if (
                self.phase[w] == "combat"
                and pl_cfg.get("enabled", False)
                and "peel" in self.skills
                and self.step_count[w] >= self.peel_cooldown_until[w]
                and self.peel_triggers[w] < int(pl_cfg.get("max_triggers", 2))
            ):
                _xy, vit, alive = extract_ally_xy_vit(o, self.race)
                ut = _extract_unit_types(o, self.race)
                md, _, _ = _nearest_visible_enemy_per_agent(o, self.race)
                is_r = (ut == 0) | (ut == 2)
                hp_th = float(pl_cfg.get("hp_thresh", 0.60))
                d_th = float(pl_cfg.get("enemy_dist_thresh", 0.55))
                if int(alive.sum()) >= 3 and np.any(alive & is_r & (vit < hp_th) & (md < d_th)):
                    self.phase[w] = "peel"
                    self.active_task[w] = RoleSplitPeelTask(o, race=self.race, horizon=int(pl_cfg.get("horizon", 10)), peel_hp_thresh=hp_th)
                    self.peel_triggers[w] += 1
                    self.h["peel"][:, w, :, :] = 0.0

        # 2. Execute active skill per env
        chosen_np = np.zeros((k, self.n_agents), dtype=np.int64)
        need_llm_b: List[int] = []
        for b_i, w in enumerate(env_indices):
            ph = self.phase[w]
            av_t = torch.as_tensor(avail_batch[b_i], dtype=torch.float32, device=self.device)
            la_t = self.last_act[w]
            aid_t = self.agent_ids[w]

            if ph in ("regroup", "fanout", "peel") and ph in self.skills and self.active_task[w] is not None:
                go_t = torch.as_tensor(self.active_task[w].observe(obs_batch[b_i]), dtype=torch.float32, device=self.device)
                acts, _, _, hn, _ = self.skills[ph].act_step(go_t, av_t, la_t, aid_t, self.h[ph][:, w], deterministic=deterministic)
                self.h[ph][:, w] = hn
                chosen_np[b_i] = acts.cpu().numpy()
                self.skill_beats[w][ph] = self.skill_beats[w].get(ph, 0) + 1
                # Optional shadow-sync combat GRU only when reset_on_handover is False
                if (not self.reset_on_handover) and "combat" in self.skills:
                    ob_t = torch.as_tensor(obs_batch[b_i], dtype=torch.float32, device=self.device)
                    _, _, _, hc_n, _ = self.skills["combat"].act_step(ob_t, av_t, la_t, aid_t, self.h["combat"][:, w], deterministic=deterministic)
                    self.h["combat"][:, w] = hc_n
            else:
                if "combat" in self.skills:
                    ob_t = torch.as_tensor(obs_batch[b_i], dtype=torch.float32, device=self.device)
                    acts, _, _, hn, _ = self.skills["combat"].act_step(ob_t, av_t, la_t, aid_t, self.h["combat"][:, w], deterministic=deterministic)
                    self.h["combat"][:, w] = hn
                    chosen_np[b_i] = acts.cpu().numpy()
                    self.skill_beats[w]["combat"] = self.skill_beats[w].get("combat", 0) + 1
                else:
                    need_llm_b.append(b_i)
                    self.skill_beats[w]["llm_only"] = self.skill_beats[w].get("llm_only", 0) + 1
            self.step_count[w] += 1

        if need_llm_b:
            llm_acts = self.llm_fallback.act(obs_batch[need_llm_b], avail_batch[need_llm_b], [env_indices[b] for b in need_llm_b], deterministic=deterministic)
            for j, b_i in enumerate(need_llm_b):
                chosen_np[b_i] = llm_acts[j]

        chosen_t = torch.as_tensor(chosen_np, dtype=torch.long, device=self.device)
        self.last_act[idx] = F.one_hot(chosen_t, num_classes=self.n_actions).float()
        return chosen_np

    def get_env_telemetry(self, w: int) -> Dict[str, Any]:
        return dict(
            opening_regime=self.opening_info[w],
            peel_triggers=int(self.peel_triggers[w]),
            skill_beats=dict(self.skill_beats[w]),
            handover_log=list(self.handover_log[w]),
        )
