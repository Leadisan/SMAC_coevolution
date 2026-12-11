"""Option environments, short-horizon sub-skill tasks, and hierarchical OptionChainRunner.

All execution uses strictly public local observations (ZERO global state at exec time,
ZERO online LLM API calls, ZERO modifications to frozen paper_coev/ or baselines/ files).
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from paper_coev.config import ROOT
from paper_coev.networks import LLMOnlyPolicyRunner
from paper_coev.protocol import case_to_spec
from paper_coev.vec_env import (
    CONDA_PYTHON,
    EpisodeTracker,
    SMACv2EpisodeFactory,
    SubprocSMACVecEnv,
    _FdPipeConn,
    classify_opening_regime,
    extract_public_step_info,
    get_obs_layout,
    wilson_ci,
)


def extract_ally_xy_vit(obs: np.ndarray, race: str = "protoss") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale-invariant extraction of (xy in [0,32], mean_vitality per agent, alive mask) from public obs."""
    obs = np.asarray(obs, dtype=np.float32)
    n_agents = obs.shape[0]
    lay = get_obs_layout(race, n_agents)
    own_s = lay["own_start"]
    has_sh = lay["has_shield"]
    hp = obs[:, own_s].astype(np.float64)
    if has_sh:
        sh = obs[:, own_s + 1].astype(np.float64)
        vit = 0.5 * (hp + sh)
    else:
        vit = hp
    xy = obs[:, own_s + 1 + has_sh : own_s + 3 + has_sh].astype(np.float64) * 32.0
    alive = hp > 0.0
    return xy, vit, alive


def rally_goal_from_xy(xy: np.ndarray) -> np.ndarray:
    """Upper-level public rally coordinate from initial allied positions (fixed until termination)."""
    return np.clip(np.mean(xy, axis=0), [3.0, 4.0], [8.0, 28.0])


class OptionSubprocVecEnv(SubprocSMACVecEnv):
    """Persistent SMACv2 worker pool using skill_worker_20261210 (fast early reset without SC2 restart)."""

    def __init__(self, n_envs: int, race: str = "protoss", regime: str = "in_dist", n_units: int = 5, base_seed: int = 1000):
        self.n_envs = int(n_envs)
        self.race = race
        self.regime = regime
        self.n_units = int(n_units)
        self.base_seed = int(base_seed)
        self._closed = False
        self.parents: List[_FdPipeConn] = []
        self.procs: List[subprocess.Popen] = []

        env_vars = os.environ.copy()
        env_vars["PYTHONDONTWRITEBYTECODE"] = "1"
        env_vars["TMPDIR"] = "/home/ubuntu/yunpan/RSI-STAR/paper_coev/.tmp"
        env_vars["SC2PATH"] = "/home/ubuntu/yunpan/RSI-STAR/StarCraftII"
        env_vars["PYTHONPATH"] = "/home/ubuntu/yunpan/RSI-STAR/baselines/repos/smacv2:/home/ubuntu/yunpan/RSI-STAR"
        env_vars.pop("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", None)
        for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
            env_vars.pop(k, None)

        import importlib.util
        import sys
        py_exe = sys.executable if importlib.util.find_spec("pysc2") is not None else (str(CONDA_PYTHON) if CONDA_PYTHON.exists() else sys.executable)

        for wid in range(self.n_envs):
            p2c_r, p2c_w = os.pipe()
            c2p_r, c2p_w = os.pipe()
            cmd = [
                py_exe, "-u", "-m", "paper_coev.diagnostics.skill_worker_20261210",
                str(p2c_r), str(c2p_w), str(wid), race, regime, str(n_units), str(self.base_seed + wid),
            ]
            proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                env=env_vars,
                pass_fds=(p2c_r, c2p_w),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            os.close(p2c_r)
            os.close(c2p_w)
            self.parents.append(_FdPipeConn(c2p_r, p2c_w))
            self.procs.append(proc)

        self.parents[0].send(("env_info", None))
        info = self.parents[0].recv()
        self.n_agents = int(info["n_agents"])
        self.n_actions = int(info["n_actions"])
        self.obs_shape = int(info["obs_shape"])
        self.state_shape = int(info["state_shape"])
        self.episode_limit = int(info["episode_limit"])


# ---------------------------------------------------------------------------
# Sub-Skill 1: Low-Damage Regrouping (Short-Horizon Goal-Conditioned Option)
# ---------------------------------------------------------------------------

class RegroupTask:
    """Short-horizon goal-conditioned regrouping contract (native battle reward = 0)."""

    def __init__(
        self,
        obs: np.ndarray,
        race: str = "protoss",
        horizon: int = 24,
        radius: float = 3.5,
        min_health: float = 0.85,
        w_progress: float = 4.0,
        w_hp_loss: float = 4.0,
        step_pen: float = 0.01,
        r_succ: float = 2.0,
        r_fail: float = 1.0,
    ):
        self.race = race
        self.horizon = int(horizon)
        self.radius = float(radius)
        self.min_health = float(min_health)
        self.w_progress = float(w_progress)
        self.w_hp_loss = float(w_hp_loss)
        self.step_pen = float(step_pen)
        self.r_succ = float(r_succ)
        self.r_fail = float(r_fail)

        xy, _, _ = extract_ally_xy_vit(obs, race)
        self.n_agents = int(obs.shape[0])
        self.goal = rally_goal_from_xy(xy)
        self.t = 0
        self.streak = 0
        self.previous = self.measure(obs)
        self.initial = dict(self.previous)

    def measure(self, obs: np.ndarray) -> Dict[str, Any]:
        xy, vit, alive = extract_ally_xy_vit(obs, self.race)
        dist = np.linalg.norm(xy - self.goal, axis=1)
        dist = np.where(alive, dist, 32.0)
        return dict(
            alive=int(alive.sum()),
            health=float(vit.mean()),
            mean_distance=float(dist.mean()),
            max_distance=float(dist.max()),
            deficit=float(np.maximum(dist - self.radius, 0.0).mean() / 16.0),
        )

    def observe(self, obs: np.ndarray) -> np.ndarray:
        xy, _, _ = extract_ally_xy_vit(obs, self.race)
        n = obs.shape[0]
        extra = np.column_stack([
            (self.goal[0] - xy[:, 0]) / 16.0,
            (self.goal[1] - xy[:, 1]) / 16.0,
            np.full(n, self.goal[0] / 32.0),
            np.full(n, self.goal[1] / 32.0),
            np.full(n, max(0.0, (self.horizon - self.t) / max(1, self.horizon))),
        ]).astype(np.float32)
        return np.concatenate([obs, extra], axis=-1)

    def state(self, state: np.ndarray) -> np.ndarray:
        extra = np.array(
            [self.goal[0] / 32.0, self.goal[1] / 32.0, max(0.0, (self.horizon - self.t) / max(1, self.horizon))],
            dtype=np.float32,
        )
        return np.concatenate([state, extra], axis=-1)

    def advance(self, obs: np.ndarray, native_done: bool = False) -> Tuple[float, bool, Dict[str, Any]]:
        self.t += 1
        m = self.measure(obs)
        eligible = (m["alive"] == self.n_agents) and (m["health"] >= self.min_health)
        self.streak = self.streak + 1 if (eligible and m["max_distance"] <= self.radius) else 0
        success = self.streak >= 2
        failed = (not success) and ((not eligible) or native_done or (self.t >= self.horizon))
        done = success or failed

        progress = self.w_progress * (self.previous["deficit"] - m["deficit"])
        hp_cost = self.w_hp_loss * max(0.0, self.previous["health"] - m["health"])
        reward = progress - hp_cost - self.step_pen + (self.r_succ if success else 0.0) - (self.r_fail if failed else 0.0)
        reason = (
            "success" if success else
            "casualty" if m["alive"] < self.n_agents else
            "health_limit" if m["health"] < self.min_health else
            "native_terminal" if native_done else
            "timeout" if failed else "active"
        )
        self.previous = m
        rec = dict(
            **m,
            skill_success=bool(success),
            skill_steps=int(self.t),
            reason=reason,
            goal=self.goal.tolist(),
            initial=self.initial,
        )
        return float(reward), bool(done), rec


class RegroupOptionEnv:
    """Vectorized short-horizon regrouping environment wrapper (native reward strictly ignored)."""

    def __init__(self, vec: OptionSubprocVecEnv, task_kwargs: Optional[Dict[str, Any]] = None, min_init_dist: float = 7.0):
        self.vec = vec
        self.task_kwargs = dict(task_kwargs or {})
        self.min_init_dist = float(min_init_dist)
        self.obs_shape = vec.obs_shape + 5
        self.state_shape = vec.state_shape + 3
        self.n_envs = vec.n_envs
        self.n_agents = vec.n_agents
        self.n_actions = vec.n_actions
        self.race = vec.race
        self.episode_limit = int(self.task_kwargs.get("horizon", 24))
        self.tasks: List[Optional[RegroupTask]] = [None] * self.n_envs
        self.factories: List[SMACv2EpisodeFactory] = []
        self.steps = 0
        self.records: List[Dict[str, Any]] = []

    def set_regime(self, regime: str, seed: int) -> None:
        self.vec.set_regime(regime, seed)
        self.factories = [
            SMACv2EpisodeFactory(race=self.race, regime=regime, n_units=self.n_agents, seed=seed + 10007 * (i + 1))
            for i in range(self.n_envs)
        ]

    def _next_dispersed_spec(self, i: int) -> Dict[str, Any]:
        for _ in range(128):
            sp = self.factories[i].next_spec()
            xy = np.asarray(sp["ally_start_positions"], dtype=np.float64)
            if float(np.linalg.norm(xy - rally_goal_from_xy(xy), axis=1).max()) >= self.min_init_dist:
                return sp
        return self.factories[i].next_spec()

    def reset_all(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        specs = [self._next_dispersed_spec(i) for i in range(self.n_envs)]
        o, s, a, m = self.vec.reset_all(specs)
        self.tasks = [RegroupTask(o[i], race=self.race, **self.task_kwargs) for i in range(self.n_envs)]
        return (
            np.stack([t.observe(o[i]) for i, t in enumerate(self.tasks)]),
            np.stack([t.state(s[i]) for i, t in enumerate(self.tasks)]),
            a,
            m,
        )

    def step_auto(self, actions: np.ndarray):
        for c, act in zip(self.vec.parents, actions):
            c.send(("step", [int(x) for x in act]))
        results = [c.recv() for c in self.vec.parents]
        out_o, out_s, out_a, out_r, out_d, out_info = [], [], [], [], [], []
        to_reset = []
        for i, (o, s, a, _native_r, native_done, _info) in enumerate(results):
            self.steps += 1
            task = self.tasks[i]
            assert task is not None
            r, d, rec = task.advance(o, native_done=bool(native_done))
            info: Dict[str, Any] = {}
            if d:
                self.records.append(rec)
                info = dict(skill_success=rec["skill_success"], battle_won=rec["skill_success"])
                self.vec.parents[i].send(("reset", self._next_dispersed_spec(i)))
                to_reset.append(i)
            out_o.append(o)
            out_s.append(s)
            out_a.append(a)
            out_r.append(r)
            out_d.append(d)
            out_info.append(info)
        for i in to_reset:
            o, s, a, _m = self.vec.parents[i].recv()
            out_o[i], out_s[i], out_a[i] = o, s, a
            self.tasks[i] = RegroupTask(o, race=self.race, **self.task_kwargs)
        obs_arr = np.stack([self.tasks[i].observe(out_o[i]) for i in range(self.n_envs)])
        st_arr = np.stack([self.tasks[i].state(out_s[i]) for i in range(self.n_envs)])
        return obs_arr, st_arr, np.stack(out_a), np.asarray(out_r, np.float32), np.asarray(out_d, bool), out_info


def evaluate_regroup_skill(
    vec: OptionSubprocVecEnv,
    model: torch.nn.Module,
    panel: Dict[str, Any],
    device: torch.device,
    task_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Tier-1 independent sub-skill evaluation on a frozen dispersed panel (strict_restart=True)."""
    from paper_coev.networks import SinglePolicyRunner

    model.eval()
    runner = SinglePolicyRunner(model, vec.n_envs, device)
    for c in vec.parents:
        c.send(("eval_mode", None))
    for c in vec.parents:
        c.recv()

    records: List[Dict[str, Any]] = []
    kw = dict(task_kwargs or {})
    for start in range(0, len(panel["cases"]), vec.n_envs):
        batch = panel["cases"][start : start + vec.n_envs]
        for i, case in enumerate(batch):
            vec.parents[i].send(("eval_reset", (case_to_spec(case), True)))
        active_envs: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        tasks: Dict[int, RegroupTask] = {}
        hashes: Dict[int, str] = {}
        for i, case in enumerate(batch):
            o, _s, a, m = vec.parents[i].recv()
            active_envs[i] = (o, a)
            tasks[i] = RegroupTask(o, race=vec.race, **kw)
            hashes[i] = m["initial_state_hash"]
        ids0 = list(active_envs.keys())
        runner.reset_envs(
            ids0,
            np.stack([tasks[i].observe(active_envs[i][0]) for i in ids0]),
            np.stack([active_envs[i][1] for i in ids0]),
        )
        while active_envs:
            ids = list(active_envs.keys())
            ob = np.stack([tasks[i].observe(active_envs[i][0]) for i in ids])
            av = np.stack([active_envs[i][1] for i in ids])
            acts = runner.act(ob, av, ids, deterministic=True)
            for k, i in enumerate(ids):
                vec.parents[i].send(("step", [int(x) for x in acts[k]]))
            for k, i in enumerate(ids):
                o, _s, a, _nr, ndone, _info = vec.parents[i].recv()
                _r, d, rec = tasks[i].advance(o, native_done=bool(ndone))
                if d:
                    records.append(dict(
                        **rec,
                        case_id=batch[i]["case_id"],
                        seed=batch[i]["seed"],
                        initial_state_hash=hashes[i],
                        strict_restart=True,
                    ))
                    del active_envs[i]
                else:
                    active_envs[i] = (o, a)

    order = {c["case_id"]: idx for idx, c in enumerate(panel["cases"])}
    records.sort(key=lambda r: order[r["case_id"]])
    n = len(records)
    succ = sum(int(r["skill_success"]) for r in records)
    succ_recs = [r for r in records if r["skill_success"]]
    under12 = [r for r in records if r["initial"]["max_distance"] < 12.0]
    over12 = [r for r in records if r["initial"]["max_distance"] >= 12.0]
    fail_reasons: Dict[str, int] = {}
    for r in records:
        if not r["skill_success"]:
            fail_reasons[r["reason"]] = fail_reasons.get(r["reason"], 0) + 1

    def _bucket(rs: List[Dict[str, Any]]) -> Dict[str, Any]:
        bn = len(rs)
        bs = sum(int(r["skill_success"]) for r in rs)
        return dict(
            n=bn,
            successes=bs,
            success_rate=round(bs / max(1, bn), 4),
            mean_steps=round(float(np.mean([r["skill_steps"] for r in rs])), 2) if bn else 0.0,
            mean_health=round(float(np.mean([r["health"] for r in rs])), 4) if bn else 0.0,
        )

    return dict(
        n=n,
        skill_successes=succ,
        skill_success_rate=round(succ / max(1, n), 4),
        ci95=wilson_ci(succ, n),
        mean_steps=round(float(np.mean([r["skill_steps"] for r in records])), 2),
        successful_mean_steps=round(float(np.mean([r["skill_steps"] for r in succ_recs])), 2) if succ_recs else None,
        mean_health=round(float(np.mean([r["health"] for r in records])), 4),
        successful_mean_health=round(float(np.mean([r["health"] for r in succ_recs])), 4) if succ_recs else None,
        mean_terminal_distance=round(float(np.mean([r["mean_distance"] for r in records])), 3),
        failure_reasons=fail_reasons,
        by_initial_spread=dict(dist_under_12=_bucket(under12), dist_12_plus=_bucket(over12)),
        episodes=records,
    )


# ---------------------------------------------------------------------------
# Sub-Skills 2-4: Post-Regroup Combat / Anti-Splash / Ranged-Kite Environments
# ---------------------------------------------------------------------------

class CombatOptionEnv:
    """Combat-phase training wrapper that optionally runs an admitted regroup option on dispersed starts.

    Every single environment step spent during pre-regroup is counted in `pre_option_steps`
    so total budget accounting remains 100% honest and exact.
    """

    def __init__(
        self,
        vec: OptionSubprocVecEnv,
        regroup_model: Optional[torch.nn.Module] = None,
        device: torch.device = torch.device("cuda"),
        shaping_mode: str = "none",
        roster_filter: Optional[str] = None,
        gamma: float = 0.99,
    ):
        self.vec = vec
        self.regroup_model = regroup_model
        self.device = device
        self.shaping_mode = shaping_mode  # 'none' | 'vitality_potential' | 'anti_splash' | 'ranged_kite'
        self.roster_filter = roster_filter  # None | 'non_melee_heavy'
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
        self.trackers = [EpisodeTracker(self.race) for _ in range(self.n_envs)]
        self.pre_option_steps = 0
        self.combat_steps = 0

    def set_regime(self, regime: str, seed: int) -> None:
        self.vec.set_regime(regime, seed)
        self.factories = [
            SMACv2EpisodeFactory(race=self.race, regime=regime, n_units=self.n_agents, seed=seed + 10007 * (i + 1))
            for i in range(self.n_envs)
        ]

    def _next_spec(self, i: int) -> Dict[str, Any]:
        if self.roster_filter == "non_melee_heavy":
            for _ in range(64):
                sp = self.factories[i].next_spec()
                melee_cnt = sum(1 for u in sp["ally_team"] if u == "zealot")
                if melee_cnt <= 2:
                    return sp
        return self.factories[i].next_spec()

    def _phi(self, obs: np.ndarray) -> float:
        if self.shaping_mode == "vitality_potential":
            _, vit, _ = extract_ally_xy_vit(obs, self.race)
            return 1.5 * float(vit.mean())
        return 0.0

    @torch.no_grad()
    def _advance_pre_regroup(self, env_idx: int, obs: np.ndarray, state: np.ndarray, avail: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """If regroup_model is active and episode opens dispersed, execute regroup option until handover."""
        if self.regroup_model is None:
            return obs, state, avail
        for _retry in range(4):
            xy, vit, alive = extract_ally_xy_vit(obs, self.race)
            max_d = float(np.linalg.norm(xy - rally_goal_from_xy(xy), axis=1).max())
            if int(alive.sum()) < self.n_agents or max_d < 7.0:
                return obs, state, avail
            task = RegroupTask(obs, race=self.race)
            h = torch.zeros(1, self.n_agents, self.regroup_model.hidden_dim, device=self.device)
            la = torch.zeros(self.n_agents, self.n_actions, device=self.device)
            aid = torch.eye(self.n_agents, device=self.device)
            cur_o, cur_s, cur_a = obs, state, avail
            self.regroup_model.eval()
            native_done = False
            while True:
                go = torch.as_tensor(task.observe(cur_o), dtype=torch.float32, device=self.device)
                av = torch.as_tensor(cur_a, dtype=torch.float32, device=self.device)
                acts, _, _, h, _ = self.regroup_model.act_step(go, av, la, aid, h, deterministic=True)
                la = F.one_hot(acts, num_classes=self.n_actions).float()
                self.vec.parents[env_idx].send(("step", [int(x) for x in acts.cpu().numpy()]))
                cur_o, cur_s, cur_a, _nr, ndone, _inf = self.vec.parents[env_idx].recv()
                self.pre_option_steps += 1
                native_done = bool(ndone)
                _r, done, _rec = task.advance(cur_o, native_done=native_done)
                if done:
                    break
            if not native_done and cur_s is not None:
                return cur_o, cur_s, cur_a
            # Rare native termination during regroup -> reset cleanly
            self.vec.parents[env_idx].send(("reset", self._next_spec(env_idx)))
            obs, state, avail, _ = self.vec.parents[env_idx].recv()
        return obs, state, avail

    def reset_all(self):
        specs = [self._next_spec(i) for i in range(self.n_envs)]
        o, s, a, m = self.vec.reset_all(specs)
        out_o, out_s, out_a = [], [], []
        for i in range(self.n_envs):
            oi, si, ai = self._advance_pre_regroup(i, o[i], s[i], a[i])
            self.trackers[i].on_reset(oi, ai)
            self.prev_phi[i] = self._phi(oi)
            out_o.append(oi)
            out_s.append(si)
            out_a.append(ai)
        return np.stack(out_o), np.stack(out_s), np.stack(out_a), m

    def step_auto(self, actions: np.ndarray):
        for c, act in zip(self.vec.parents, actions):
            c.send(("step", [int(x) for x in act]))
        results = [c.recv() for c in self.vec.parents]
        out_o, out_s, out_a, out_r, out_d, out_info = [], [], [], [], [], []
        for i, (o, s, a, nr, ndone, info) in enumerate(results):
            self.combat_steps += 1
            r = float(nr)
            s_info = self.trackers[i].on_step(o, a, actions[i])
            if self.shaping_mode == "vitality_potential":
                phi_next = 0.0 if ndone else self._phi(o)
                r += self.gamma * phi_next - self.prev_phi[i]
                self.prev_phi[i] = phi_next
            elif self.shaping_mode == "anti_splash":
                # Penalize multi-unit splash drops and reward protecting rare units while in contact
                r -= 0.06 * float(s_info["multi_ally_drop"])
                if s_info["rare_alive"] > 0 and s_info["in_contact"] > 0.5:
                    r += 0.03 * float(s_info["team_hp_frac"])
            elif self.shaping_mode == "ranged_kite":
                # Encourage focus fire & vitality retention for ranged/balanced squads
                r += 0.03 * float(s_info["focus_concentration"] * s_info["in_contact"])
                r -= 0.04 * float(s_info["ally_damage_taken"])

            if ndone:
                won = bool(info.get("battle_won", False))
                self.vec.parents[i].send(("reset", self._next_spec(i)))
                no, ns, na, _ = self.vec.parents[i].recv()
                no, ns, na = self._advance_pre_regroup(i, no, ns, na)
                self.trackers[i].on_reset(no, na)
                self.prev_phi[i] = self._phi(no)
                out_o.append(no)
                out_s.append(ns)
                out_a.append(na)
                out_r.append(r)
                out_d.append(True)
                out_info.append(dict(battle_won=won, skill_success=won))
            else:
                out_o.append(o)
                out_s.append(s)
                out_a.append(a)
                out_r.append(r)
                out_d.append(False)
                out_info.append({})
        return np.stack(out_o), np.stack(out_s), np.stack(out_a), np.asarray(out_r, np.float32), np.asarray(out_d, bool), out_info


# ---------------------------------------------------------------------------
# Hierarchical Option-Chaining Runner (Zero-API, Public Local Obs, Shadow-GRU)
# ---------------------------------------------------------------------------

class OptionChainRunner:
    """Executes a declarative upper-level planner over:
      - Phase 1 (optional): Opening Regroup Option(s) omega_1 (with QD variant selection by spread)
      - Phase 2 (combat):   Fallback LLM-Only (when K has no combat skills yet!) OR neural combat/specialist
                            options with continuous Shadow-GRU hidden-state synchronization.

    Works seamlessly for 5v5 and zero-shot 6v6/8v8 because all options use permutation-equivariant
    EntityCTDE / GoalConditionedEntityCTDE networks!
    """

    def __init__(
        self,
        regroup_skills: Dict[str, torch.nn.Module],
        combat_skills: Dict[str, torch.nn.Module],
        planner_spec: Dict[str, Any],
        race: str,
        n_envs: int,
        device: torch.device,
    ):
        self.regroup_skills = regroup_skills
        self.combat_skills = combat_skills
        for m in list(regroup_skills.values()) + list(combat_skills.values()):
            m.eval()
        self.planner_spec = planner_spec
        self.race = race
        self.n_envs = int(n_envs)
        self.device = device
        self.llm_fallback = LLMOnlyPolicyRunner(race=race, n_agents=5)

        self.n_agents = 5
        self.n_actions = 11
        self._init_buffers(5, 11)

        self.opening_info: List[Dict[str, Any]] = [{} for _ in range(self.n_envs)]
        self.active_regroup_id: List[Optional[str]] = [None] * self.n_envs
        self.regroup_tasks: List[Optional[RegroupTask]] = [None] * self.n_envs
        self.regroup_steps: List[int] = [0] * self.n_envs
        self.regroup_done_reason: List[Optional[str]] = [None] * self.n_envs
        self.cur_combat_skill: List[str] = ["llm_only"] * self.n_envs
        self.step_count: List[int] = [0] * self.n_envs
        self.skill_beats: List[Dict[str, int]] = [{} for _ in range(self.n_envs)]

    def _init_buffers(self, n_agents: int, n_actions: int) -> None:
        self.n_agents = int(n_agents)
        self.n_actions = int(n_actions)
        self.h_regroup = {
            sid: torch.zeros(1, self.n_envs, n_agents, m.hidden_dim, device=self.device)
            for sid, m in self.regroup_skills.items()
        }
        self.h_combat = {
            sid: torch.zeros(1, self.n_envs, n_agents, m.hidden_dim, device=self.device)
            for sid, m in self.combat_skills.items()
        }
        self.last_act = torch.zeros(self.n_envs, n_agents, n_actions, device=self.device)
        self.agent_ids = torch.eye(n_agents, device=self.device).unsqueeze(0).expand(self.n_envs, -1, -1)

    def _select_regroup_skill(self, op: Dict[str, Any], init_max_dist: float) -> Optional[str]:
        if not self.regroup_skills:
            return None
        cfg = self.planner_spec.get("regroup_policy")
        if not cfg or not cfg.get("enabled", False):
            return None
        min_d = float(cfg.get("min_init_dist", 7.0))
        max_d = float(cfg.get("max_init_dist", 99.0))
        allowed_layouts = cfg.get("allowed_spawn_layouts")
        if allowed_layouts is not None and op.get("spawn_layout") not in allowed_layouts:
            return None
        if init_max_dist < min_d or init_max_dist > max_d:
            return None
        for rule in cfg.get("rules", []):
            when = rule.get("when", {})
            ok = True
            if "min_dist" in when and init_max_dist < float(when["min_dist"]):
                ok = False
            if "max_dist" in when and init_max_dist >= float(when["max_dist"]):
                ok = False
            if "rare_bucket" in when and op.get("rare_bucket") != when["rare_bucket"]:
                ok = False
            if "regime_4" in when and op.get("regime_4") != when["regime_4"]:
                ok = False
            if ok and rule.get("skill") in self.regroup_skills:
                return rule["skill"]
        default_r = cfg.get("default_skill")
        return default_r if default_r in self.regroup_skills else None

    def _select_combat_skill(self, op: Dict[str, Any]) -> str:
        if not self.combat_skills:
            return "llm_only"
        for rule in self.planner_spec.get("regime_rules", []):
            when = rule.get("when", {})
            ok = True
            for k, v in when.items():
                if k in op:
                    if isinstance(v, list):
                        if op[k] not in v:
                            ok = False
                            break
                    elif op[k] != v:
                        ok = False
                        break
                else:
                    ok = False
                    break
            if ok and rule.get("skill") in self.combat_skills:
                return rule["skill"]
        d = self.planner_spec.get("default_combat_skill", "llm_only")
        if d in self.combat_skills:
            return d
        return "llm_only"

    def reset_envs(self, env_indices: Sequence[int], obs_batch: np.ndarray, avail_batch: np.ndarray) -> None:
        n_a, n_act = int(obs_batch.shape[-2]), int(avail_batch.shape[-1])
        if (n_a, n_act) != (self.n_agents, self.n_actions):
            self._init_buffers(n_a, n_act)
        self.llm_fallback.reset_envs(env_indices, obs_batch, avail_batch)

        idx = torch.as_tensor(list(env_indices), dtype=torch.long, device=self.device)
        for h in list(self.h_regroup.values()) + list(self.h_combat.values()):
            h[:, idx, :, :] = 0.0
        self.last_act[idx, :, :] = 0.0

        for b_i, w in enumerate(env_indices):
            info0 = extract_public_step_info(obs_batch[b_i], avail_batch[b_i], self.race)
            op = classify_opening_regime(info0)
            xy, _, _ = extract_ally_xy_vit(obs_batch[b_i], self.race)
            init_max_dist = float(np.linalg.norm(xy - rally_goal_from_xy(xy), axis=1).max())
            op["init_max_dist"] = round(init_max_dist, 3)
            self.opening_info[w] = op
            self.step_count[w] = 0
            self.regroup_steps[w] = 0
            self.regroup_done_reason[w] = None
            self.skill_beats[w] = {}

            rg_id = self._select_regroup_skill(op, init_max_dist)
            self.active_regroup_id[w] = rg_id
            if rg_id is not None:
                rcfg = self.planner_spec.get("regroup_policy", {})
                self.regroup_tasks[w] = RegroupTask(
                    obs_batch[b_i],
                    race=self.race,
                    horizon=int(rcfg.get("horizon", 24)),
                    radius=float(rcfg.get("radius", 3.5)),
                    min_health=float(rcfg.get("min_health", 0.85)),
                )
            else:
                self.regroup_tasks[w] = None
            self.cur_combat_skill[w] = self._select_combat_skill(op)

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

        # Advance active regroup termination check on obs_{t} (for t > 0)
        for b_i, w in enumerate(env_indices):
            if self.step_count[w] > 0 and self.active_regroup_id[w] is not None and self.regroup_tasks[w] is not None:
                _r, done, rec = self.regroup_tasks[w].advance(obs_batch[b_i], native_done=False)
                # Optional early combat handover if formed enough and shootable
                rcfg = self.planner_spec.get("regroup_policy", {})
                if (not done) and rcfg.get("early_contact_handover", False):
                    s_info = extract_public_step_info(obs_batch[b_i], avail_batch[b_i], self.race)
                    if rec["max_distance"] <= 5.0 and s_info["shootable_ally_frac"] >= 0.4:
                        done = True
                        rec["reason"] = "early_contact_handover"
                if done:
                    self.regroup_done_reason[w] = rec["reason"]
                    self.active_regroup_id[w] = None
                    self.regroup_tasks[w] = None

        obs_t = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device).reshape(k * self.n_agents, -1)
        avail_t = torch.as_tensor(avail_batch, dtype=torch.float32, device=self.device).reshape(k * self.n_agents, -1)
        la_t = self.last_act[idx].reshape(k * self.n_agents, -1)
        aid_t = self.agent_ids[idx].reshape(k * self.n_agents, -1)

        # Shadow-GRU synchronized forward pass across ALL combat skills so handover is seamless!
        combat_acts: Dict[str, torch.Tensor] = {}
        for sid, model in self.combat_skills.items():
            h_t = self.h_combat[sid][:, idx].reshape(1, k * self.n_agents, -1)
            acts, _, _, h_next, _ = model.act_step(obs_t, avail_t, la_t, aid_t, h_t, deterministic=deterministic)
            self.h_combat[sid][:, idx] = h_next.reshape(1, k, self.n_agents, -1)
            combat_acts[sid] = acts.reshape(k, self.n_agents)

        chosen_np = np.zeros((k, self.n_agents), dtype=np.int64)
        need_llm_b: List[int] = []
        for b_i, w in enumerate(env_indices):
            rg_id = self.active_regroup_id[w]
            if rg_id is not None and self.regroup_tasks[w] is not None:
                go = torch.as_tensor(self.regroup_tasks[w].observe(obs_batch[b_i]), dtype=torch.float32, device=self.device)
                av = torch.as_tensor(avail_batch[b_i], dtype=torch.float32, device=self.device)
                la = self.last_act[w]
                aid = self.agent_ids[w]
                h_r = self.h_regroup[rg_id][:, w]
                acts, _, _, h_r_next, _ = self.regroup_skills[rg_id].act_step(go, av, la, aid, h_r, deterministic=deterministic)
                self.h_regroup[rg_id][:, w] = h_r_next
                chosen_np[b_i] = acts.cpu().numpy()
                self.regroup_steps[w] += 1
                self.skill_beats[w][rg_id] = self.skill_beats[w].get(rg_id, 0) + 1
            else:
                csid = self.cur_combat_skill[w]
                if csid in combat_acts:
                    chosen_np[b_i] = combat_acts[csid][b_i].cpu().numpy()
                    self.skill_beats[w][csid] = self.skill_beats[w].get(csid, 0) + 1
                else:
                    need_llm_b.append(b_i)
                    self.skill_beats[w]["llm_only"] = self.skill_beats[w].get("llm_only", 0) + 1
            self.step_count[w] += 1

        if need_llm_b:
            sub_obs = obs_batch[need_llm_b]
            sub_av = avail_batch[need_llm_b]
            sub_idx = [env_indices[b_i] for b_i in need_llm_b]
            llm_acts = self.llm_fallback.act(sub_obs, sub_av, sub_idx, deterministic=deterministic)
            for j, b_i in enumerate(need_llm_b):
                chosen_np[b_i] = llm_acts[j]

        chosen_t = torch.as_tensor(chosen_np, dtype=torch.long, device=self.device)
        self.last_act[idx] = F.one_hot(chosen_t, num_classes=self.n_actions).float()
        return chosen_np

    def get_env_telemetry(self, w: int) -> Dict[str, Any]:
        return dict(
            opening_regime=self.opening_info[w],
            regroup_steps=int(self.regroup_steps[w]),
            regroup_reason=self.regroup_done_reason[w],
            combat_skill=self.cur_combat_skill[w],
            skill_beats=dict(self.skill_beats[w]),
        )
