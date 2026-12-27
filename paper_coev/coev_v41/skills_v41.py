"""BiCoSkill V4.1 Skills, Filtered Specialist Training Env, and Multi-Skill Coordinator Runner.

Key Improvements over V4:
  1. `V41CombatEnv` has 100% training-execution alignment: ONLY runs admitted Phase-1 `regroup`
     on spread spawns (no unaligned `fanout` distortion on compact openings!).
  2. Supports `regime_filter="weak_ranged_bal"` to train targeted upper-mandated specialist skill
     `combat_specialist` specifically on weak regimes (balanced / ranged_only / with_rare).
  3. `MultiSkillCoordinatorRunner` executes BOTH Phase-1 opening skill dispatch (`regroup`) AND
     Phase-2 regime-conditional combat specialist routing (`combat_general` vs `combat_specialist`)
     strictly from the upper-level plan `P`.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from paper_coev.coev_options.options import (
    OptionSubprocVecEnv,
    RegroupTask,
    extract_ally_xy_vit,
    rally_goal_from_xy,
)
from paper_coev.networks import LLMOnlyPolicyRunner
from paper_coev.vec_env import (
    SMACv2EpisodeFactory,
    classify_opening_regime,
    extract_public_step_info,
)


def combat_bucket_key(op: Dict[str, Any]) -> str:
    """Canonical 6-bucket squad composition key: {melee_heavy, balanced, ranged_only}__{no_rare, with_rare}."""
    return f"{op.get('melee_bucket', 'balanced')}__{op.get('rare_flag', 'no_rare')}"


class V41CombatEnv:
    """Vectorized combat environment with exact Phase-1 regroup alignment and optional regime filtering."""

    def __init__(
        self,
        vec: OptionSubprocVecEnv,
        regroup_model: Optional[torch.nn.Module] = None,
        device: torch.device = torch.device("cuda"),
        vitality_potential_weight: float = 1.0,
        early_contact_handover: bool = True,
        regime_filter: str = "all",  # "all" | "weak_ranged_bal"
        gamma: float = 0.99,
    ):
        self.vec = vec
        self.regroup_model = regroup_model
        self.device = device
        self.vit_w = float(vitality_potential_weight)
        self.early_contact_handover = bool(early_contact_handover)
        self.regime_filter = str(regime_filter)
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

    def _next_spec(self, i: int) -> Dict[str, Any]:
        if self.regime_filter != "weak_ranged_bal":
            return self.factories[i].next_spec()
        # Focus specialist exploration on balanced / ranged_only / rare-present fights!
        for _ in range(32):
            sp = self.factories[i].next_spec()
            team = sp["ally_team"]
            n_zealot = sum(1 for u in team if u == "zealot")
            n_rare = sum(1 for u in team if u == "colossus")
            # Select if NOT (melee_heavy without rare)
            if (n_zealot <= 2) or (n_rare >= 1):
                return sp
        return self.factories[i].next_spec()

    def _phi(self, obs: np.ndarray) -> float:
        if self.vit_w <= 0.0:
            return 0.0
        _, vit, _ = extract_ally_xy_vit(obs, self.race)
        return self.vit_w * float(vit.mean())

    @torch.no_grad()
    def _advance_opening_regroup(self, i: int, obs: np.ndarray, state: np.ndarray, avail: np.ndarray):
        if self.regroup_model is None:
            return obs, state, avail
        for _retry in range(4):
            info0 = extract_public_step_info(obs, avail, self.race)
            op = classify_opening_regime(info0)
            xy, _, _alive = extract_ally_xy_vit(obs, self.race)
            max_d = float(np.linalg.norm(xy - rally_goal_from_xy(xy), axis=1).max())
            if not (op["spawn_layout"] == "spread" and max_d >= 7.0):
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
                acts_np = acts.cpu().numpy()
                self.vec.parents[i].send(("step", [int(x) for x in acts_np]))
                cur_o, cur_s, cur_a, _nr, ndone, _inf = self.vec.parents[i].recv()
                self.pre_option_steps += 1
                native_done = bool(ndone)
                _r, done, rec = task.advance(cur_o, native_done=native_done)
                if (not done) and self.early_contact_handover:
                    si = extract_public_step_info(cur_o, cur_a, self.race)
                    if rec["max_distance"] <= 5.0 and si["shootable_ally_frac"] >= 0.4:
                        done = True
                if done:
                    break
            if not native_done and cur_s is not None:
                return cur_o, cur_s, cur_a
            self.vec.parents[i].send(("reset", self._next_spec(i)))
            obs, state, avail, _ = self.vec.parents[i].recv()
        return obs, state, avail

    def reset_all(self):
        specs = [self._next_spec(i) for i in range(self.n_envs)]
        o, s, a, m = self.vec.reset_all(specs)
        out_o, out_s, out_a = [], [], []
        for i in range(self.n_envs):
            oi, si, ai = self._advance_opening_regroup(i, o[i], s[i], a[i])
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
                self.vec.parents[i].send(("reset", self._next_spec(i)))
                no, ns, na, _ = self.vec.parents[i].recv()
                no, ns, na = self._advance_opening_regroup(i, no, ns, na)
                self.prev_phi[i] = self._phi(no)
                out_o.append(no); out_s.append(ns); out_a.append(na)
                out_r.append(r); out_d.append(True)
                out_info.append(dict(battle_won=won, skill_success=won))
            else:
                out_o.append(o); out_s.append(s); out_a.append(a)
                out_r.append(r); out_d.append(False); out_info.append({})
        return np.stack(out_o), np.stack(out_s), np.stack(out_a), np.asarray(out_r, np.float32), np.asarray(out_d, bool), out_info


class MultiSkillCoordinatorRunner:
    """Executes V4.1 multi-skill upper coordination plan over modular lower skills:
      - Phase 1: `regroup` (conditioned on opening layout & distance envelope)
      - Phase 2: Regime-routed combat skill (`combat_general` vs `combat_specialist`)
                 selected per `(melee_bucket, rare_flag)` purely from `plan["combat_routing"]`!
    Zero runtime LLM calls, zero global state access, 5v5 -> 6v6 zero-shot compatible.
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
        self.reset_on_handover = bool(plan.get("reset_gru_on_handover", False))
        self.llm_fallback = LLMOnlyPolicyRunner(race=race, n_agents=5)

        self.n_agents = 5
        self.n_actions = 11
        self._init_buffers(5, 11)

        self.opening_info: List[Dict[str, Any]] = [{} for _ in range(self.n_envs)]
        self.phase: List[str] = ["combat"] * self.n_envs
        self.combat_skill_id: List[str] = ["combat_general"] * self.n_envs
        self.active_task: List[Any] = [None] * self.n_envs
        self.step_count: List[int] = [0] * self.n_envs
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

    def _resolve_combat_skill(self, op: Dict[str, Any]) -> str:
        routing = self.plan.get("combat_routing", {})
        bkey = combat_bucket_key(op)
        cand = routing.get(bkey, routing.get("default", "combat_general"))
        if cand in self.skills:
            return cand
        if "combat_general" in self.skills:
            return "combat_general"
        if "combat" in self.skills:
            return "combat"
        return "llm_only"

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
        for b_i, w in enumerate(env_indices):
            o0 = obs_batch[b_i]
            info0 = extract_public_step_info(o0, avail_batch[b_i], self.race)
            op = classify_opening_regime(info0)
            xy, _, _alive = extract_ally_xy_vit(o0, self.race)
            init_max_d = float(np.linalg.norm(xy - rally_goal_from_xy(xy), axis=1).max())
            op["init_max_dist"] = round(init_max_d, 3)

            self.opening_info[w] = op
            self.step_count[w] = 0
            self.skill_beats[w] = {}
            self.handover_log[w] = []
            self.phase[w] = "combat"
            self.active_task[w] = None
            self.combat_skill_id[w] = self._resolve_combat_skill(op)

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

    @torch.no_grad()
    def act(self, obs_batch: np.ndarray, avail_batch: np.ndarray, env_indices: Sequence[int], deterministic: bool = True) -> np.ndarray:
        k = len(env_indices)
        rg_cfg = self.plan.get("regroup", {})

        for b_i, w in enumerate(env_indices):
            if self.step_count[w] > 0 and self.phase[w] == "regroup" and self.active_task[w] is not None:
                o, a = obs_batch[b_i], avail_batch[b_i]
                _r, done, rec = self.active_task[w].advance(o, native_done=False)
                if (not done) and rg_cfg.get("early_contact_handover", True):
                    si = extract_public_step_info(o, a, self.race)
                    if rec["max_distance"] <= 5.0 and si["shootable_ally_frac"] >= 0.4:
                        done = True
                        rec["reason"] = "early_contact_handover"
                if done:
                    self.handover_log[w].append(f"regroup->{rec['reason']}@{self.step_count[w]}")
                    self.phase[w] = "combat"
                    self.active_task[w] = None
                    csid = self.combat_skill_id[w]
                    if self.reset_on_handover and csid in self.h:
                        self.h[csid][:, w, :, :] = 0.0
                        self.last_act[w, :, :] = 0.0

        chosen_np = np.zeros((k, self.n_agents), dtype=np.int64)
        need_llm_b: List[int] = []
        for b_i, w in enumerate(env_indices):
            ph = self.phase[w]
            av_t = torch.as_tensor(avail_batch[b_i], dtype=torch.float32, device=self.device)
            la_t = self.last_act[w]
            aid_t = self.agent_ids[w]
            csid = self.combat_skill_id[w]

            if ph == "regroup" and "regroup" in self.skills and self.active_task[w] is not None:
                go_t = torch.as_tensor(self.active_task[w].observe(obs_batch[b_i]), dtype=torch.float32, device=self.device)
                acts, _, _, hn, _ = self.skills["regroup"].act_step(go_t, av_t, la_t, aid_t, self.h["regroup"][:, w], deterministic=deterministic)
                self.h["regroup"][:, w] = hn
                chosen_np[b_i] = acts.cpu().numpy()
                self.skill_beats[w]["regroup"] = self.skill_beats[w].get("regroup", 0) + 1
                if (not self.reset_on_handover) and csid in self.skills:
                    ob_t = torch.as_tensor(obs_batch[b_i], dtype=torch.float32, device=self.device)
                    _, _, _, hc_n, _ = self.skills[csid].act_step(ob_t, av_t, la_t, aid_t, self.h[csid][:, w], deterministic=deterministic)
                    self.h[csid][:, w] = hc_n
            else:
                if csid in self.skills:
                    ob_t = torch.as_tensor(obs_batch[b_i], dtype=torch.float32, device=self.device)
                    acts, _, _, hn, _ = self.skills[csid].act_step(ob_t, av_t, la_t, aid_t, self.h[csid][:, w], deterministic=deterministic)
                    self.h[csid][:, w] = hn
                    chosen_np[b_i] = acts.cpu().numpy()
                    self.skill_beats[w][csid] = self.skill_beats[w].get(csid, 0) + 1
                else:
                    need_llm_b.append(b_i)
                    self.skill_beats[w]["llm_only"] = self.skill_beats[w].get("llm_only", 0) + 1

        if need_llm_b:
            sub_o = obs_batch[need_llm_b]
            sub_a = avail_batch[need_llm_b]
            sub_w = [env_indices[b_i] for b_i in need_llm_b]
            llm_acts = self.llm_fallback.act(sub_o, sub_a, sub_w, deterministic=deterministic)
            for j, b_i in enumerate(need_llm_b):
                chosen_np[b_i] = llm_acts[j]

        for b_i, w in enumerate(env_indices):
            act_t = torch.as_tensor(chosen_np[b_i], dtype=torch.long, device=self.device)
            self.last_act[w] = F.one_hot(act_t, num_classes=self.n_actions).float()
            self.step_count[w] += 1
        return chosen_np

    def get_episode_telemetry(self, env_idx: int) -> Dict[str, Any]:
        return dict(
            plan_id=self.plan.get("plan_id", "unknown"),
            opening_regime=self.opening_info[env_idx],
            routed_combat_skill=self.combat_skill_id[env_idx],
            skill_beats=dict(self.skill_beats[env_idx]),
            handovers=list(self.handover_log[env_idx]),
        )
