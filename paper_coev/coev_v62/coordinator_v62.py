"""BiCoSkill V6.2 Context-Conditioned Multi-Skill Coordinator (Warm GRU + Pre-Call Predicates).

Guarantees:
  1. Zero train/deploy mismatch: the EXACT same coordinator executes during standalone evaluation
     AND inside `TeamAwareSkillTrainEnvV62` for pre-trigger prefixes and post-handover team continuations.
  2. Zero-train identity: wrapping an identical-weight skill in front of ANY team plan `P` with
     `history_mode="inherit"` and `reset_successor_gru=False` produces 0 action-hash differences vs `P`!
  3. Supports multi-rule dispatch over a shared skill library (e.g., Role A alone on `compact_balanced`
     and Role A + nearest_melee on `spread_balanced` when a Zealot is within screening range).
  4. Logs strictly pre-call observable features in `planner_telemetry` for leakage-free auditing.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from paper_coev.coev_options.options import extract_ally_xy_vit
from paper_coev.coev_v61.contracts_v61 import (
    FunctionalSkillWindowV61,
    any_enemy_visible,
    check_trigger_predicate,
    opening_info_from_obs,
)
from paper_coev.coev_v62.context_dsl import (
    extract_midbattle_precall_features,
    extract_opening_precall_features,
    matches_midbattle_predicate,
    matches_opening_predicate,
)


@dataclass
class RegisteredSkillV62:
    """One learned functional skill stored in the version-retained skill library."""
    skill_id: str
    contract: Dict[str, Any]
    primary_model: torch.nn.Module
    support_model: Optional[torch.nn.Module] = None


class ContextSkillCoordinatorV62:
    """Executes a `ContextPlan` (ordered list of pre-call context rules) over a skill library."""

    def __init__(
        self,
        backbone_model: torch.nn.Module,
        skill_registry: Dict[str, RegisteredSkillV62],
        rules: Sequence[Dict[str, Any]],
        n_envs: int,
        device: torch.device,
        *,
        race: str = "protoss",
        history_mode: str = "inherit",
        track_critic_h: bool = False,
    ):
        if history_mode not in ("inherit", "zero"):
            raise ValueError(f"Unsupported history_mode: {history_mode}")
        self.backbone = backbone_model.eval()
        self.registry = dict(skill_registry)
        self.rules = [dict(r) for r in rules]
        for r in self.rules:
            if r["skill_id"] not in self.registry:
                raise KeyError(f"Rule `{r['rule_id']}` references unknown skill_id `{r['skill_id']}`")
        self.n_envs = int(n_envs)
        self.device = device
        self.race = race
        self.history_mode = history_mode
        self.track_critic_h = bool(track_critic_h)

        self.n_agents = 0
        self.n_actions = 0
        self.h_base: Optional[torch.Tensor] = None
        self.h_base_c: Optional[torch.Tensor] = None
        self.h_prim: Dict[str, torch.Tensor] = {}
        self.h_supp: Dict[str, torch.Tensor] = {}
        self.last_act: Optional[torch.Tensor] = None

        self.step_idx: List[int] = [0] * self.n_envs
        self.ever_saw_enemy: List[bool] = [False] * self.n_envs
        self.opening_info: List[Optional[Dict[str, Any]]] = [None] * self.n_envs
        self.opening_precall: List[Optional[Dict[str, Any]]] = [None] * self.n_envs
        self.active_rule_idx: List[Optional[int]] = [None] * self.n_envs
        self.active_window: List[Optional[FunctionalSkillWindowV61]] = [None] * self.n_envs
        self.active_enter_step: List[int] = [0] * self.n_envs
        self.active_entry_precall: List[Optional[Dict[str, Any]]] = [None] * self.n_envs
        self.used_skill_ids: List[set] = [set() for _ in range(self.n_envs)]
        self.events: List[List[Dict[str, Any]]] = [[] for _ in range(self.n_envs)]
        self.act_hashers: List[Any] = [hashlib.sha256() for _ in range(self.n_envs)]
        self.last_telemetry: List[Dict[str, Any]] = [{} for _ in range(self.n_envs)]

    def _ensure_buffers(self, n_agents: int, n_actions: int) -> None:
        if self.h_base is not None and self.n_agents == n_agents and self.n_actions == n_actions:
            return
        self.n_agents = int(n_agents)
        self.n_actions = int(n_actions)
        H = int(self.backbone.hidden_dim)
        self.h_base = torch.zeros(1, self.n_envs, n_agents, H, device=self.device)
        self.h_base_c = torch.zeros(1, self.n_envs, n_agents, H, device=self.device) if self.track_critic_h else None
        self.last_act = torch.zeros(self.n_envs, n_agents, n_actions, device=self.device)
        self.h_prim = {}
        self.h_supp = {}
        for sid, reg in self.registry.items():
            self.h_prim[sid] = torch.zeros(1, self.n_envs, n_agents, int(reg.primary_model.hidden_dim), device=self.device)
            if reg.support_model is not None:
                self.h_supp[sid] = torch.zeros(1, self.n_envs, n_agents, int(reg.support_model.hidden_dim), device=self.device)

    def reset_env(
        self,
        w: int,
        obs: Optional[np.ndarray] = None,
        avail: Optional[np.ndarray] = None,
        state: Optional[np.ndarray] = None,
    ) -> None:
        if obs is not None and avail is not None:
            self._ensure_buffers(obs.shape[0], avail.shape[1])
        if self.h_base is not None:
            self.h_base[:, w].zero_()
            if self.h_base_c is not None:
                self.h_base_c[:, w].zero_()
            assert self.last_act is not None
            self.last_act[w].zero_()
            for sid in self.h_prim:
                self.h_prim[sid][:, w].zero_()
            for sid in self.h_supp:
                self.h_supp[sid][:, w].zero_()
        self.step_idx[w] = 0
        self.ever_saw_enemy[w] = False
        self.opening_info[w] = None
        self.opening_precall[w] = None
        self.active_rule_idx[w] = None
        self.active_window[w] = None
        self.active_enter_step[w] = 0
        self.active_entry_precall[w] = None
        self.used_skill_ids[w] = set()
        self.events[w] = []
        self.act_hashers[w] = hashlib.sha256()
        self.last_telemetry[w] = {}
        if obs is not None and avail is not None:
            self.opening_info[w] = opening_info_from_obs(obs, avail, self.race)
            self.opening_precall[w] = extract_opening_precall_features(obs, avail, self.race)
            self.ever_saw_enemy[w] = any_enemy_visible(obs, self.race)

    def reset_envs(self, env_indices: Sequence[int], obs_batch: np.ndarray, avail_batch: np.ndarray) -> None:
        """Standard `SubprocSMACVecEnv.evaluate_panel` reset interface."""
        for b_i, w in enumerate(env_indices):
            self.reset_env(int(w), obs=obs_batch[b_i], avail=avail_batch[b_i])

    def _finalize_window(self, w: int, w_info: Dict[str, Any]) -> None:
        r_idx = self.active_rule_idx[w]
        win = self.active_window[w]
        assert r_idx is not None and win is not None
        rule = self.rules[r_idx]
        if bool(rule.get("reset_successor_gru", False)) and self.h_base is not None:
            self.h_base[:, w].zero_()
            if self.h_base_c is not None:
                self.h_base_c[:, w].zero_()
        self.events[w].append(
            dict(
                rule_id=rule["rule_id"],
                slot_id=rule["skill_id"],
                skill_class=win.contract["skill_class"],
                support_mode=win.support_mode,
                enter_step=self.active_enter_step[w],
                exit_step=self.step_idx[w],
                duration=int(w_info["t"]),
                exit_reason=w_info["exit_reason"],
                local_success=bool(w_info["local_success"]),
                spread_reduction=float(w_info["spread_reduction"]),
                primary_agent_steps=int(w_info["primary_agent_steps"]),
                support_person_steps=int(w_info["support_person_steps"]),
                team_hp_drop=float(w_info["team_hp_drop"]),
                allies_lost_in_window=int(w_info["allies_lost_in_window"]),
                cum_tracked_enemy_dmg=float(w_info["cum_tracked_enemy_dmg"]),
                unknown_disappear_events=int(w_info["unknown_disappear_events"]),
                entry_precall=self.active_entry_precall[w],
            )
        )
        self.active_rule_idx[w] = None
        self.active_window[w] = None
        self.active_entry_precall[w] = None

    def _try_trigger(self, w: int, obs: np.ndarray) -> None:
        if self.active_window[w] is not None:
            return
        oinfo = self.opening_info[w]
        f0 = self.opening_precall[w]
        assert oinfo is not None and f0 is not None
        for r_idx, rule in enumerate(self.rules):
            sid = rule["skill_id"]
            if sid in self.used_skill_ids[w]:
                continue
            when = rule["when"]
            if not matches_opening_predicate(when, f0):
                continue
            reg = self.registry[sid]
            fire, pid = check_trigger_predicate(
                reg.contract,
                obs,
                oinfo,
                step_idx=self.step_idx[w],
                ever_saw_enemy=self.ever_saw_enemy[w],
                already_used_this_ep=False,
                race=self.race,
            )
            if not fire:
                continue
            ft = extract_midbattle_precall_features(obs, pid, self.step_idx[w], race=self.race)
            if not matches_midbattle_predicate(when, ft):
                continue

            # All pre-call predicates satisfied: instantiate skill window!
            sup_mode = str(rule["support_mode"])
            win = FunctionalSkillWindowV61(
                reg.contract,
                obs,
                primary_id=pid,
                override_support_mode=sup_mode,
                race=self.race,
            )
            self.active_rule_idx[w] = r_idx
            self.active_window[w] = win
            self.active_enter_step[w] = self.step_idx[w]
            self.active_entry_precall[w] = ft
            self.used_skill_ids[w].add(sid)

            # Warm GRU inheritance (V6.1/V6.2 zero-regression handover!)
            assert self.h_base is not None
            if self.history_mode == "inherit":
                self.h_prim[sid][:, w].copy_(self.h_base[:, w])
                if sid in self.h_supp:
                    self.h_supp[sid][:, w].copy_(self.h_base[:, w])
            else:
                self.h_prim[sid][:, w].zero_()
                if sid in self.h_supp:
                    self.h_supp[sid][:, w].zero_()
            break

    @torch.no_grad()
    def act_subset(
        self,
        worker_ids: Sequence[int],
        obs_map: Dict[int, np.ndarray],
        avail_map: Dict[int, np.ndarray],
        state_map: Optional[Dict[int, np.ndarray]] = None,
        deterministic: bool = True,
    ) -> Dict[int, List[int]]:
        """Compute merged actions for an arbitrary subset of workers (batched backbone inference!)."""
        if not worker_ids:
            return {}
        w0 = worker_ids[0]
        self._ensure_buffers(obs_map[w0].shape[0], avail_map[w0].shape[1])
        assert self.h_base is not None and self.last_act is not None

        ids_1 = torch.eye(self.n_agents, device=self.device)
        for w in worker_ids:
            obs = obs_map[w]
            avail = avail_map[w]
            if self.opening_info[w] is None:
                self.opening_info[w] = opening_info_from_obs(obs, avail, self.race)
                self.opening_precall[w] = extract_opening_precall_features(obs, avail, self.race)
            if any_enemy_visible(obs, self.race):
                self.ever_saw_enemy[w] = True
            self._try_trigger(w, obs)

        # Batched backbone forward across all requested workers
        K = len(worker_ids)
        ot_b = torch.as_tensor(np.stack([obs_map[w] for w in worker_ids]), dtype=torch.float32, device=self.device).reshape(
            K * self.n_agents, -1
        )
        av_b = torch.as_tensor(np.stack([avail_map[w] for w in worker_ids]), dtype=torch.float32, device=self.device).reshape(
            K * self.n_agents, self.n_actions
        )
        la_b = torch.stack([self.last_act[w] for w in worker_ids], dim=0).reshape(K * self.n_agents, self.n_actions)
        ha_b = torch.stack([self.h_base[:, w] for w in worker_ids], dim=1).reshape(1, K * self.n_agents, -1)
        ids_b = ids_1.unsqueeze(0).expand(K, -1, -1).reshape(K * self.n_agents, self.n_agents)

        if self.track_critic_h and state_map is not None and self.h_base_c is not None:
            st_b = torch.as_tensor(
                np.stack([np.broadcast_to(state_map[w][None, :], (self.n_agents, state_map[w].shape[0])) for w in worker_ids]),
                dtype=torch.float32,
                device=self.device,
            ).reshape(K * self.n_agents, -1)
            hc_b = torch.stack([self.h_base_c[:, w] for w in worker_ids], dim=1).reshape(1, K * self.n_agents, -1)
            acts_b, _, _, ha_n, hc_n = self.backbone.act_step(
                ot_b, av_b, la_b, ids_b, ha_b, state=st_b, h_critic=hc_b, deterministic=deterministic
            )
            hc_n3 = hc_n.reshape(1, K, self.n_agents, -1)
        else:
            acts_b, _, _, ha_n, _ = self.backbone.act_step(ot_b, av_b, la_b, ids_b, ha_b, deterministic=deterministic)
            hc_n3 = None

        acts_2d = acts_b.reshape(K, self.n_agents).detach().cpu().numpy().astype(np.int64)
        ha_n3 = ha_n.reshape(1, K, self.n_agents, -1)

        out_actions: Dict[int, List[int]] = {}
        for k, w in enumerate(worker_ids):
            self.h_base[:, w] = ha_n3[:, k]
            if hc_n3 is not None and self.h_base_c is not None:
                self.h_base_c[:, w] = hc_n3[:, k]

            merged = acts_2d[k].copy()
            win = self.active_window[w]
            if win is not None:
                r_idx = self.active_rule_idx[w]
                assert r_idx is not None
                sid = self.rules[r_idx]["skill_id"]
                reg = self.registry[sid]
                ot = torch.as_tensor(obs_map[w], dtype=torch.float32, device=self.device)
                avt = torch.as_tensor(avail_map[w], dtype=torch.float32, device=self.device)
                _, _, alive = extract_ally_xy_vit(obs_map[w], self.race)
                alive_b = np.asarray(alive, dtype=bool)

                p_acts_t, _, _, h_pn, _ = reg.primary_model.act_step(
                    ot, avt, self.last_act[w], ids_1, self.h_prim[sid][:, w], deterministic=deterministic
                )
                self.h_prim[sid][:, w] = h_pn
                p_np = p_acts_t.detach().cpu().numpy().astype(np.int64)
                p_live = win.p_mask & alive_b
                merged[p_live] = p_np[p_live]

                s_live = win.s_mask & alive_b
                if np.any(s_live):
                    if reg.support_model is not None:
                        s_acts_t, _, _, h_sn, _ = reg.support_model.act_step(
                            ot, avt, self.last_act[w], ids_1, self.h_supp[sid][:, w], deterministic=deterministic
                        )
                        self.h_supp[sid][:, w] = h_sn
                        merged[s_live] = s_acts_t.detach().cpu().numpy().astype(np.int64)[s_live]
                    else:
                        merged[s_live] = p_np[s_live]

            avail = avail_map[w]
            for ag in range(self.n_agents):
                if avail[ag, int(merged[ag])] < 0.5:
                    merged[ag] = int(np.argmax(avail[ag]))

            self.last_act[w] = F.one_hot(
                torch.as_tensor(merged, dtype=torch.long, device=self.device), num_classes=self.n_actions
            ).float()
            self.act_hashers[w].update(merged.astype(np.int64).tobytes())
            out_actions[w] = [int(x) for x in merged]
        return out_actions

    @torch.no_grad()
    def step_backbone_only_for_shadow(
        self,
        w: int,
        obs: np.ndarray,
        avail: np.ndarray,
        executed_actions: np.ndarray,
        state: Optional[np.ndarray] = None,
    ) -> None:
        """Advance backbone GRU & last_act during an externally controlled training skill window.

        Ensures that when a training skill finishes its window and hands control back to this
        coordinator (running team plan `P_{r-1}`), the coordinator's `h_base`, `h_base_c`, `last_act`,
        `step_idx`, and `ever_saw_enemy` match real deployment 100% bit-for-bit!
        """
        self._ensure_buffers(obs.shape[0], avail.shape[1])
        assert self.h_base is not None and self.last_act is not None
        if self.opening_info[w] is None:
            self.opening_info[w] = opening_info_from_obs(obs, avail, self.race)
            self.opening_precall[w] = extract_opening_precall_features(obs, avail, self.race)
        if any_enemy_visible(obs, self.race):
            self.ever_saw_enemy[w] = True

        ot = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        avt = torch.as_tensor(avail, dtype=torch.float32, device=self.device)
        ids_1 = torch.eye(self.n_agents, device=self.device)
        if self.track_critic_h and state is not None and self.h_base_c is not None:
            stt = torch.as_tensor(
                np.broadcast_to(state[None, :], (self.n_agents, state.shape[0])), dtype=torch.float32, device=self.device
            )
            _, _, _, h_bn, h_cn = self.backbone.act_step(
                ot, avt, self.last_act[w], ids_1, self.h_base[:, w], state=stt, h_critic=self.h_base_c[:, w], deterministic=True
            )
            self.h_base[:, w] = h_bn
            self.h_base_c[:, w] = h_cn
        else:
            _, _, _, h_bn, _ = self.backbone.act_step(ot, avt, self.last_act[w], ids_1, self.h_base[:, w], deterministic=True)
            self.h_base[:, w] = h_bn

        self.last_act[w] = F.one_hot(
            torch.as_tensor(executed_actions, dtype=torch.long, device=self.device), num_classes=self.n_actions
        ).float()
        self.step_idx[w] += 1

    def observe_after_step(self, w: int, next_obs: np.ndarray, done: bool) -> None:
        self.step_idx[w] += 1
        win = self.active_window[w]
        if win is not None:
            _, win_done, w_info = win.step(next_obs, env_done=bool(done))
            if win_done:
                self._finalize_window(w, w_info)
        if done:
            self.last_telemetry[w] = self.get_env_telemetry(w)

    @torch.no_grad()
    def act(
        self,
        obs_batch: np.ndarray,
        avail_batch: np.ndarray,
        env_indices: Sequence[int],
        deterministic: bool = True,
    ) -> np.ndarray:
        """Standard `SubprocSMACVecEnv.evaluate_panel` action interface (mirrors `executor_v61.py`!)."""
        wids = [int(w) for w in env_indices]
        self._ensure_buffers(int(obs_batch.shape[-2]), int(avail_batch.shape[-1]))
        obs_m: Dict[int, np.ndarray] = {}
        av_m: Dict[int, np.ndarray] = {}
        for b_i, w in enumerate(wids):
            obs = obs_batch[b_i]
            av = avail_batch[b_i]
            obs_m[w] = obs
            av_m[w] = av
            if any_enemy_visible(obs, self.race):
                self.ever_saw_enemy[w] = True
            if self.step_idx[w] > 0 and self.active_window[w] is not None:
                _, w_done, w_info = self.active_window[w].step(obs, env_done=False)
                if w_done:
                    self._finalize_window(w, w_info)

        acts_m = self.act_subset(wids, obs_m, av_m, deterministic=deterministic)
        acts_out = np.zeros((len(wids), self.n_agents), dtype=np.int64)
        for b_i, w in enumerate(wids):
            acts_out[b_i] = np.asarray(acts_m[w], dtype=np.int64)
            self.step_idx[w] += 1
        return acts_out

    def on_terminal(self, env_idx: int, obs: np.ndarray, avail: Optional[np.ndarray] = None) -> None:
        w = int(env_idx)
        if self.active_window[w] is not None:
            _, _, w_info = self.active_window[w].step(obs, env_done=True)
            self._finalize_window(w, w_info)
        self.last_telemetry[w] = self.get_env_telemetry(w)

    def get_env_telemetry(self, env_idx: int) -> Dict[str, Any]:
        w = int(env_idx)
        oinfo = self.opening_info[w]
        if oinfo is None:
            return {}
        hist = list(self.events[w])
        return dict(
            opening_cell=str(oinfo["cell"]),
            opening_has_rare=bool(oinfo["has_rare"]),
            opening_precall_features=self.opening_precall[w],
            history_mode=self.history_mode,
            skills_triggered=[h["slot_id"] for h in hist],
            skill_events=hist,
            n_skill_triggers=len(hist),
            total_primary_agent_steps=sum(h["primary_agent_steps"] for h in hist),
            total_support_person_steps=sum(h["support_person_steps"] for h in hist),
            any_skill_triggered=bool(len(hist) > 0),
            actions_sha256=self.act_hashers[w].hexdigest()[:16],
        )

    @torch.no_grad()
    def act_batch(
        self,
        obs_list: List[np.ndarray],
        avail_list: List[np.ndarray],
        deterministic: bool = True,
        state_list: Optional[List[np.ndarray]] = None,
    ) -> List[List[int]]:
        wids = list(range(len(obs_list)))
        obs_m = {w: obs_list[w] for w in wids}
        av_m = {w: avail_list[w] for w in wids}
        st_m = {w: state_list[w] for w in wids} if state_list is not None else None
        out = self.act_subset(wids, obs_m, av_m, state_map=st_m, deterministic=deterministic)
        return [out[w] for w in wids]

    def get_telemetry(self, w: int) -> Dict[str, Any]:
        return self.get_env_telemetry(w)
